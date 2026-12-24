"""
First-order paraxial formulas for two separated thin lenses.

This module provides a compact functional API for combining two thin lenses
with focal lengths `f1` and `f2` separated by distance `d`. Functions return
effective system power/focal length, principal-plane geometry, conjugate
distances, and transverse/axial magnification.

Use this module when you want fast scalar calculations for a two-element
paraxial system without constructing lens objects.

Conventions:
    - Lengths are in mm, and powers are in diopters.
    - Cardinal points are returned in a coordinate frame referenced to the
      first lens.
    - Sign conventions follow standard paraxial thin-lens formulas used by the
      package.

Examples:
    Compute effective focal length and principal-plane spacing::

        from raylens import two_lenses

        f1, f2, d = 100.0, 75.0, 30.0
        print(two_lenses.power(f1, f2, d))
        print(two_lenses.EFL(f1, f2, d))
        print(two_lenses.hiatus(f1, f2, d))

    Solve image location and magnification for a given object::

        z_object = -400.0
        z_image = two_lenses.image_distance(f1, f2, d, z_object)
        m_t = two_lenses.transverse_magnification(f1, f2, d, z_object)
        m_a = two_lenses.axial_magnification(f1, f2, d, z_object)
        print(z_image, m_t, m_a)

    Change the size of an image, but not its position::

        f1, f2 = two_lenses.bravais(m=1.5, d=20.0, z_object=100.0)
        print(f1, f2, two_lenses.image_distance(f1, f2, 20.0, 100.0))

    Retrieve the six cardinal points::

        pts = two_lenses.cardinal_points(f1, f2, d)
        print(pts)
"""

from raylens._paraxial_math import add_powers, conjugate, divide, magnification, two_powers

__all__ = [
    "power",
    "EFL",
    "BFL",
    "FFL",
    "hiatus",
    "cardinal_points",
    "image_distance",
    "object_distance",
    "transverse_magnification",
    "axial_magnification",
    "bravais",
]


def _matrix(f1, f2, d):
    """Return the elements of the matrix from the first to the second lens."""
    return 1 - d / f1, d, -_power(f1, f2, d), 1 - d / f2


def _power(f1, f2, d):
    """Return the power [1/mm]."""
    phi1 = 1 / f1
    phi2 = 1 / f2
    return add_powers(phi1, phi2, -d * phi1 * phi2)


def power(f1, f2, d):
    """
    Effective power of two thin lenses.

    Args:
        f1:  focal length of first lens  [mm]
        f2:  focal length of second lens [mm]
        d:   separation between lenses   [mm]

    Returns:
        power of the lens combination [diopters]
    """
    return 1000 * _power(f1, f2, d)


def EFL(f1, f2, d):
    """
    Effective focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        effective focal length of both lenses  [mm]
    """
    return divide(1, _power(f1, f2, d))


def BFL(f1, f2, d):
    """
    Back focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        back focal length from second lens     [mm]
    """
    return divide(1 - d / f1, _power(f1, f2, d))


def FFL(f1, f2, d):
    """
    Front focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        front focal length from first lens     [mm]
    """
    return -divide(1 - d / f2, _power(f1, f2, d))


def hiatus(f1, f2, d):
    """
    Hiatus or distance between principal planes of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        separation between principal planes    [mm]
    """
    _, _, pp1, pp2, _, _ = cardinal_points(f1, f2, d)
    return pp2 - pp1


def cardinal_points(f1, f2, d):
    """
    Cardinal points relative to first of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    phi = _power(f1, f2, d)
    pp1 = divide(d / f2, phi)
    pp2 = d - divide(d / f1, phi)
    return [FFL(f1, f2, d), 0, pp1, pp2, d, d + BFL(f1, f2, d)]


def image_distance(f1, f2, d, z_object):
    """
    Image location of an object passing through two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_object:  location of object          [mm]

    Returns:
        image position relative to first lens  [mm]
    """
    return d + conjugate(*_matrix(f1, f2, d), -z_object)


def object_distance(f1, f2, d, z_image):
    """
    Object location of an image created through two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_image:   location of image           [mm]

    Returns:
        object position relative to first lens [mm]
    """
    a, b, c, dd = _matrix(f1, f2, d)
    return -conjugate(dd, b, c, a, z_image - d)


def transverse_magnification(f1, f2, d, z_object):
    """
    Transverse magnification of an object passing through a lens (paraxial).

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_object:  location of object          [mm]

    Returns:
        transverse magnification of image      [-]
    """
    _, _, c, dd = _matrix(f1, f2, d)
    return magnification(c, dd, -z_object)


def axial_magnification(f1, f2, d, z_object):
    """
    Axial magnification of an object passing through a lens (paraxial).

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_object:  location of object          [mm]

    Returns:
        axial magnification of image           [-]
    """
    return transverse_magnification(f1, f2, d, z_object) ** 2


def bravais(m, d, z_object):
    """
    Focal lengths of a Bravais system, which has its image at the same place as its object.

    The object is usually the image formed by another lens.  It is virtual
    (z_object > 0) when the Bravais system is in front of that image.
    See Smith, Modern Optical Engineering, section 13.9.

    Args:
        m:         transverse magnification    [-]
        d:         separation between lenses   [mm]
        z_object:  location of object and image relative to first lens  [mm]

    Returns:
        f1, f2:    focal lengths of the first and second lens  [mm]
    """
    phi1, phi2 = two_powers(m, z_object, d, z_object - d)
    return divide(1, phi1), divide(1, phi2)
