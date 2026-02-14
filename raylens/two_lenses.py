"""
First-order paraxial formulas for two separated thin lenses.

This module provides a compact functional API for combining two thin lenses
with focal lengths `f1` and `f2` separated by distance `d`. Functions return
effective system power/focal length, principal-plane geometry, conjugate
distances, and transverse/axial magnification.

Use this module when you want fast scalar calculations for a two-element
paraxial system without constructing lens objects.

Conventions:
    - `f1`, `f2`, `d`, and object/image distances must use one consistent unit.
    - Cardinal points are returned in a coordinate frame referenced to the
      first lens.
    - Sign conventions follow standard paraxial thin-lens formulas used by the
      package.

Examples:
    Compute effective focal length and principal-plane spacing::

        from raylens import two_lenses

        f1, f2, d = 0.100, 0.075, 0.030
        print(two_lenses.power(f1, f2, d))
        print(two_lenses.EFL(f1, f2, d))
        print(two_lenses.hiatus(f1, f2, d))

    Solve image location and magnification for a given object::

        z_object = -0.400
        z_image = two_lenses.image_distance(f1, f2, d, z_object)
        m_t = two_lenses.transverse_magnification(f1, f2, d, z_object)
        m_a = two_lenses.axial_magnification(f1, f2, d, z_object)
        print(z_image, m_t, m_a)

    Retrieve the six cardinal points::

        pts = two_lenses.cardinal_points(f1, f2, d)
        print(pts)
"""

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
]


def power(f1, f2, d):
    """
    Effective power of two thin lenses.

    Args:
        f1:  focal length of first lens  [m]
        f2:  focal length of second lens [m]
        d:   separation between lenses   [m]

    Returns:
        power of the lens combination [diopters]
    """
    phi1 = 1 / f1
    phi2 = 1 / f2
    return phi1 + phi2 - d * phi1 * phi2


def EFL(f1, f2, d):
    """
    Effective focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]

    Returns:
        effective focal length of both lenses  [m]
    """
    return 1 / power(f1, f2, d)


def BFL(f1, f2, d):
    """
    Back focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]

    Returns:
        back focal length from second lens     [m]
    """
    phi1 = 1 / f1
    phi = power(f1, f2, d)
    delta_star = -phi1 / phi * d
    efl = 1 / phi
    return delta_star + efl


def FFL(f1, f2, d):
    """
    Front focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]

    Returns:
        front focal length from first lens     [m]
    """
    phi2 = 1 / f2
    phi = power(f1, f2, d)
    delta = phi2 / phi * d
    efl = 1 / phi
    return delta - efl


def hiatus(f1, f2, d):
    """
    Hiatus or distance between principal planes of two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]

    Returns:
        separation between principal planes    [m]
    """
    phi1 = 1 / f1
    phi2 = 1 / f2
    phi = power(f1, f2, d)
    delta = phi2 / phi * d
    delta_star = -phi1 / phi * d
    return d - delta + delta_star


def cardinal_points(f1, f2, d):
    """
    Cardinal points relative to first of two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]

    Returns:
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    efl = EFL(f1, f2, d)
    bfl = BFL(f1, f2, d)
    ffl = FFL(f1, f2, d)
    sep = hiatus(f1, f2, d)
    return [ffl, 0, ffl + efl, ffl + efl + sep, d, d + bfl]


def image_distance(f1, f2, d, z_object):
    """
    Image location of an object passing through two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]
        z_object:  location of object          [m]

    Returns:
        image position relative to first lens  [m]
    """
    phi1 = 1 / f1
    phi2 = 1 / f2
    z1p = 1 / (phi1 + 1 / z_object)
    z2p = 1 / (phi2 + 1 / (z1p - d))
    return z2p + d


def object_distance(f1, f2, d, z_image):
    """
    Object location of an image created through two thin lenses.

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]
        z_image:   location of image           [m]

    Returns:
        object position relative to first lens [m]
    """
    numer = f1 * (d**2 - d * z_image + f2 * z_image)
    denom = -(d**2) + f1 * f2 - (f1 + f2) * z_image + d * (f1 + z_image)
    return numer / denom


def transverse_magnification(f1, f2, d, z_object):
    """
    Transverse magnification of an object passing through a lens (paraxial).

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]
        z_object:  location of object          [m]

    Returns:
        transverse magnification of image      [-]
    """
    mag = f1 * f2 / (f2 * z_object - d * (f1 + z_object) + f1 * (f2 + z_object))
    return mag


def axial_magnification(f1, f2, d, z_object):
    """
    Transverse magnification of an object passing through a lens (paraxial).

    Args:
        f1:        focal length of first lens  [m]
        f2:        focal length of second lens [m]
        d:         separation between lenses   [m]
        z_object:  location of object          [m]

    Returns:
        axial magnification of image           [-]
    """
    z_image = image_distance(f1, f2, d, z_object)
    return z_image**2 / z_object**2
