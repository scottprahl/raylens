"""
First-order imaging formulas for thick spherical mirrors.

This module provides a functional (non-class) API for paraxial calculations on
thick spherical mirrors, including:

- system power and effective focal length
- front/back focal distances
- principal-plane separation and cardinal points
- conjugate distance and magnification relationships

The API is useful when you want quick scalar design calculations without
building lens objects.

Conventions:
    - `R1` and `R2` are the first and second surface radii encountered by the
      incident beam.
    - `t` is center thickness between those surfaces.
    - Object/image distances are measured from the first surface reference
      frame used by this module.
    - Lengths are in mm, and powers are in diopters.

Examples:
    Compute focal properties and an image location::

        from raylens import thick_mirror

        n_lens = 1.52
        R1, R2, t = -200.0, -300.0, 10.0
        z_object = -1000.0

        f_eff = thick_mirror.EFL(n_lens, R1, R2, t=t, n_env=1.0)
        z_image = thick_mirror.image_distance(n_lens, R1, R2, z_object, t=t, n_env=1.0)
        mag_t = thick_mirror.transverse_magnification(n_lens, R1, R2, z_object, t=t, n_env=1.0)
        print(f_eff, z_image, mag_t)

    Retrieve cardinal points relative to the first surface::

        pts = thick_mirror.cardinal_points(n_lens, R1, R2, t=t, n_env=1.0)
        print(pts)
"""

from raylens._paraxial_math import divide, magnification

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


def _principal_plane(n_lens, R1, t, n_env):
    """Return the position of both principal planes relative to the first surface."""
    n = n_lens / n_env
    return t * R1 / (t - t * n + n * R1)


def _power(n_lens, R1, R2, t, n_env):
    """Return the power [1/mm]."""
    n = n_lens / n_env
    return -2 * (t - t * n + n * R1) * (t - t * n + n * (R1 - R2) + R2) / (n * R2 * R1**2)


def power(n_lens, R1, R2, t=0, n_env=1):
    """
    Optical power of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        optical power of mirror                        [diopters]
    """
    return 1000 * _power(n_lens, R1, R2, t, n_env)


def EFL(n_lens, R1, R2, t=0, n_env=1):
    """
    Effective focal length of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        effective focal length                                [mm]
    """
    return divide(1, _power(n_lens, R1, R2, t, n_env))


def BFL(n_lens, R1, R2, t=0, n_env=1):
    """
    Back focal length of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        back focal length                                     [mm]
    """
    return _principal_plane(n_lens, R1, t, n_env) - EFL(n_lens, R1, R2, t, n_env)


def FFL(n_lens, R1, R2, t=0, n_env=1):
    """
    Front focal length of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        front focal length                             [mm]
    """
    return _principal_plane(n_lens, R1, t, n_env) - EFL(n_lens, R1, R2, t, n_env)


def hiatus(_n_lens, _R1, _R2, _t=0, _n_env=1):
    """
    Hiatus or distance of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        separation between principal planes    [mm]
    """
    return 0


def cardinal_points(n_lens, R1, R2, t=0, n_env=1):
    """
    Cardinal points relative to first of face of thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        [Front focal point, front face of mirror, first principal plane,
        second principal plane, back face of mirror, back focal point]
    """
    pp = _principal_plane(n_lens, R1, t, n_env)
    bfl = BFL(n_lens, R1, R2, t, n_env)
    ffl = FFL(n_lens, R1, R2, t, n_env)
    sep = hiatus(n_lens, R1, R2, t, n_env)
    return [ffl, 0, pp, pp + sep, t, t + bfl]


def image_distance(n_lens, R1, R2, z_object, t=0, n_env=1):
    """
    Image location of an object created by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        z_object:  distance from mirror to object      [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        image distance from first surface, positive in front of mirror [mm]
    """
    pp = _principal_plane(n_lens, R1, t, n_env)
    return divide(1, divide(1, z_object - pp) + _power(n_lens, R1, R2, t, n_env)) - pp


def object_distance(n_lens, R1, R2, z_image, t=0, n_env=1):
    """
    Location of an object needed to create image by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        z_image:   distance from mirror to image       [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        object distance from mirror                    [mm]
    """
    pp = _principal_plane(n_lens, R1, t, n_env)
    return pp - divide(1, _power(n_lens, R1, R2, t, n_env) - divide(1, z_image + pp))


def transverse_magnification(n_lens, R1, R2, z_object, t=0, n_env=1):
    """
    Magnification of the image by an object created by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        z_object:  distance from mirror to object      [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        transverse magnification by mirror, negative when inverted [-]
    """
    pp = _principal_plane(n_lens, R1, t, n_env)
    return magnification(-_power(n_lens, R1, R2, t, n_env), 1, pp - z_object)


def axial_magnification(n_lens, R1, R2, z_object, t=0, n_env=1):
    """
    Magnification of the image by an object created by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [mm]
        R2:      radius of curvature of second surface  [mm]
        z_object:  distance from mirror to object      [mm]
        t:       thickness of glass in mirror at center [mm]
        n_env:   index of refraction of environment     [-]

    Returns:
        axial magnification by mirror                  [-]
    """
    return transverse_magnification(n_lens, R1, R2, z_object, t, n_env) ** 2
