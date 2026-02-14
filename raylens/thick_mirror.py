# pylint: disable=invalid-name
# pylint: disable=line-too-long
"""
Useful routines for mirror surfaces.

    Use like this
        import raylens.thick_mirror

Todo::
    lots of testing
    documentation


Scott Prahl
Nov 2019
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


def power(n_lens, R1, R2, t=0, n_env=1):
    """
    Optical power of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]

    Returns:
        optical power of mirror                        [diopters]
    """
    n = n_lens / n_env
    return -2 * (t - t * n + n * R1) * (t - t * n + n * (R1 - R2) + R2) / (n * R2 * R1**2)


def EFL(n_lens, R1, R2, t=0, n_env=1):
    """
    Effective focal length of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]

    Returns:
        effective focal length                                [m]
    """
    return 1 / power(n_lens, R1, R2, t, n_env)


def BFL(n_lens, R1, R2, t=0, n_env=1):
    """
    Back focal length of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]

    Returns:
        back focal length                                     [m]
    """
    n = n_lens / n_env
    return t * R1 / (t - t * n + n * R1) - EFL(n_lens, R1, R2, t, n_env)


def FFL(n_lens, R1, R2, t=0, n_env=1):
    """
    Front focal length of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]

    Returns:
        front focal length                             [m]
    """
    n = n_lens / n_env
    return t * R1 / (t - t * n + n * R1) - EFL(n_lens, R1, R2, t, n_env)


def hiatus(n_lens, R1, R2, t=0, n_env=1):
    """
    Hiatus or distance of a thick spherical mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]

    Returns:
        separation between principal planes    [m]
    """
    return 0


def cardinal_points(n_lens, R1, R2, t=0, n_env=1):
    """
    Cardinal points relative to first of face of thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]

    Returns:
        [Front focal point, front face of mirror, first principal plane,
        second principal plane, back face of mirror, back focal point]
    """
    efl = EFL(n_lens, R1, R2, t, n_env)
    bfl = BFL(n_lens, R1, R2, t, n_env)
    ffl = FFL(n_lens, R1, R2, t, n_env)
    sep = hiatus(n_lens, R1, R2, t, n_env)
    return [ffl, 0, ffl + efl, ffl + efl + sep, t, t + bfl]


def image_distance(n_lens, R1, R2, z_object, t=0, n_env=1):
    """
    Image location of an object created by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]
        z_object:  distance from mirror to object      [m]

    Returns:
        image distance from surface                    [m]
    """
    return n_env / (n_env / z_object + power(n_lens, R1, R2, t, n_env))


def object_distance(n_lens, R1, R2, z_image, t=0, n_env=1):
    """
    Location of an object needed to create image by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]
        z_image:   distance from mirror to image       [m]

    Returns:
        object distance from mirror                    [m]
    """
    return n_env / (n_env / z_image - power(n_lens, R1, R2, t, n_env))


def transverse_magnification(n_lens, R1, R2, z_object, t=0, n_env=1):
    """
    Magnification of the image by an object created by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]
        z_object:  distance from mirror to object      [m]

    Returns:
        transverse magnification by mirror             [m]
    """
    return -image_distance(n_lens, R1, R2, z_object, t, n_env) / z_object


def axial_magnification(n_lens, R1, R2, z_object, t=0, n_env=1):
    """
    Magnification of the image by an object created by thick mirror.

    Args:
        n_lens:  index of refraction of glass in mirror [-]
        R1:      radius of curvature of first surface   [m]
        R2:      radius of curvature of second surface  [m]
        t:       thickness of glass in mirror at center [m]
        n_env:   index of refraction of environment     [-]
        z_object:  distance from mirror to object      [m]

    Returns:
        axial magnification by mirror                  [m]
    """
    return transverse_magnification(n_lens, R1, R2, z_object, t, n_env) ** 2
