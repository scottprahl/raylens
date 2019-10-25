# pylint: disable=invalid-name
# pylint: disable=line-too-long
"""
Useful routines for individual spherical surfaces

    Use like this
        import pyparaxial.one_surface

Todo:
    lots of testing
    documentation


Scott Prahl
Nov 2019
"""

__all__ = [
    'power',
    'EFL',
    'BFL',
    'FFL',
    'image_distance',
    'object_distance',
    'transverse_magnification',
    'axial_magnification'
]


def power(n_i, n_t, R):
    """
    Optical power of spherical lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        optical power of surface [diopters]
    """
    return (n_t - n_i) / R


def EFL(n_i, n_t, R):
    """
    Effective focal length of spherical lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        optical power of surface [diopters]
    """
    return 1/power(n_i, n_t, R)


def BFL(n_i, n_t, R):
    """
    Back focal length of a lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        back focal length [m]
    """
    phi = power(n_i, n_t, R)
    return n_t/phi


def FFL(n_i, n_t, R):
    """
    Front focal length of a lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        front focal length [m]
    """
    phi = power(n_i, n_t, R)
    return -n_i/phi


def image_distance(n_i, n_t, R, z_object):
    """
    Location of the image of an object created by spherical surface
    args:
        n_i   - refractive index of medium from which light hits surface
        n_t   - refractive index of medium from which light leaves surface
        R     - radius of curvature of surface [m]
        z_object - distance from surface to object [m]
    returns
        image distance from surface [m]
    """
    phi = power(n_i, n_t, R)
    return n_t/(n_i/z_object + phi)


def object_distance(n_i, n_t, R, z_image):
    """
    Location of an object needed to create image by spherical surface
    args:
        n_i   - refractive index of medium from which light hits surface
        n_t   - refractive index of medium from which light leaves surface
        R     - radius of curvature of surface [m]
        z_image - distance from surface to object [m]
    returns
        object distance from surface [m]
    """
    phi = power(n_i, n_t, R)
    return n_i/(n_t/z_image - phi)


def transverse_magnification(n_i, n_t, R, z_object):
    """
    Magnification of the image by an object created by spherical surface
    args:
        n_i   - refractive index of medium from which light hits surface
        n_t   - refractive index of medium from which light leaves surface
        R     - radius of curvature of surface [m]
        z_object - distance from surface to object [m]
    returns
        image distance from surface [m]
    """
    z_image = image_distance(n_i, n_t, R, z_object)
    return (z_image/n_t)/(z_object/n_i)


def axial_magnification(n_i, n_t, R, z_object):
    """
    Magnification of the image by an object created by spherical surface
    args:
        n_i   - refractive index of medium from which light hits surface
        n_t   - refractive index of medium from which light leaves surface
        R     - radius of curvature of surface [m]
        z_object - distance from surface to object [m]
    returns
        image distance from surface [m]
    """
    z_image = image_distance(n_i, n_t, R, z_object)
    return (z_image**2/n_t)/(z_object**2/n_i)
