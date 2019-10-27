# pylint: disable=invalid-name
# pylint: disable=line-too-long
"""
Useful routines for mirror surfaces

    Use like this
        import pyparaxial.mirror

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


def power(R, n_env=1):
    """
    Optical power of spherical mirror
    args:
        R     - radius of curvature of surface                [m]
        n_env - refractive index of medium in front of mirror [-]
    returns
        optical power of mirror                        [diopters]
    """
    return -2 * n_env / R


def EFL(R, n_env=1):
    """
    Effective focal length of spherical mirror
    args:
        R     - radius of curvature of surface                [m]
        n_env - refractive index of medium in front of mirror [-]
    returns
        effective focal length                                [m]
    """
    return 1/power(R, n_env)


def BFL(R, n_env=1):
    """
    Back focal length of spherical mirror
    args:
        R     - radius of curvature of surface                [m]
        n_env - refractive index of medium in front of mirror [-]
    returns
        back focal length                                     [m]
    """
    return R/2


def FFL(R, n_env=1):
    """
    Front focal length of spherical mirror
    args:
        R     - radius of curvature of surface         [m]
        n_env - refractive index in front of mirror    [-]
    returns
        front focal length                             [m]
    """
    return R/2


def image_distance(R, z_object, n_env=1):
    """
    Image location of an object created by spherical mirror
    args:
        R        - radius of curvature of mirror       [m]
        n_env    - refractive index in front of mirror [-]
        z_object - distance from mirror to object      [m]
    returns
        image distance from surface                    [m]
    """
    return n_env/(n_env/z_object + power(R, n_env))


def object_distance(R, z_image, n_env=1):
    """
    Location of an object needed to create image by spherical surface
    args:
        R        - radius of curvature of surface      [m]
        n_env    - refractive index in front of mirror [-]
        z_image  - distance from mirror to image       [m]
    returns
        object distance from mirror                    [m]
    """
    return n_env/(n_env/z_image - power(R, n_env))


def transverse_magnification(R, z_object, n_env=1):
    """
    Magnification of the image by an object created by mirror
    args:
        R        - radius of curvature of mirror       [m]
        n_env    - refractive index in front of mirror [-]
        z_object - distance from mirror to object      [m]
     returns
        transverse magnification by mirror             [m]
    """
    return -image_distance(R, z_object, n_env)/z_object


def axial_magnification(R, z_object, n_env=1):
    """
    Magnification of the image by an object created by spherical surface
    args:
        R        - radius of curvature of mirror       [m]
        n_env    - refractive index in front of mirror [-]
        z_object - distance from mirror to object      [m]
     returns
        axial magnification by mirror                  [m]
    """
    return transverse_magnification(R, z_object, n_env)**2
