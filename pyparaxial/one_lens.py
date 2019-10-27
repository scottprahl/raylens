# pylint: disable=invalid-name
# pylint: disable=line-too-long
"""
Useful routines for a single thin lens

    Use like this
        import pyparaxial.one_lens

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
    'hiatus',
    'cardinal_points',
    'image_distance',
    'object_distance',
    'transverse_magnification',
    'axial_magnification'
]


def power(f):
    """
    Effective power of two thin lenses
    args:
        f - focal length of thin lens  [m]
    returns
        power of the lens  [diopters]
    """
    return 1/f


def EFL(f):
    """
    Effective focal length of a thin lens
    args:
        f - focal length of thin lens  [m]
    returns
        effective focal length [m]
    """
    return f


def BFL(f):
    """
    Back focal length of a thin lens
    args:
        f - focal length of thin lens  [m]
    returns
        back focal length of thin lens [m]
    """
    return f


def FFL(f):
    """
    Front focal length of a thin lens
    args:
        f - focal length of thin lens  [m]
    returns
        front focal length from first lens [m]
    """
    return -f


def hiatus(f):
    """
    Hiatus or distance between principal planes of a thin lens
    args:
        f - focal length of thin lens  [m]
    returns
        separation between principal planes [m]
    """
    return 0


def cardinal_points(f):
    """
    Cardinal points relative to vertex of a thin lenses
    args:
        f - focal length of thin lens  [m]
    returns
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    return [-f, 0, 0, 0, 0, f]


def image_distance(f, z_object):
    """
    Image location of an object after passing through a thin lens
    args:
        f        - focal length of thin lens    [m]
        z_object - location of object           [m]
    returns
        image position relative to lens vertex  [m]
    """
    return 1/(1/f + 1/z_object)


def object_distance(f, z_image):
    """
    Object location needed for an image to be created by a thin lenses 
    args:
        f        - focal length of thin lens    [m]
        z_image  - location of image            [m]
     returns
        object position relative to lens vertex [m]
    """
    return 1/(-1/f + 1/z_image)


def transverse_magnification(f, z_object):
    """
    Transverse magnification of an object passing through a lens
    args:
        f        - focal length of thin lens    [m]
        z_object - location of object           [m]
    returns
        transverse magnification of image       [-]
    """
    return image_distance(f, z_object)/z_object


def axial_magnification(f1, f2, d, z_object):
    """
    Transverse magnification of an object passing through a lens (paraxial)
    args:
        f        - focal length of thin lens    [m]
        z_object - location of object           [m]
    returns
        axial magnification of image            [-]
    """
    return transverse_magnification(f, z_object)**2
