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
    'hiatus',
    'cardinal_points',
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


def hiatus(R, n_env=1):
    """
    Hiatus or distance between principal planes of two thin lenses
    args:
        R     - radius of curvature of surface                [m]
        n_env - refractive index of medium in front of mirror [-]
    returns
        separation between principal planes    [m]
    """
    return 0


def cardinal_points(R, n_env=1):
    """
    Cardinal points relative to first of two thin lenses
    args:
        R     - radius of curvature of surface                [m]
        n_env - refractive index of medium in front of mirror [-]
    returns
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    efl = EFL(R, n_env)
    bfl = BFL(R, n_env)
    ffl = FFL(R, n_env)
    sep = hiatus(R, n_env)
    return [ffl, 0, ffl+efl, ffl+efl+sep, d, d+bfl]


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
    return -n_env/(n_env/z_object + power(R, n_env))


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
    return image_distance(R, z_object, n_env)/z_object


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
    
    
def TSC(R, z_object, h, n_env=1):
    """
    Transverse spherical aberration (
    args:
        R        - radius of curvature of mirror       [m]
        n_env    - refractive index in front of mirror [-]
        z_object - distance from mirror to object      [m]
     returns
        axial magnification by mirror                  [m]
    """

    a_s = 1/(4*R) * (1/R + 1/z_object)**2
    
#    tsc = -y**3/8/f**2 = -h**3 / 8 /(R**2/4) = -h**3 /2 /R**2
    
#    As = h**4/4/R**3
    
#    S1 = -2 * A**2 * h**2 * c / n_env
#    A = n(hc+u) = hn(1/R + 1/z_object)
#    A**2 = h**2n**2(1/R + 1/z_object)**2
#    S1 = -2 * n * h**4 /R (1/R + 1/z_object)**2
#

    tsc = -As * 2 * R / h = -As * 2 * R / h = (-2nu')As

    return a_s * h**4


def CC(R, z_object, h, n_env=1):
    """
    Sagittal coma
    Mahajan Aberration Theory Made Simple 4-4b
    args:
        R        - radius of curvature of mirror       [m]
        n_env    - refractive index in front of mirror [-]
        z_object - distance from mirror to object      [m]
     returns
        axial magnification by mirror                  [m]
    """
    a_s = 1/(4*R) * (1/R + 1/z_object)**2
    h**4/R**3/4 (R/h)
    return a_s * h**4


def TSC(R, z_object, n_env=1):
    """
    Transverse spherical aberration
    Mahajan Aberration Theory Made Simple 4-4b
    args:
        R        - radius of curvature of mirror       [m]
        n_env    - refractive index in front of mirror [-]
        z_object - distance from mirror to object      [m]
     returns
        axial magnification by mirror                  [m]
    """
    a_s = 1/(4*R) * (1/R + 1/z_object)**2
    
    return a_s

