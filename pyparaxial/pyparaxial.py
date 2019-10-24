# pylint: disable=invalid-name
# pylint: disable=line-too-long
"""
Useful routines for thin lenses

    Use like this
        import pyparaxial as paraxial

Todo:
    lots of testing
    documentation


Scott Prahl
Nov 2019
"""

import numpy as np


__all__ = [
    'surface_power',
    'surface_BFL',
    'surface_FFL',
    'surface_image_distance',
    'surface_object_distance',
    'EFL',
    'BFL',
    'FFL',
    'image_distance',
    'position_factor',
    'coddington_Ls',
    'thin_lens_power',
    'thin_lens_shape_factor',
    'thin_lens_coma_coefficient',
    'thin_lens_coma',
    'thin_lens_tsa',
    'thin_lens_lsa',
    'thin_lens_astigmatism',
    'thin_lens_distortion',
    'shape_for_minimum_lsa',
    'shape_for_minimum_coma'
]


def surface_power(n_i, n_t, R):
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


def surface_BFL(n_i, n_t, R):
    """
    Back focal length of a lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        back focal length [m]
    """
    phi = surface_power(n_i, n_t, R)
    return n_t/phi


def surface_FFL(n_i, n_t, R):
    """
    Front focal length of a lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        front focal length [m]
    """
    phi = surface_power(n_i, n_t, R)
    return -n_i/phi


def surface_image_distance(n_i, n_t, R, z_obj):
    """
    Location of the image of an object created by spherical surface
    args:
        n_i   - refractive index of medium from which light hits surface
        n_t   - refractive index of medium from which light leaves surface
        R     - radius of curvature of surface [m]
        z_obj - distance from surface to object [m]
    returns
        image distance from surface [m]
    """
    phi = surface_power(n_i, n_t, R)
    return n_t/(n_i/z_obj + phi)


def surface_object_distance(n_i, n_t, R, z_img):
    """
    Location of an object needed to create image by spherical surface
    args:
        n_i   - refractive index of medium from which light hits surface
        n_t   - refractive index of medium from which light leaves surface
        R     - radius of curvature of surface [m]
        z_img - distance from surface to object [m]
    returns
        object distance from surface [m]
    """
    phi = surface_power(n_i, n_t, R)
    return n_i/(n_t/z_img - phi)


def EFL(n_lens, R1, R2, d=0, n_env=1):
    """
    Effective focal length of a lens using Smith sign convention
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        d  - thickness of lens at center [m]
        n_env - index of refraction of environment
    returns
        effective focal length
    """
    one_over_f = (n_lens-n_env)*(1/R1-1/R2 + (n_lens-n_env)/n_lens*d/R1/R2)
    return 1/one_over_f


def BFL(n_lens, R1, R2, d=0, n_env=1):
    """
    Back focal length of a lens using Smith sign convention
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        d  - thickness of lens at center [m]
        n_env - index of refraction of environment
    returns
        back focal length [m]
    """
    return EFL(n_lens, R1, R2, d, n_env)*(1-d*(n_lens-n_env)/n_lens/R1)


def FFL(n_lens, R1, R2, d=0, n_env=1):
    """
    Front focal length of a lens using Smith sign convention
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        d  - thickness of lens at center [m]
        n_env - index of refraction of environment
    returns
        front focal length [m]
    """
    return -EFL(n_lens, R1, R2, d, n_env)*(1+d*(n_lens-n_env)/n_lens/R2)


def image_distance(n_lens, R1, R2, z_obj, d=0, n_env=1):
    """
    Image location of an object passing through a lens (paraxial)
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        d  - thickness of lens at center [m]
        n_env - index of refraction of environment
    returns
        image position [m]
    """
    efl = EFL(n_lens, R1, R2, d, n_env)
    bfl = BFL(n_lens, R1, R2, d, n_env)
    ffl = FFL(n_lens, R1, R2, d, n_env)  # will be negative when in front of lens

    pp1 = efl + ffl      # front vertex to principal plane 1
    pp2 = efl - bfl      # back vertex to principal plane 2

    z_obj += pp1
    z_img = 1/(1/z_obj + 1/efl)
    return z_img + pp2


def position_factor(z_obj, sprime):
    """
    Coddington's position factor for a lens
    args:
        z_obj       - location of object [m]
        hprime  - height the image [m]
    returns
        the position factor
    """
    if np.isinf(z_obj):  # isinf() works for both positive and negative infinity
        return -1
    if np.isinf(sprime):
        return 1
    return (sprime+z_obj)/(sprime-z_obj)


def thin_lens_power(n_lens, R1, R2, n_env=1):
    """
    The power of a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        n_env - index of refraction of environment
    returns
        power [diopters]
    """
    return (n_lens - n_env)*(1/R1 - 1/R2)


def thin_lens_shape_factor(R1, R2):
    """
    Coddington's shape factor for a lens
    args:
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
    returns:
        the shape factor
    """
#    if np.isinf(R1):
#        return -1
#    if np.isinf(R2):
#        return 1
    return (R1+R2)/(R2-R1)


def thin_lens_coma_coefficient(n_lens, R1, R2, z_obj):
    """
    Coma for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        h  - height of ray at lens [m]
        y  - off-axis height in image plane [m]
    returns
        total coma [m]
    """
    f = EFL(n_lens, R1, R2)
    z_img = 1/(1/z_obj+1/f)   # paraxial image distance

    p = position_factor(z_obj, z_img)
    q = thin_lens_shape_factor(R1, R2)

    G = 3 * (2*n_lens+1)/(4*n_lens)
    W = 3 * (n_lens+1)/(4*n_lens*(n_lens-1))
    return -3 / f**3 * (G*p+W*q)


def thin_lens_coma(n_lens, R1, R2, z_obj, h, y):
    """
    Coma for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        h  - height of ray at lens [m]
        y  - off-axis height in image plane [m]
    returns
        total coma [m]
    """
    return y * h**2 * thin_lens_coma_coefficient(n_lens, R1, R2, z_obj)


def coddington_Ls(n_lens, p, q):
    """
    Image location of an object passing through a lens (third-order)
    args:
        n_lens - index of refraction of lens [-]
        p - position factor [-]
        q - shape factor [-]

    returns
        image position [-]
    """

    total = (n_lens+2)/(n_lens-1) * q**2 + 4 * (n_lens+1) * p * q
    total += (3*n_lens+2)*(n_lens-1)*p**2 + n_lens**3/(n_lens-1)
    Ls = total / 8 / n_lens / (n_lens-1)
    return Ls


def thin_lens_tsa_coefficient(n_lens, R1, R2, z_obj):
    """
    Transverse Spherical Aberrations for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
    returns
        Transverse Spherical Aberration Coefficient [-]
    """
    f = EFL(n_lens, R1, R2)  # will be negative when in front of lens
    z_img = 1/(1/z_obj+1/f)  # paraxial image distance

    p = position_factor(z_obj, z_img)
    q = thin_lens_shape_factor(R1, R2)

    return -(z_img / f**3) * coddington_Ls(n_lens, p, q)


def thin_lens_tsa(n_lens, R1, R2, z_obj, h):
    """
    Transverse Spherical Aberrations for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        h  - height of ray at lens [m]
    returns
        Transverse Spherical Aberration [m]
    """
    return h**3 * thin_lens_tsa_coefficient(n_lens, R1, R2, z_obj)


def thin_lens_lsa(n_lens, R1, R2, z_obj, h):
    """
    Longitudinal Spherical Aberration for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        h  - height of ray at lens [m]
    returns
        LSA [m]
    """
    f = EFL(n_lens, R1, R2)
    z_img = 1/(1/z_obj+1/f)

    p = position_factor(z_obj, z_img)
    q = thin_lens_shape_factor(R1, R2)

    Ls = h**2 / f**3 * coddington_Ls(n_lens, p, q)
    sh = z_img/(1+z_img*Ls)
    return -z_img * sh * Ls


def thin_lens_astigmatism(n_lens, R1, R2, z_obj, h, y):
    """
    Astigmatism Aberration for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        h  - height of ray at lens [m]
        y  - distance to axis in image plane [m]
    returns
        LSA [m]
    """

    f = EFL(n_lens, R1, R2)
    z_img = 1/(1/z_obj+1/f)
    return -(h*y)**2/(2*f*z_img**2)


def thin_lens_distortion(n_lens, R1, R2, z_obj, h, y):
    """
    Distortion Aberration for a thin lens
    args:
        n_lens  - index of refraction of lens
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
        z_obj  - location of object [m]
        h  - height of ray at lens [m]
        y  - distance to axis in image plane [m]

    returns
        LSA [m]
    """

    f = EFL(n_lens, R1, R2)
    z_img = 1/(1/z_obj+1/f)
    return -(h*y)**2 * (n_lens+1)/(4*n_lens*f*z_img**2)


def shape_for_minimum_lsa(n_lens, p):
    """
    Image location of an object passing through a lens (third-order)
    args:
        n_lens  - index of refraction of lens
        p - radius of curvature of first surface [m]

    returns
        shape factor for lens with minimum LSA
    """
    return -2 * (n_lens**2 - 1) * p / (n_lens+2)


def shape_for_minimum_coma(n_lens, p):
    """
    Image location of an object passing through a lens (third-order)
    args:
        n_lens  - index of refraction of lens
        p - radius of curvature of first surface [m]

    returns
        shape factor for lens with minimum LSA
    """
    G = 3*(2*n_lens+1)/(4*n_lens)
    W = 3 * (n_lens+1)/(4*n_lens*(n_lens-1))
    return -G/W*p
