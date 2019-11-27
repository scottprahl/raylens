# pylint: disable=invalid-name
# pylint: disable=line-too-long
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=unused-argument

"""
Useful routines for a single thin lens

    Use like this
        import pyparaxial.thin_lens as thin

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
    'cardinal_points',
    'image_distance',
    'object_distance',
    'transverse_magnification',
    'axial_magnification',
    'position_factor',
    'shape_factor',
    'radii_from_shape',
    'COMA_free_shape',
    'TSA_min_shape',
    'TSA',
    'min_blur',
    'LSA',
    'SCOMA',
    'TCOMA',
    'AST',
    'PTZ',
    'DIS',
    'natural_stop'
]

import numpy as np

def power(n_lens, R1, R2, n_before=1, n_after=1):
    """
    Effective power of a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        power of the lens [diopters]
    """
    phi1 = (n_lens - n_before)/R1
    phi2 = (n_after - n_lens)/R2
    return phi1 + phi2


def EFL(n_lens, R1, R2, n_before=1, n_after=1):
    """
    Effective focal length of a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        effective focal length [m]
    """
    return 1/power(n_lens, R1, R2, n_before, n_after)


def BFL(n_lens, R1, R2, n_before=1, n_after=1):
    """
    Back focal length of a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        effective focal length [m]
    """
    return EFL(n_lens, R1, R2, n_before, n_after)


def FFL(n_lens, R1, R2, n_before=1, n_after=1):
    """
    Front focal length of a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        effective focal length [m]
    """
    return EFL(n_lens, R1, R2, n_before, n_after)


def cardinal_points(n_lens, R1, R2, n_before=1, n_after=1):
    """
    Cardinal points relative to vertex of a thin lenses
    args:
        f - focal length of thin lens  [m]
    returns
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    f = EFL(n_lens, R1, R2, n_before, n_after)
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
    Transverse magnification of an object passing through a thin lens
    args:
        f        - focal length of thin lens    [m]
        z_object - location of object           [m]
    returns
        transverse magnification of image       [-]
    """
    return image_distance(f, z_object)/z_object


def axial_magnification(f, z_object):
    """
    Transverse magnification of an object passing through a thin lens
    args:
        f        - focal length of thin lens    [m]
        z_object - location of object           [m]
    returns
        axial magnification of image            [-]
    """
    return transverse_magnification(f, z_object)**2


def position_factor(z_object, z_image):
    """
    Coddington's position factor for a lens
    args:
        z_object - location of object [m]
        z_image  - location of image [m]
    returns
        the position factor [-]
    """
    return (1/z_image+1/z_object)/(1/z_object-1/z_image)


def shape_factor(R1, R2):
    """
    Coddington's shape factor for a lens (aka conjugate factor)
    args:
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
    returns:
        the shape factor [-]
    """
    return (1/R2+1/R1)/(1/R1-1/R2)


def radii_from_shape(n_lens, f, shape):
    """
    Find the front & back curvature for a shape and focal length
    args:
        n_lens   - index of refraction of lens     [-]
        f        - focal length of thin lens       [m]
        shape    - Coddington shape factor         [-]
    returns:
        R1 - radius of curvature of first surface  [m]
        R2 - radius of curvature of second surface [m]
    """
    alpha = 2*f*(n_lens-1)
    if np.isscalar(shape):
        r1 = alpha/(shape+1) if shape != -1 else np.inf
        r2 = alpha/(shape-1) if shape != 1 else np.inf
    else:
        r1 = np.array([alpha/(s+1) if s != -1 else np.inf for s in shape])
        r2 = np.array([alpha/(s-1) if s != 1 else np.inf for s in shape])
    return r1, r2


def COMA_free_shape(n, f, z_object):
    """
    Find the lens shape that eliminates coma for a specific object distance
    args:
        n_lens   - index of refraction of lens     [-]
        f        - focal length of thin lens       [m]
        z_object - location of object              [m]
    returns:
        lens shape that eliminates coma            [-]
    """
    z_image = 1/(1/z_object+1/f)
    p = position_factor(z_object, z_image)
    G = (2*n+1)/(4*n)
    W = (n+1)/(4*n*(n-1))
    shape = -G/W * p
    return shape


def TSA_min_shape(n, f, z_object):
    """
    Find the lens shape that minimizes transverse spherical aberration
    args:
        n_lens   - index of refraction of lens     [-]
        f        - focal length of thin lens       [m]
        z_object - location of object              [m]
    returns:
        lens shape that minimizes TSA              [-]
    """
    z_image = 1/(1/z_object+1/f)   # paraxial image distance
    p = position_factor(z_object, z_image)
    shape = -2*(n**2-1)*p/(n+2)
    return shape


def TSA(n, R1, R2, z_object, h):
    """
    Transverse Spherical Aberration for a thin lens from    Applied Optics and Optical Design by Conrady
    (eqn TL 10** on page 96 matches OSLO perfectly)
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        Transverse Spherical Aberration                  [m]
    """
    phi = power(n, R1, R2)
    z_paraxial = 1/(1/z_object+phi)
    c1 = 1/R1
    v = 1/z_object
    c = 1/R1-1/R2
    G1 = n**2*(n-1)/2
    G2 = (2*n+1)*(n-1)/2
    G3 = (3*n+1)*(n-1)/2
    G4 = (n+2)*(n-1)/2/n
    G5 = 2*(n**2-1)/n
    G6 = (3*n+2)*(n-1)/2/n
    s1 = G1*c*c*c - G2*c*c*c1 + G3*c*c*v
    s1 += G4*c*c1*c1 - G5*c*c1*v + G6*c*v*v
    return -h**3 * z_paraxial * s1


def LSA(n, R1, R2, z_object, h):
    """
    Longitudinal Spherical Aberration for a thin lens    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        Longitudinal Spherical Aberration                [m]
    """
    phi = power(n, R1, R2)
    z_paraxial = 1/(1/z_object+phi)
    tsa = TSA(n, R1, R2, z_object, h)
    return tsa*z_paraxial/(h-tsa)


def SCOMA(n, R1, R2, z_object, h, H):
    """
    Sagittal Coma for a thin lens
    Applied Optics and Optical Design by Conrady
    (eqn TL 10** on page 96 matches OSLO perfectly)
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - distance to axis in image plane       [m]
    returns
        sagital coma                                     [m]
    """
    v = 1/z_object
    c1 = 1/R1
    c = 1/R1-1/R2
    G5 = (n**2-1)/(2*n)
    G7 = (2*n+1)*(n-1)/(2*n)
    G8 = n*(n-1)/2
    total = G5 * c * c1 - G7 * c * v - G8 * c * c
    return -H * h**2 * total


def TCOMA(n, R1, R2, z_object, h, H):
    """
    Tangential Coma for a thin lens
    Applied Optics and Optical Design by Conrady
    (eqn TL 10** on page 96 matches OSLO perfectly)
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - distance to axis in image plane       [m]
    returns
        tangential coma                                  [m]
    """
    return 3*SCOMA(n, R1, R2, z_object, h, H)


def AST(n_lens, R1, R2, z_object, h, H):
    """
    Transverse Astigmatism for a thin lens (untested)
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - distance to axis in image plane       [m]
    returns
        Astigmatism                                      [m]
    """
    phi = power(n_lens, R1, R2)
    z_image = 1/(1/z_object+phi)
    u_k = -h/z_image
    return -phi * H**2 * u_k/2


def PTZ(n_lens, R1, R2, z_object, h, H):
    """
    Petzval curvature for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - distance to axis in image plane       [m]
    returns
        Petzval curvature                                [m]
    """
    return AST(n_lens, R1, R2, z_object, h, H)/n_lens


def DIS(n_lens, R1, R2, z_object, h, H):
    """
    Distortion for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - distance to axis in image plane       [m]
    returns
        Distortion                                       [m]
    """
    return 0


def natural_stop(n_lens, R1, R2, z_object):
    """
    Natural stop position to eliminate coma in a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
    returns
        Natural stop position                            [m]
    """
    h = 1                    # doesn't affect stop position
    H = 1                    # same, these are just placeholders
    phi = power(n_lens, R1, R2)
    tsa = TSA(n_lens, R1, R2, z_object, h)
    coma = SCOMA(n_lens, R1, R2, z_object, h, H)
    Qp = coma / tsa * h / H
    ss = Qp/(phi + (1+Qp)/z_object)

    # if stop is to the right of the lens, return its image
    if np.isscalar(ss):
        if ss > 0:
            ss = 1/(1/ss + phi)
    else:
        for i, s in enumerate(ss):
            if s > 0:
                ss[i] = 1/(1/s + phi[i])
    return ss


def _coddington_Ls(n_lens, p, q):
    """
    Coddington's spherical aberration coefficient (third-order)
    args:
        n_lens - index of refraction of lens [-]
        p - position factor                  [-]
        q - shape factor                     [-]
    returns
        dimensionless shift in position      [-]
    """
    total = (n_lens+2)/(n_lens-1) * q**2 + 4 * (n_lens+1) * p * q
    total += (3*n_lens+2)*(n_lens-1)*p**2 + n_lens**3/(n_lens-1)
    Ls = total / 8 / n_lens / (n_lens-1)
    return Ls


def _jenkins_TSA(n_lens, R1, R2, z_object, h):
    """
    Transverse Spherical Aberration for a thin lens as given in
    Jenkins & White's _Fundamentals of Optics_
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        Transverse Spherical Aberration                  [m]
    """
    f = EFL(n_lens, R1, R2)
    z_paraxial = 1/(1/z_object+1/f)
    p = position_factor(z_object, z_paraxial)
    q = shape_factor(R1, R2)
    Ls = h**2 / f**3 * _coddington_Ls(n_lens, p, q)
    return -z_paraxial * h * Ls


def _jenkins_LSA(n_lens, R1, R2, z_object, h):
    """
    Longitudinal Spherical Aberration for a thin lens as given in
    Jenkins & White's _Fundamentals of Optics_
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        Longitudinal Spherical Aberration                [m]
    """
    phi = power(n_lens, R1, R2)
    z_paraxial = 1/(1/z_object+phi)
    p = position_factor(z_object, z_paraxial)
    q = shape_factor(R1, R2)
    Ls = h**2 * phi**3 * _coddington_Ls(n_lens, p, q)
    z_h = z_paraxial/(1+z_paraxial*Ls)
    return -z_paraxial * z_h * Ls


def _jenkins_CMA3(n_lens, R1, R2, z_object, h, H):
    """
    Sagittal coma for a thin lens from Fundamentals of Optics)
    (eqn 9m is multiplied by -f/3 times so it matches OSLO)
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        Sagittal coma                                    [m]
    """
    phi = power(n_lens, R1, R2)
    z_paraxial = 1/(1/z_object+phi)
    p = position_factor(z_object, z_paraxial)
    q = shape_factor(R1, R2)
    G = (2*n_lens+1)/(4*n_lens)
    W = (n_lens+1)/(4*n_lens*(n_lens-1))
    return -H*h**2*phi**2 * (G*p+W*q)


def min_blur(n, R1, R2, z_object, h):
    """
    Return the minimum blur size and its location relative to
    the paraxial focus
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        min_blur_diameter, defocus_for_min_blur          [m]
    """
    tsa = TSA(n, R1, R2, z_object, h)
    efl = EFL(n, R1, R2)
    D = 2 * h
    blur = tsa/2
    defocus = 3/2*tsa*efl/D
    return blur, defocus
