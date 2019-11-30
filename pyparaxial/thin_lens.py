# pylint: disable=invalid-name
# pylint: disable=line-too-long
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=unused-argument

"""
Useful routines for a single thin lens

    Use like this
        import pyparaxial.thin_lens as thin

Relations between the third-order aberration names:

Seidel   Smith    OSLO
   S_1     TSC     SA3   transverse spherical contribution
   S_2      CC    CMA3   sagittal coma contribution
   S_3     TAC    AST3   transverse astigmatism contribution
   S_4     TPC    PTZ3   transverse Petzval contribution
   S_5      DC    DIS3   distortion contribution

            SC           longitudinal spherical contribution
           3CC           tangential coma contribution
            AC           longitudinal astigmatism contribution
            PC           longitudinal Petzval contribution
            
Relation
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
    'CC_free_shape',
    'TSC_min_shape',
    'TSC',
    'CC',
    'TAC',
    'TPC',
    'DC',
    'SC',
    'CC3',
    'AC',
    'PC',
    'Seidel',
    'min_spherical_blur',
    'min_chromatic_blur',
    'min_comatic_blur',
    'min_astigmatic_blur',
    'min_total_blur',
    'natural_stop',
    'Seidel_with_stop',
    'aberrations',
    'aberrations_with_stop',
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


def CC_free_shape(n_lens, f, z_object):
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
    G = (2*n_lens+1)/(4*n_lens)
    W = (n_lens+1)/(4*n_lens*(n_lens-1))
    shape = -G/W * p
    return shape


def TSC_min_shape(n_lens, f, z_object):
    """
    Find the lens shape that minimizes transverse spherical aberration
    args:
        n_lens   - index of refraction of lens     [-]
        f        - focal length of thin lens       [m]
        z_object - location of object              [m]
    returns:
        lens shape that minimizes TSC              [-]
    """
    z_image = 1/(1/z_object+1/f)   # paraxial image distance
    p = position_factor(z_object, z_image)
    shape = -2*(n_lens**2-1)*p/(n_lens+2)
    return shape


def TSC(n_lens, R1, R2, z_object, h):
    """
    Transverse Spherical Aberration for a thin lens from
    Applied Optics and Optical Design by Conrady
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
    phi = power(n_lens, R1, R2)
    z_paraxial = 1/(1/z_object+phi)
    c1 = 1/R1
    v = 1/z_object
    c = 1/R1-1/R2
    G1 = n_lens**2*(n_lens-1)/2
    G2 = (2*n_lens+1)*(n_lens-1)/2
    G3 = (3*n_lens+1)*(n_lens-1)/2
    G4 = (n_lens+2)*(n_lens-1)/2/n_lens
    G5 = 2*(n_lens**2-1)/n_lens
    G6 = (3*n_lens+2)*(n_lens-1)/2/n_lens
    s1 = G1*c*c*c - G2*c*c*c1 + G3*c*c*v
    s1 += G4*c*c1*c1 - G5*c*c1*v + G6*c*v*v
    return -h**3 * z_paraxial * s1


def CC(n_lens, R1, R2, z_object, h, H):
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
    G5 = (n_lens**2-1)/(2*n_lens)
    G7 = (2*n_lens+1)*(n_lens-1)/(2*n_lens)
    G8 = n_lens*(n_lens-1)/2
    total = G5 * c * c1 - G7 * c * v - G8 * c * c
    return -H * h**2 * total


def TAC(n_lens, R1, R2, z_object, h, H):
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
    u_k = h/z_image
    return -phi * H**2 * u_k/2


def TPC(n_lens, R1, R2, z_object, h, H):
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
    return TAC(n_lens, R1, R2, z_object, h, H)/n_lens


def DC(n_lens, R1, R2, z_object, h, H):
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


def SC(n_lens, R1, R2, z_object, h):
    """
    Longitudinal Spherical Aberration for a thin lens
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
    tsc = TSC(n_lens, R1, R2, z_object, h)
    return tsc*z_paraxial/(h-tsc)


def CC3(n_lens, R1, R2, z_object, h, H):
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
    return 3*CC(n_lens, R1, R2, z_object, h, H)


def AC(n_lens, R1, R2, z_object, h, H):
    """
    Longitudinal astigmatism for a thin lens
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
    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)
    u_k_prime = h/z_image
    return TAC(n_lens, R1, R2, z_object, h, H)/(-u_k_prime)


def PC(n_lens, R1, R2, z_object, h, H):
    """
    Longitudinal Petzval for a thin lens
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
    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)
    u_k_prime = h/z_image
    return TPC(n_lens, R1, R2, z_object, h, H)/(-u_k_prime)


def tangential_curvature(n_lens, R1, R2, z_object, h, H):
    """
    Tangential curvature of a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - distance to axis in image plane       [m]
    returns
        Tangential Curvature                             [m]
    """
    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)
    u_k_prime = h/z_image

    ac = AC(n_lens, R1, R2, z_object, h, H)
    pc = PC(n_lens, R1, R2, z_object, h, H)
    z_t = pc + 3 * ac
    return z_t
    
def natural_stop(n_lens, R1, R2, z_object):
    """
    Natural stop position to eliminate coma in a thin lens
    see Hopkins 1950 page 103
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
    tsc = TSC(n_lens, R1, R2, z_object, h)
    coma = CC(n_lens, R1, R2, z_object, h, H)
    Qp = coma / tsc * h / H

    ## axial position assuming the stop is an entrance pupil
    ss = Qp/(phi + (1+Qp)/z_object)

    # if axial position is positive, recalculate becase stop is an exit pupil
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


def _jenkins_TSC(n_lens, R1, R2, z_object, h):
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


def _jenkins_SC(n_lens, R1, R2, z_object, h):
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


def min_spherical_blur(n_lens, R1, R2, z_object, h):
    """
    Return the minimum spherical blur diameter and its location relative to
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
    efl = EFL(n_lens, R1, R2)
    D = 2 * h
    f_number = efl/D
    tsc = TSC(n_lens, R1, R2, z_object, h)
    blur = abs(tsc/2)
    defocus = 1.5 * tsc * f_number
    return blur, defocus


def min_chromatic_blur(n_lens, R1, R2, abbe, h):
    """
    Return the minimum chromatic blur diameter.
    Its location will be close to that for minimum spherical blur
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        abbe     - Abbe number                           [-]
        h        - height of ray at lens                 [m]
    returns
        min_chromatic_blur_diameter                      [m]
    """
    efl = EFL(n_lens, R1, R2)
    D = 2 * h
    f_number = efl/D
    blur = efl/(2*abbe*f_number)
    return abs(blur)


def min_comatic_blur(n_lens, R1, R2, z_object, h, H):
    """
    Return the minimum comatic blur diameter.  Its location will be close
    to that for minimum spherical blur and is not calculated
    the paraxial focus
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        min_comatic_blur_diameter                        [m]
    """
    return abs(CC(n_lens, R1, R2, z_object, h, H))


def min_astigmatic_blur(n_lens, R1, R2, z_object, h, H):
    """
    Return the minimum comatic blur diameter.
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        min_comatic_blur_diameter                        [m]
    """
    return abs(2*TAC(n_lens, R1, R2, z_object, h, H))


def min_total_blur(n_lens, R1, R2, abbe, z_object, h, H):
    """
    Return the minimum astigmatic blur diameter.
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        min_comatic_blur_diameter                        [m]
    """
    sph_blur, dz = min_spherical_blur(n_lens, R1, R2, z_object, h)
    chr_blur = min_chromatic_blur(n_lens, R1, R2, abbe, h)
    com_blur = min_comatic_blur(n_lens, R1, R2, z_object, h, H)
    ast_blur = min_astigmatic_blur(n_lens, R1, R2, z_object, h, H)
    total = sph_blur + chr_blur + com_blur + ast_blur
    return total, dz


def Seidel(n_lens, R1, R2, z_object, h, H):
    """
    Return the Seidel aberrations S1..S5
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        Seidel Aberration coefficients                   [m]
    """
    n_prime = 1
    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)
    u_k_prime = h/z_image
    s_factor = -2*n_prime*u_k_prime
    S1 = s_factor * TSC(n_lens, R1, R2, z_object, h)
    S2 = s_factor * CC(n_lens, R1, R2, z_object, h, H)
    S3 = s_factor * TAC(n_lens, R1, R2, z_object, h, H)
    S4 = s_factor * TPC(n_lens, R1, R2, z_object, h, H)
    S5 = s_factor * DC(n_lens, R1, R2, z_object, h, H)
    return np.array([S1, S2, S3, S4, S5])

def _calculate_h_bar(z_stop, z_image, H):
    """
    Return the height of the principal ray at the thin lens
    (this ray passes through the center of the stop, the lens,
    and ends up at H in the image plane)
    args:
        z_stop   - location of the stop                 [m]
        z_image  - location of image                    [m]
        H        - height of ray in image plane         [m]
    returns
        h_bar                                           [m]
    """
    # deal with stops as entrance or exit pupils
    if np.isscalar(z_stop):
        if z_stop > 0:
            h_bar = -z_stop/(z_image-z_stop)*H
        else:
            h_bar = -z_stop/z_image*H
    else:
        h_bar = np.empty_like(z_stop)
        for i, z in enumerate(z_stop):
            if z > 0:
                h_bar[i] = -z/(z_image-z)*H
            else:
                h_bar[i] = -z/z_image*H
    return h_bar


def Seidel_with_stop(n_lens, R1, R2, z_object, h, H, z_stop):
    """
    Return the Seidel aberrations S1..S5 accounting for a stop
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
        z_stop   - location of stop (relative to lens)   [m]
    returns
        stop-shifted Seidel aberration                   [m]
    """
    S1, S2, S3, S4, S5 = Seidel(n_lens, R1, R2, z_object, h, H)

    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)
    mag = z_image/z_object

    h_bar = _calculate_h_bar(z_stop, z_image, H)
    Q = h_bar/h

    if np.isscalar(Q):
        S1_star = S1
        S4_star = S4
    else:
        S1_star = np.full_like(Q,S1)
        S4_star = np.full_like(Q,S4)
        
    S2_star = S2 + Q * S1
    S3_star = S3 + 2 * Q * S2 + Q**2 * S1
    S5_star = S5 + Q*S4 + 3*Q*S3 + 3*Q**2*S2 + Q**3*S1

    return np.array([S1_star, S2_star, S3_star, S4_star, S5_star])
    

def aberrations(n_lens, R1, R2, z_object, h, H, kind='Seidel'):
    """
    Return the Seidel aberrations S1..S5 for a thin lens in air
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        Seidel Aberration coefficients                   [m]
    """
    tsc = TSC(n_lens, R1, R2, z_object, h)
    cc = CC(n_lens, R1, R2, z_object, h, H)
    tac = TAC(n_lens, R1, R2, z_object, h, H)
    tpc = TPC(n_lens, R1, R2, z_object, h, H)
    dc = DC(n_lens, R1, R2, z_object, h, H)
    aber = np.array([tsc,cc,tac,tpc,dc])
    
    if kind=='Seidel':
        n_prime = 1
        f = EFL(n_lens, R1, R2)
        z_image = image_distance(f, z_object)
        u_k_prime = h/z_image
        seidel_factor = -2*n_prime*u_k_prime
        return seidel_factor * aber
    return aber


def aberrations_with_stop(n_lens, R1, R2, z_object, h, H, z_stop, kind='Seidel'):
    """
    Return the Seidel aberrations S1..S5 accounting for a stop
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
        z_stop   - location of stop (relative to lens)   [m]
    returns
        stop-shifted Seidel aberration                   [m]
    """
    S1, S2, S3, S4, S5 = aberrations(n_lens, R1, R2, z_object, h, H, kind=kind)

    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)

    h_bar = _calculate_h_bar(z_stop, z_image, H)
    Q = h_bar/h

    if np.isscalar(Q):
        S1_star = S1
        S4_star = S4
    else:
        S1_star = np.full_like(Q,S1)
        S4_star = np.full_like(Q,S4)
        
    S2_star = S2 + Q * S1
    S3_star = S3 + 2 * Q * S2 + Q**2 * S1
    S5_star = S5 + Q*S4 + 3*Q*S3 + 3*Q**2*S2 + Q**3*S1

    return np.array([S1_star, S2_star, S3_star, S4_star, S5_star])
