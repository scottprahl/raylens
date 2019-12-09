# pylint: disable=invalid-name
# pylint: disable=line-too-long
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=unused-argument
# pylint: disable=blacklisted-name

"""
Useful routines for a single thin lens

    Use like this
        import pyparaxial.thin_lens as thin

Relations between the third-order aberration names:

Seidel   Smith    OSLO
   S_1     TSC     SA3   W040   transverse spherical contribution
   S_2      CC    CMA3   W131   sagittal coma contribution
   S_3     TAC    AST3   W222   transverse astigmatism contribution
   S_4     TPC    PTZ3   W220?  transverse Petzval contribution
   S_5      DC    DIS3   W311   distortion contribution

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
    'u_k_prime',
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
    'min_spherical_blur',
    'min_chromatic_blur',
    'min_comatic_blur',
    'min_astigmatic_blur',
    'min_total_blur',
    'min_spherical_blur_location',
    'min_astigmatic_blur_location',
    'natural_stop',
    'aberrations',
    'aberrations_with_stop',
]

import numpy as np
import matplotlib.pyplot as plt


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


def u_k_prime(n_lens, R1, R2, z_object, h):
    """
    Calculate the final slope of the axial ray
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
    z_image = image_distance(f, z_object)
    return -h/z_image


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


def TSC(n_lens, R1, R2, z_object, h, seidel=False):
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
    z_image = 1/(1/z_object+phi)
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
    tsc = -h**3 * z_image * s1
    if seidel:
        s = -2*(1.0)*u_k_prime(n_lens, R1, R2, z_object, h)
        return s*tsc

    return tsc


def CC(n_lens, R1, R2, z_object, h, H, seidel=False):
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
    cc = -H * h**2 * total
    if seidel:
        s = -2*(1.0)*u_k_prime(n_lens, R1, R2, z_object, h)
        return s*cc
    return cc


def TAC(n_lens, R1, R2, z_object, h, H, seidel=False):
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
    tac = phi * H**2 * u_k_prime(n_lens, R1, R2, z_object, h) / 2
    if seidel:
        s = -2*(1.0)*u_k_prime(n_lens, R1, R2, z_object, h)
        return s*tac
    return tac


def TPC(n_lens, R1, R2, z_object, h, H, seidel=False):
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
    tpc = TAC(n_lens, R1, R2, z_object, h, H)/n_lens
    if seidel:
        s = -2*(1.0)*u_k_prime(n_lens, R1, R2, z_object, h)
        return s*tpc
    return tpc


def DC(n_lens, R1, R2, z_object, h, H, seidel=False):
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
    tsc = TSC(n_lens, R1, R2, z_object, h)
    sc = tsc/(-u_k_prime(n_lens, R1, R2, z_object, h))
    return sc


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
    tac = TAC(n_lens, R1, R2, z_object, h, H)
    tc = tac/(-u_k_prime(n_lens, R1, R2, z_object, h))
    return tc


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
    tpc = TPC(n_lens, R1, R2, z_object, h, H)
    tc = tpc/(-u_k_prime(n_lens, R1, R2, z_object, h))
    return tc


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

    # axial position assuming the stop is an entrance pupil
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


def min_spherical_blur_location(n_lens, R1, R2, z_object, h):
    """
    Return the location for minimum spherical blur
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        location of minimum spherical blur               [m]
    """
    efl = EFL(n_lens, R1, R2)
    z_image = image_distance(efl,z_object)
    D = 2 * h
    f_number = efl/D
    tsc = TSC(n_lens, R1, R2, z_object, h)
    defocus = 1.5 * tsc * f_number
    return defocus + z_image


def min_astigmatic_blur_location(n_lens, R1, R2, z_object, h, H):
    """
    Return the location for minimum astigmatic blur
    (halfway between the sagittal focus and the tangential focus)
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
    returns
        location of minimum astigmatic blur              [m]
    """
    z_image = image_distance(efl,z_object)
    efl = EFL(n_lens, R1, R2)
    tac = TAC(n_lens, R1, R2, z_object, h, H)
    ac = AC(n_lens, R1, R2, z_object, h, H)
    defocus = 0.5 * (tac+ac)
    return defocus + z_image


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
        min_blur_diameter                                [m]
    """
    tsc = TSC(n_lens, R1, R2, z_object, h)
    blur = abs(tsc/2)
    return blur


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
    sph_blur = min_spherical_blur(n_lens, R1, R2, z_object, h)
    chr_blur = min_chromatic_blur(n_lens, R1, R2, abbe, h)
    com_blur = min_comatic_blur(n_lens, R1, R2, z_object, h, H)
    ast_blur = min_astigmatic_blur(n_lens, R1, R2, z_object, h, H)
    total = sph_blur + chr_blur + com_blur + ast_blur
    return total


def aberrations(n_lens, R1, R2, z_object, h, H, seidel=False):
    """
    Return the third-order aberrations for a thin lens in air
    args:
        n_lens   - index of refraction of lens           [-]
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        H        - height of ray in image plane          [m]
        seidel   - set to True to get Seidel coefficients
    returns
        [TSC,CC,TAC,TPC,DC]                              [m]
    """
    tsc = TSC(n_lens, R1, R2, z_object, h, seidel=seidel)
    cc = CC(n_lens, R1, R2, z_object, h, H, seidel=seidel)
    tac = TAC(n_lens, R1, R2, z_object, h, H, seidel=seidel)
    tpc = TPC(n_lens, R1, R2, z_object, h, H, seidel=seidel)
    dc = DC(n_lens, R1, R2, z_object, h, H, seidel=seidel)
    return np.array([tsc, cc, tac, tpc, dc])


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
            if np.isscalar(z_image):
                zi = z_image
            else:
                zi = z_image[i]
            if z > 0:
                h_bar[i] = -z/(zi-z)*H
            else:
                h_bar[i] = -z/zi*H
    return h_bar


def aberrations_with_stop(n_lens, R1, R2, z_object, h, H, z_stop, seidel=False):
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
    S1, S2, S3, S4, S5 = aberrations(
        n_lens, R1, R2, z_object, h, H, seidel=seidel)

    f = EFL(n_lens, R1, R2)
    z_image = image_distance(f, z_object)

    h_bar = _calculate_h_bar(z_stop, z_image, H)
    Q = h_bar/h

    if np.isscalar(Q):
        S1_star = S1
        S4_star = S4
    else:
        S1_star = np.full_like(Q, S1)
        S4_star = np.full_like(Q, S4)

    S2_star = S2 + Q * S1
    S3_star = S3 + 2 * Q * S2 + Q**2 * S1
    S5_star = S5 + Q*S4 + 3*Q*S3 + 3*Q**2*S2 + Q**3*S1

    return np.array([S1_star, S2_star, S3_star, S4_star, S5_star])


def draw_stop(z, d, text=''):
    """
    Draw an aperture
    args:
        z        - position of aperture
        d        - diameter of aperture
        text     - a label for the aperture
    returns
        nothing
    """
    bar = 2
    r = abs(d/2)
    plt.plot([z-bar, z+bar], [r, r], color='b')
    plt.plot([z-bar, z+bar], [-r, -r], color='b')
    plt.plot([z, z], [r, 5*r], color='b')
    plt.plot([z, z], [-r, -5*r], color='b')
    plt.text(z, -r, text, ha='right', va='top')


def draw_arrow(z, h, text='', arrow_size=0.05):
    """
    Draw a vertical arrow with base on the optical axis
    args:
        z          - position of arrow
        h          - height of arrow
        text       - a label for the arrow
        arrow_size - relative size of arrow head
    returns
        nothing
    """
    dh = arrow_size*h
    plt.plot([z-dh, z, z+dh], [h-dh, h, h-dh], 'k')
    plt.plot([z, z], [0, h], color='k')
    if text != '':
        plt.text(z, 0, text, ha='center', va='top')


def draw_lens(f, z, D, text='', arrow_size=0.05):
    """
    Draw a simple lens
    args:
        f          - focal length of lens
        z          - position of lens
        D          - diameter of lens
        text       - a label for the lens
        arrow_size - relative size of arrow on lens
    returns
        nothing
    """
    r = abs(D/2)
    dh = arrow_size*r * np.sign(f)

    plt.plot([z-dh, z, z+dh], [r-dh, r, r-dh], color='black')
    plt.plot([z-dh, z, z+dh], [-r+dh, -r, -r+dh], color='black')

    plt.plot([z, z], [-r, r], color='k')
    if text != '':
        plt.text(z, -r, text, ha='center', va='top')


def draw_axial_ray(f, z_object, h_lens, z_stop=None, D_stop=None, virtual=True):
    """
    Draw an axial ray from base of object through lens (at z=0)
    when a stop is present, it will be a marginal ray set by the stop
    * not really tested for objects on the right side of the lens
    args:
        f          - focal length of lens
        z_object   - position of lens
        h_lens     - diameter of lens
        z_stop     - location of aperture stop
        D_stop     - diameter of aperture stop
        virtual    - include lines to virtual image
    returns
        nothing
    """
    z_image = image_distance(f, z_object)

    if z_stop:
        # only bother with the stop if it is involved
        if z_object < z_stop < 0:
            h_lens = D_stop/2 * z_object/(z_object-z_stop)
        if 0 < z_stop < z_image:
            h_lens = D_stop/2 * z_image/(z_image-z_stop)

    if z_image > 0:
        plt.plot([z_object, 0, z_image], [0, h_lens, 0], 'b')
    else:
        plt.plot([z_object, 0, -z_image], [0, h_lens, 2*h_lens], 'b')
        if virtual:
            plt.plot([0, z_image], [h_lens, 0], ':b')


def draw_principal_ray(f, z_object, h_object, z_stop=None, D_stop=None, virtual=True):
    """
    Draw an principal ray from top of object through lens (at z=0)
    args:
        f          - focal length of lens
        z_object   - position of lens
        h_lens     - diameter of lens
        z_stop     - location of aperture stop
        D_stop     - diameter of aperture stop
        virtual    - include lines to virtual image
    returns
        nothing
    """
    z_image = image_distance(f, z_object)
    mag = z_image/z_object
    hp = h_object * mag
    h_lens = 0
    if z_stop:
        # only bother with the stop if it is involved
        if z_object < z_stop < 0:
            h_lens = -h_object * z_stop/(z_object-z_stop)
        if 0 < z_stop < z_image:
            h_lens = -hp * z_stop/(z_image-z_stop)

    if z_image > 0:
        plt.plot([z_object, 0, z_image], [h_object, h_lens, hp], 'r')
    else:
        plt.plot([z_object, 0, -z_image],
                 [h_object, h_lens, -hp+2*h_lens], 'r')
        if virtual:
            plt.plot([0, z_image], [h_lens, hp], ':r')


def draw_object_ray(f, z_object, h_object, virtual=True):
    """
    Draw horizontal ray from top of object through lens (at z=0)
    args:
        f          - focal length of lens
        z_object   - position of lens
        h_lens     - diameter of lens
        virtual    - include lines to virtual image
    returns
        nothing
    """
    z_image = image_distance(f, z_object)
    mag = z_image/z_object
    hp = h_object * mag
    if z_image > 0:
        plt.plot([z_object, 0, z_image], [h_object, h_object, hp], 'g')
    else:
        plt.plot([z_object, 0, -z_image],
                 [h_object, h_object, 2*h_object-hp], 'g')
        if virtual:
            plt.plot([0, z_image], [h_object, hp], ':g')


def draw_system(f, D, z_object, h_object, z_stop=None, D_stop=None, virtual=True, rays=True):
    """
    Draw a ray trace for a lens with diameter D located at z=0
    args:
        f          - focal length of lens
        D          - diameter of lens
        z_object   - position of object
        h_object   - diameter of object
        virtual    - include lines to virtual image
        rays       - include rays in drawing
    returns
        nothing
    """
    z_image = image_distance(f, z_object)
    mag = z_image/z_object
    hp = h_object * mag
    draw_lens(f, 0, D)
    draw_arrow(z_object, h_object)
    if z_stop:
        draw_stop(z_stop, D_stop)
    if rays:
        draw_axial_ray(f, z_object, D/2, z_stop=z_stop,
                       D_stop=D_stop, virtual=virtual)
        draw_object_ray(f, z_object, h_object, virtual=virtual)
        draw_principal_ray(f, z_object, h_object, z_stop=z_stop,
                           D_stop=D_stop, virtual=virtual)
        draw_arrow(z_image, hp)
    plt.plot([-f, f], [0, 0], 'o', color='black', markersize=6)
    plt.axhline(0, color='black', linestyle='-.')
