# pylint: disable=invalid-name
# pylint: disable=line-too-long
# pylint: disable=too-many-arguments
"""
Useful routines for thick lenses

    Use like this
        import pyparaxial.thick_lens as thick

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
    'axial_magnification',
    'shape_factor',
    'coma_coefficient',
    'coma',
    'tsa',
    'lsa',
    'astigmatism',
    'distortion',
    'shape_for_minimum_lsa',
    'shape_for_minimum_coma'
]


def power(n_lens, R1, R2, t=0, n_before=1, n_after=1):
    """
    Effective power of a thick lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        power of the lens [diopters]
    """
    phi1 = (n_lens - n_before)/R1
    phi2 = (n_after - n_lens)/R2
    return phi1 + phi2 - t*phi1*phi2/n_lens


def EFL(n_lens, R1, R2, t=0, n_before=1, n_after=1):
    """
    Effective focal length of a thick lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        effective focal length [m]
    """
    phi = power(n_lens, R1, R2, t, n_before, n_after)
    return 1/phi


def BFL(n_lens, R1, R2, t=0, n_before=1, n_after=1):
    """
    Back focal length of a thick lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        back focal length [m]
    """
    phi = power(n_lens, R1, R2, t, n_before, n_after)
    phi1 = (n_lens - n_before)/R1
    return (1-t*phi1*n_after/n_lens)/phi


def FFL(n_lens, R1, R2, t=0, n_before=1, n_after=1):
    """
    Front focal length of a thick lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        front focal length [m]
    """
    phi = power(n_lens, R1, R2, t, n_before, n_after)
    phi2 = (n_after - n_lens)/R2
    return (t*phi2*n_before/n_lens-1)/phi


def hiatus(n_lens, R1, R2, t=0, n_before=1, n_after=1):
    """
    Hiatus or distance between principal planes
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        separation between principal planes [m]
    """
    phi = power(n_lens, R1, R2, t, n_before, n_after)
    phi1 = (n_lens - n_before)/R1
    phi2 = (n_after - n_lens)/R2
    delta_star = -t*n_after/n_lens*phi1/phi
    delta = t*n_before/n_lens*phi2/phi
    return t-delta+delta_star


def cardinal_points(n_lens, R1, R2, t=0, n_before=1, n_after=1):
    """
    Cardinal points relative to front vertex of thick lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    efl = EFL(n_lens, R1, R2, t, n_before, n_after)
    bfl = BFL(n_lens, R1, R2, t, n_before, n_after)
    ffl = FFL(n_lens, R1, R2, t, n_before, n_after)
    sep = hiatus(n_lens, R1, R2, t, n_before, n_after)
    return [ffl, 0, ffl+efl, ffl+efl+sep, t, t+bfl]


def image_distance(n_lens, R1, R2, z_object, t=0, n_before=1, n_after=1):
    """
    Image location of an object passing through a thick lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        image position [m]
    """

    phi = power(n_lens, R1, R2, t, n_before, n_after)
    z_image = n_after/(n_before/z_object + phi)
    return z_image


def object_distance(n_lens, R1, R2, z_image, t=0, n_before=1, n_after=1):
    """
    Object location of an image created with a thick lens
    UNTESTED!!!!
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface [m]
        R2       - radius of curvature of second surface [m]
        z_image  - location of image [m]
        t        - thickness of lens at center [m]
        n_before - index of refraction before lens
        n_after  - index of refraction after lens
    returns
        object position [m]
    """

    phi = power(n_lens, R1, R2, t, n_before, n_after)
    z_object = n_before/(n_after/z_image - phi)
    return z_object


def transverse_magnification(n_lens, R1, R2, z_object, t=0, n_before=1, n_after=1):
    """
    Transverse magnification of an object passing through a thick lens
    args:
        n_lens  - index of refraction of lens
        R1      - radius of curvature of first surface [m]
        R2      - radius of curvature of second surface [m]
        z_object- location of object [m]
        t       - thickness of lens at center [m]
        n_env   - index of refraction of environment
    returns
        transverse magnification of image [m]
    """
    z_image = image_distance(n_lens, R1, R2, z_object, t, n_before, n_after)
    return (z_image/n_after)/(z_object/n_before)


def axial_magnification(n_lens, R1, R2, z_object, t=0, n_before=1, n_after=1):
    """
    Transverse magnification of an object passing through a thick lens
    args:
        n_lens  - index of refraction of lens
        R1      - radius of curvature of first surface [m]
        R2      - radius of curvature of second surface [m]
        z_object- location of object [m]
        t       - thickness of lens at center [m]
        n_env   - index of refraction of environment
    returns
        transverse magnification of image [m]
    """
    z_image = image_distance(n_lens, R1, R2, z_object, t, n_before, n_after)
    return z_image**2/z_object**2


def position_factor(z_object, z_image):
    """
    Coddington's position factor for a lens
    args:
        z_object - location of object [m]
        z_image  - location of image [m]
    returns
        the position factor
    """
    return (z_image+z_object)/(z_image-z_object)


def shape_factor(R1, R2):
    """
    Coddington's shape factor for a lens
    args:
        R1 - radius of curvature of first surface [m]
        R2 - radius of curvature of second surface [m]
    returns:
        the shape factor
    """
    return (R1+R2)/(R2-R1)


def coma_coefficient(n_lens, R1, R2, z_object):
    """
    Coma for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        y        - distance to axis in image plane       [m]
    returns
        total coma [m]
    """
    f = EFL(n_lens, R1, R2)
    z_image = 1/(1/z_object+1/f)   # paraxial image distance

    p = position_factor(z_object, z_image)
    q = shape_factor(R1, R2)

    G = 3 * (2*n_lens+1)/(4*n_lens)
    W = 3 * (n_lens+1)/(4*n_lens*(n_lens-1))
    return -3 / f**3 * (G*p+W*q)


def coma(n_lens, R1, R2, z_object, h, y):
    """
    Coma for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        y        - distance to axis in image plane       [m]
    returns
        total coma [m]
    """
    return y * h**2 * coma_coefficient(n_lens, R1, R2, z_object)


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


def tsa_coefficient(n_lens, R1, R2, z_object):
    """
    Transverse Spherical Aberrations for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
    returns
        Transverse Spherical Aberration Coefficient [-]
    """
    f = EFL(n_lens, R1, R2)  # will be negative when in front of lens
    z_image = 1/(1/z_object+1/f)  # paraxial image distance

    p = position_factor(z_object, z_image)
    q = shape_factor(R1, R2)

    return -(z_image / f**3) * coddington_Ls(n_lens, p, q)


def tsa(n_lens, R1, R2, z_object, h):
    """
    Transverse Spherical Aberrations for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        Transverse Spherical Aberration [m]
    """
    return h**3 * tsa_coefficient(n_lens, R1, R2, z_object)


def lsa(n_lens, R1, R2, z_object, h):
    """
    Longitudinal Spherical Aberration for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
    returns
        LSA [m]
    """
    f = EFL(n_lens, R1, R2)
    z_image = 1/(1/z_object+1/f)

    p = position_factor(z_object, z_image)
    q = shape_factor(R1, R2)

    Ls = h**2 / f**3 * coddington_Ls(n_lens, p, q)
    sh = z_image/(1+z_image*Ls)
    return -z_image * sh * Ls


def astigmatism(n_lens, R1, R2, z_object, h, y):
    """
    Astigmatism Aberration for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        y        - distance to axis in image plane       [m]
    returns
        LSA [m]
    """

    f = EFL(n_lens, R1, R2)
    z_image = 1/(1/z_object+1/f)
    return -(h*y)**2/(2*f*z_image**2)


def distortion(n_lens, R1, R2, z_object, h, y):
    """
    Distortion Aberration for a thin lens
    args:
        n_lens   - index of refraction of lens
        R1       - radius of curvature of first surface  [m]
        R2       - radius of curvature of second surface [m]
        z_object - location of object                    [m]
        h        - height of ray at lens                 [m]
        y        - distance to axis in image plane       [m]
    returns
        LSA [m]
    """

    f = EFL(n_lens, R1, R2)
    z_image = 1/(1/z_object+1/f)
    return -(h*y)**2 * (n_lens+1)/(4*n_lens*f*z_image**2)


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
