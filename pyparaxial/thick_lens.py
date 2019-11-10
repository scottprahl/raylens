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
