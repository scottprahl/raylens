"""Paraxial formulas that also work for afocal systems and for images at infinity."""

import numpy as np


def divide(a, b):
    """Return a/b, or infinity when b is zero."""
    if np.ndim(b) == 0 and b == 0:
        return np.inf
    return a / b


def add_powers(*powers):
    """Return the sum of the powers, which is exactly zero if they cancel apart from rounding errors."""
    total = sum(powers)
    if np.ndim(total) == 0 and abs(total) <= 1e-14 * sum(abs(p) for p in powers):
        return 0.0
    return total


def conjugate(a, b, c, d, s):
    """
    Return the distance to the image behind a system.

    The matrix [[a, b], [c, d]] acts on the height of a ray and on the product of
    its angle and the index of refraction.  Distances are divided by the index.

    Args:
        a: first row of matrix
        b: first row of matrix
        c: second row of matrix, the negative of the power
        d: second row of matrix
        s: distance from object to system, positive for a real object
    """
    if np.ndim(s) == 0 and s == 0:
        return divide(-b, d)
    return divide(-(a + b / s), c + d / s)


def magnification(c, d, s):
    """Return the transverse magnification of the system described in `conjugate`."""
    if np.ndim(c) == 0 and c == 0:
        return 1 / d
    return divide(1, c * s + d)


def aplanatic_index(f, z_object):
    """Return the index of an aplanatic lens in air, and whether its front face is concentric with the object."""
    if not np.isfinite(z_object):
        raise ValueError("Aplanatic lens requires a finite object distance")

    is_concentric = z_object != 0 and -2 * f / z_object > 1
    n_lens = divide(f, z_object + f) if is_concentric else 1 + z_object / f
    if not 1 < n_lens < np.inf:
        raise ValueError(
            "No aplanatic lens for f=%g and z_object=%g because its index would be %.3f" % (f, z_object, n_lens)
        )
    return n_lens, is_concentric


def two_powers(m, s, gap, s_image):
    """
    Return the powers of two surfaces or thin lenses that form a given image.

    All distances are divided by the index of refraction.

    Args:
        m: transverse magnification
        s: position of the object relative to the first surface
        gap: distance between the surfaces
        s_image: position of the image relative to the second surface
    """
    if gap <= 0:
        raise ValueError("The distance between the two surfaces must be positive")
    if m == 0:
        raise ValueError("The magnification cannot be zero")
    if s == 0 or s_image == 0:
        raise ValueError("The object and the image cannot be on a surface")
    return (m * s - m * gap - s_image) / (m * s * gap), (gap - m * s + s_image) / (gap * s_image)
