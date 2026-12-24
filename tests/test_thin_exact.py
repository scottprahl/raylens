"""Compare the aberrations of thin lenses with exact rays through both surfaces."""

import numpy as np
import pytest

from raylens import thin

AIR, WATER = 1.0, 1.33
SCALE = 0.02


def exact_error(lens, z_object, H, y_bar, x, y):
    """Trace a ray with Snell's law, and return its distance from the ideal image point.

    The ray crosses the lens at (x, y_bar + y) if there is no refraction.
    """
    z_image = lens.image_distance(z_object)
    n = [lens.n_before, lens.n_lens, lens.n_after]
    p = np.array([x, y_bar + y, 0.0])
    if np.isinf(z_object):
        d = np.array([0, H / z_image * n[2] / n[0], 1.0])
    else:
        d = p - np.array([0, H * n[2] * z_object / (n[0] * z_image), z_object])
        d *= np.sign(d[2])
    d /= np.linalg.norm(d)

    for i, R in enumerate((lens.R1, lens.R2)):
        # intersection with a sphere whose vertex is at the origin
        a, b = 1 / R, d[2] - np.dot(p, d) / R
        c = np.dot(p, p) / R - 2 * p[2]
        p = p + d * c / (b + np.sqrt(b * b - a * c))
        normal = np.array([0, 0, 1]) - p / R
        mu = n[i] / n[i + 1]
        cosine = np.dot(d, normal)
        d = mu * d + (np.sqrt(1 - mu**2 * (1 - cosine**2)) - mu * cosine) * normal

    p = p + d * (z_image - p[2]) / d[2]
    return p[0], p[1] - H


def exact_aberrations(lens, z_object, h, H, y_bar=0.0):
    """Return [TSC, CC, TAC, TPC, DC] from five exact rays, scaled down to the third-order limit."""

    def error(x, y):
        """Transverse error of a ray at relative pupil coordinates."""
        args = np.array([H, y_bar, x * h, y * h]) * SCALE
        return np.array(exact_error(lens, z_object, *args)) / SCALE**3

    dc = error(0, 0)[1]
    top, bottom, side = error(0, 1)[1], error(0, -1)[1], error(1, 0)
    cc = side[1] - dc
    # half aperture separates the cubic term from the linear one
    half = (error(0, 0.5)[1] - error(0, -0.5)[1]) / 2
    full = (top - bottom) / 2
    tsc = (full - 2 * half) / 0.75
    tangential = full - tsc
    sagittal = side[0] - tsc
    tac = (tangential - sagittal) / 2
    assert np.isclose((top + bottom) / 2 - dc, 3 * cc, rtol=0.01, atol=1e-4)
    return np.array([tsc, cc, tac, sagittal - tac, dc])


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER), (WATER, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -400.0, -250.0, 150.0])
def test_aberrations(n_before, n_after, z_object):
    """The stop is at the lens."""
    lens = thin.Lens(1.6, 40.0, -120.0, n_before=n_before, n_after=n_after)
    smith = lens.aberrations(z_object, 5.0, 6.0)
    assert np.allclose(smith, exact_aberrations(lens, z_object, 5.0, 6.0), rtol=0.01, atol=1e-4)
    seidel = lens.aberrations(z_object, 5.0, 6.0, seidel=True)
    assert np.allclose(seidel, 2 * n_after * 5.0 / lens.image_distance(z_object) * smith)


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -400.0, -250.0])
@pytest.mark.parametrize("z_stop", [-30.0, 0.0, 30.0])
def test_stop_shift(n_before, n_after, z_object, z_stop):
    """The chief ray passes through the center of the stop."""
    h, H = 5.0, 6.0
    lens = thin.Lens(1.6, 40.0, -120.0, n_before=n_before, n_after=n_after)
    z_image = lens.image_distance(z_object)
    if z_stop > 0:
        y_bar = -H * z_stop / (z_image - z_stop)
    elif np.isinf(z_object):
        y_bar = -z_stop * H / z_image * n_after / n_before
    else:
        # straight line from the top of the object through the center of the stop
        y_object = H * n_after * z_object / (n_before * z_image)
        y_bar = y_object * z_stop / (z_stop - z_object)
    expected = exact_aberrations(lens, z_object, h, H, y_bar)
    assert np.allclose(lens.aberrations_with_stop(z_object, h, H, z_stop), expected, rtol=0.01, atol=2e-4)


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -400.0, -250.0])
@pytest.mark.parametrize("shape", [-1.0, 3.0])
def test_natural_stop(n_before, n_after, z_object, shape):
    """There is no coma when the stop is at the natural position."""
    air = thin.Shaped(1.6, 60.0, shape)
    lens = thin.Lens(1.6, air.R1, air.R2, n_before=n_before, n_after=n_after)
    z_stop = lens.natural_stop(z_object)
    assert abs(lens.aberrations_with_stop(z_object, 5.0, 6.0, z_stop)[1]) < 1e-12


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -300.0])
def test_color(n_before, n_after, z_object):
    """The focus moves when the index of the lens changes from the C line to the F line."""
    n, abbe, h = 1.6, 40.0, 5.0
    delta = (n - 1) / abbe / 100

    def focus(index):
        """Image distance for this index of refraction."""
        return thin.Lens(index, 50.0, -150.0, n_before=n_before, n_after=n_after).image_distance(z_object)

    lens = thin.Lens(n, 50.0, -150.0, n_before=n_before, n_after=n_after, abbe=abbe)
    shift = 100 * (focus(n + delta / 2) - focus(n - delta / 2))
    assert np.isclose(lens.LchC(z_object, h), shift, rtol=1e-4)
    # halfway between the two foci, both cones have the same diameter
    assert np.isclose(lens.blurs(z_object, h, 1.0)[1], abs(shift) * h / focus(n), rtol=1e-4)


@pytest.mark.parametrize("z_object", [-np.inf, -300.0, -150.0])
def test_smallest_spherical_blur(z_object):
    """Search for the plane where a fan of rays is narrowest."""
    lens = thin.Lens(1.5, 60.0, -300.0)
    h, z_image = 5.0, lens.image_distance(z_object)
    pupil = np.linspace(0, 1, 401)
    planes = z_image + np.linspace(-1.5, 0.5, 2001) * abs(lens.SC(z_object, h))
    # third-order height at the image, and the slope of each ray
    heights = lens.TSC(z_object, h) * pupil**3 - np.outer(planes - z_image, pupil * h / z_image)
    radius = np.abs(heights).max(axis=1)
    best = planes[np.argmin(radius)]
    assert np.isclose(lens.spherical_blur_location(z_object, h), best, atol=0.002 * abs(lens.SC(z_object, h)))
    assert np.isclose(lens.blurs(z_object, h, 1.0)[0], 2 * radius.min(), rtol=0.01)
