"""Compare the aberrations of thin and thick lenses with exact rays through both surfaces."""

import numpy as np
import pytest

from raylens import thick, thin

AIR, WATER = 1.0, 1.33
SCALE = 0.02


def exact_error(lens, z_object, H, y_bar, x, y):
    """Trace a ray with Snell's law, and return its distance from the ideal image point.

    The ray crosses the plane of the front vertex at (x, y_bar + y) if there is no refraction.
    """
    z_image = lens.image_distance(z_object)
    n = [lens.n_before, lens.n_lens, lens.n_after]
    p = np.array([x, y_bar + y, 0.0])
    if np.isinf(z_object):
        d = np.array([0, H / lens.EFL() / n[0], 1.0])
    else:
        d = p - np.array([0, H / lens.transverse_magnification(z_object), z_object])
        d *= np.sign(d[2])
    d /= np.linalg.norm(d)

    for i, R in enumerate((lens.R1, lens.R2)):
        p[2] -= i * lens.t
        # intersection with a sphere whose vertex is at the origin
        a, b = 1 / R, d[2] - np.dot(p, d) / R
        c = np.dot(p, p) / R - 2 * p[2]
        p = p + d * c / (b + np.sqrt(b * b - a * c))
        normal = np.array([0, 0, 1]) - p / R
        mu = n[i] / n[i + 1]
        cosine = np.dot(d, normal)
        d = mu * d + (np.sqrt(1 - mu**2 * (1 - cosine**2)) - mu * cosine) * normal

    p = p + d * (z_image - lens.t - p[2]) / d[2]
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


THICK = [(1.6, 40.0, -120.0, 12.0), (1.5, -90.0, -30.0, 8.0), (1.5, -60.0, 80.0, 6.0), (1.7, 50.0, np.inf, 15.0)]


def chief_ray_height(lens, z_object, H, z_stop):
    """Return the height at the front vertex of the paraxial ray through the center of the stop."""

    def height_in_stop(y):
        """Follow the ray from the object that has a height y at the front vertex."""
        if np.isinf(z_object):
            u = H / lens.EFL() / lens.n_before
        else:
            u = (H / lens.transverse_magnification(z_object) - y) / z_object
        if z_stop <= 0:
            return y + u * z_stop
        u = lens.front_surface().refract(y, u)
        if z_stop <= lens.t:
            return y + u * z_stop
        y, u = y + u * lens.t, lens.back_surface().refract(y + u * lens.t, u)
        return y + u * (z_stop - lens.t)

    start = height_in_stop(0)
    return -start / (height_in_stop(1) - start)


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -400.0, -250.0])
@pytest.mark.parametrize("n, R1, R2, t", THICK)
@pytest.mark.parametrize("z_stop", [-30.0, 0.0, 4.0, 30.0])
def test_thick_lens(n_before, n_after, z_object, n, R1, R2, t, z_stop):
    """The stop may be in front of, inside, or behind a thick lens."""
    h, H = 5.0, 6.0
    lens = thick.Lens(n, R1, R2, t, n_before=n_before, n_after=n_after)
    y_bar = chief_ray_height(lens, z_object, H, z_stop)
    expected = exact_aberrations(lens, z_object, h, H, y_bar)
    smith = lens.aberrations_with_stop(z_object, h, H, z_stop)
    assert np.allclose(smith, expected, rtol=0.01, atol=2e-4)
    if z_stop == 0:
        assert np.allclose(lens.aberrations(z_object, h, H), smith)

    # the slope of the axial ray is its height at the back divided by the distance to the image
    u_start = -h / z_object
    y_back = h + lens.t * lens.front_surface().refract(h, u_start)
    u_final = -y_back / (lens.image_distance(z_object) - lens.t)
    assert np.isclose(lens.u_k_prime(z_object, h), u_final)
    seidel = lens.aberrations_with_stop(z_object, h, H, z_stop, seidel=True)
    assert np.allclose(seidel, -2 * n_after * u_final * smith)


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -300.0])
@pytest.mark.parametrize("n, R1, R2, t", THICK)
@pytest.mark.parametrize("z_stop", [-30.0, 0.0, 4.0, 30.0])
def test_thick_lens_color(n_before, n_after, z_object, n, R1, R2, t, z_stop):
    """Trace rays with the indices of the F and C lines."""
    h, H, abbe = 5.0, 6.0, 40.0
    lens = thick.Lens(n, R1, R2, t, n_before=n_before, n_after=n_after, abbe=abbe)
    delta = (n - 1) / abbe / 100
    z_image = lens.image_distance(z_object)
    y_bar = chief_ray_height(lens, z_object, H, z_stop)
    if np.isinf(z_object):
        u_bar = H / lens.EFL() / n_before
    else:
        u_bar = (H / lens.transverse_magnification(z_object) - y_bar) / z_object

    def trace(index, y, u):
        """Return the height of a ray in the image plane."""
        color = thick.Lens(index, R1, R2, t, n_before=n_before, n_after=n_after)
        y, u = color.front_surface().refract_and_move(y, u, t)
        return color.back_surface().refract_and_move(y, u, z_image - t)[0]

    def difference(y, u):
        """Return the height for the F line minus the height for the C line."""
        return 100 * (trace(n + delta / 2, y, u) - trace(n - delta / 2, y, u))

    axial = difference(h, -h / z_object)
    assert np.isclose(lens.TAchC(z_object, h), axial, rtol=1e-4)
    assert np.isclose(lens.LchC(z_object, h), axial / -lens.u_k_prime(z_object, h), rtol=1e-4)
    assert np.isclose(lens.blurs(z_object, h, H)[1], abs(axial), rtol=1e-4)
    assert np.isclose(lens.TchC(z_object, h, H, z_stop), difference(y_bar, u_bar), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("z_object", [-np.inf, -300.0])
def test_thick_lens_blur_locations(z_object):
    """The spherical blur is smallest at 3/4 of the longitudinal aberration."""
    h, H = 5.0, 6.0
    lens = thick.Lens(1.5, 60.0, -300.0, 10.0)
    z_image = lens.image_distance(z_object)
    pupil = np.linspace(0, 1, 401)
    planes = z_image + np.linspace(-1.5, 0.5, 2001) * abs(lens.SC(z_object, h))
    heights = lens.TSC(z_object, h) * pupil**3 + np.outer(planes - z_image, pupil * lens.u_k_prime(z_object, h))
    radius = np.abs(heights).max(axis=1)
    best = planes[np.argmin(radius)]
    assert np.isclose(lens.spherical_blur_location(z_object, h), best, atol=0.002 * abs(lens.SC(z_object, h)))
    assert np.isclose(lens.blurs(z_object, h, H)[0], 2 * radius.min(), rtol=0.01)

    sagittal = lens.PC(z_object, h, H) + lens.AC(z_object, h, H)
    middle = (sagittal + lens.tangential_curvature(z_object, h, H)) / 2
    assert np.isclose(lens.astigmatic_blur_location(z_object, h, H), z_image + middle)


@pytest.mark.parametrize("f, z_object", [(100.0, -60.0), (-100.0, 60.0), (-100.0, -60.0)])
def test_thick_aplanatic_lens(f, z_object):
    """Aplanatic lenses have no spherical aberration or coma for any thickness."""
    lens = thick.Aplanatic(f, z_object, 5.0)
    assert np.allclose(lens.aberrations(z_object, 5.0, 6.0)[:2], 0, atol=1e-12)
    assert abs(thin.Simple(f).TSC(z_object, 5.0)) > 1e-3


@pytest.mark.parametrize("n_before", [AIR, WATER])
def test_thick_lens_without_thickness(n_before):
    """The thin lens equations by Conrady agree with the sum over both surfaces."""
    args = (1.6, 40.0, -120.0)
    a, b = thin.Lens(*args, n_before=n_before), thick.Lens(*args, 0, n_before=n_before)
    assert np.allclose(a.aberrations(-300.0, 5.0, 6.0), b.aberrations(-300.0, 5.0, 6.0))
    assert np.allclose(a.blurs(-300.0, 5.0, 6.0), b.blurs(-300.0, 5.0, 6.0))
    assert np.isclose(a.TchC(-300.0, 5.0, 6.0, 20.0), b.TchC(-300.0, 5.0, 6.0, 20.0))


@pytest.mark.parametrize("lens", [thin.Lens(1.6, 40.0, -120.0), thick.Lens(1.6, 40.0, -120.0, 5.0)])
def test_arrays(lens):
    """Many heights or object positions can be used at once."""
    h, z = np.array([0.0, 2.0, 5.0]), np.array([-np.inf, -300.0])
    each = np.transpose([lens.aberrations(-300.0, y, 6.0) for y in h])
    assert np.allclose(lens.aberrations(-300.0, h, 6.0), each)
    each = np.transpose([lens.aberrations(x, 5.0, 6.0) for x in z])
    assert np.allclose(lens.aberrations(z, 5.0, 6.0), each)


def test_thick_lens_without_an_image():
    """An object at the front focal point has its image at infinity."""
    lens = thick.Lens(1.5, 50.0, np.inf, 0.0)
    with pytest.raises(ValueError, match="infinity"):
        lens.aberrations(lens.FFL(), 5.0, 6.0)


@pytest.mark.parametrize("n_before, n_after", [(AIR, AIR), (WATER, AIR), (AIR, WATER)])
@pytest.mark.parametrize("z_object", [-np.inf, -300.0])
@pytest.mark.parametrize("shape, low, high", [(2.0, 12.0, np.inf), (1.0, 0.0, 12.0), (-1.0, -np.inf, 0.0)])
def test_thick_natural_stop(n_before, n_after, z_object, shape, low, high):
    """The natural stop may be behind, inside, or in front of the lens."""
    air = thin.Shaped(1.6, 60.0, shape)
    lens = thick.Lens(1.6, air.R1, air.R2, 12.0, n_before=n_before, n_after=n_after)
    z_stop = lens.natural_stop(z_object)
    assert abs(lens.aberrations_with_stop(z_object, 5.0, 6.0, z_stop)[1]) < 1e-12
    if n_before == n_after and np.isinf(z_object):
        assert low < z_stop < high


def test_thick_natural_stop_matches_oslo():
    """OSLO value for the lens in example 6D of O'Shea."""
    assert np.isclose(thick.Lens(1.5168, 40.0, -120.0, 4.0).natural_stop(-np.inf), -12.24, atol=0.01)


def test_no_natural_stop():
    """Some lenses have no position where a stop would eliminate coma."""
    with pytest.raises(ValueError, match="spherical aberration"):
        thick.Aplanatic(100.0, -60.0, 5.0).natural_stop(-60.0)
    # the chief ray would have to come from a virtual object and form a virtual image
    with pytest.raises(ValueError, match="does not cross the axis"):
        thin.Shaped(1.6, -60.0, 1.5).natural_stop(-70.0)
