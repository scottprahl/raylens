"""Compare the third-order aberrations of mirrors with exact rays and with Smith."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import mirror, surface

MIRRORS = [
    mirror.Spherical(-200.0),
    mirror.Spherical(150.0, vertex=7),
    mirror.Parabolic(100.0),
    mirror.Conic(-200.0, -3.0),
    mirror.Conic(180.0, 0.7, n_env=1.33),
]


def exact_error(m, z_object, h, H, z_stop, phi):
    """Return the distance in x and y of an exact ray from the paraxial image point."""
    z_image = m.image_distance(z_object)
    radius = h if np.isinf(z_object) else h * (1 - z_stop / z_object)
    start = np.array([radius * np.sin(phi), radius * np.cos(phi), z_stop + m.vertex])
    if np.isinf(z_object):
        direction = np.array([0, -H / z_image, 1])
    else:
        y_object = H / m.transverse_magnification(z_object)
        direction = (start - np.array([0, y_object, z_object + m.vertex])) * np.sign(z_stop - z_object)
    p, d = m.reflect_exact(start, direction)
    p = p + d * (z_image + m.vertex - p[2]) / d[2]
    return p[0], p[1] - H


@pytest.mark.parametrize("m", MIRRORS)
@pytest.mark.parametrize("z_object", [-np.inf, -500.0, -130.0])
@pytest.mark.parametrize("z_stop", [0.0, -60.0, -110.0])
def test_exact_rays(m, z_object, z_stop):
    """Rays close to the axis have only third-order aberrations."""
    scale = 3e-3
    h, H = 10 * scale, 6 * scale

    distortion = exact_error(m, z_object, 0, H, z_stop, 0)[1]
    spherical = exact_error(m, z_object, h, 0, z_stop, 0)[1]
    top = exact_error(m, z_object, h, H, z_stop, 0)[1]
    bottom = exact_error(m, z_object, h, H, z_stop, np.pi)[1]
    side = exact_error(m, z_object, h, H, z_stop, np.pi / 2)

    tangential = (top - bottom) / 2 - spherical
    sagittal = side[0] - spherical
    astigmatism = (tangential - sagittal) / 2
    exact = [spherical, side[1] - distortion, astigmatism, sagittal - astigmatism, distortion]
    third = m.aberrations_with_stop(z_object, h, H, z_stop)
    # the Petzval curvature is a small difference between larger terms
    atol = 1e-5 * np.max(np.abs(third)) + 2e-5 * scale**3
    assert np.allclose(exact, third, rtol=2e-3, atol=atol)
    assert np.isclose((top + bottom) / 2 - distortion, 3 * exact[1], rtol=2e-3, atol=1e-12)


@pytest.mark.parametrize("f_number", [2.0, 5.0])
def test_smith_blurs(f_number):
    """Equations 18.4, 18.8, and 18.9 for a distant object with the stop at the mirror."""
    f, field = 100.0, 0.02
    blurs = mirror.Spherical(-2 * f).blurs(-np.inf, f / f_number / 2, f * field) / f
    assert np.allclose(blurs, [1 / 128 / f_number**3, 0, field / 16 / f_number**2, field**2 / 2 / f_number])
    # the paraboloid only differs in spherical aberration
    parabolic = mirror.Parabolic(f).blurs(-np.inf, f / f_number / 2, f * field) / f
    assert np.allclose(parabolic, [0, *blurs[1:]])


def test_smith_finite_object():
    """Equation 18.1: the marginal rays cross the axis at (m-1)**2*y**2/(4*R) from the image."""
    m = mirror.Spherical(-200.0)
    assert np.isclose(m.SC(-np.inf, 10.0), 10**2 / (4 * 200))
    magnification = m.transverse_magnification(-500.0)
    # Smith's magnification has the opposite sign for a real image
    assert np.isclose(m.SC(-500.0, 10.0), (-magnification - 1) ** 2 * 10**2 / (4 * 200))


@pytest.mark.parametrize("R", [-200.0, 150.0])
@pytest.mark.parametrize("z_object", [-np.inf, -500.0, -130.0])
def test_stop_at_center_of_curvature(R, z_object):
    """A sphere has no coma or astigmatism if the stop is at its center."""
    m = mirror.Spherical(R)
    assert np.isclose(m.natural_stop(z_object), R)
    a = m.aberrations_with_stop(z_object, 10.0, 6.0, R)
    assert np.allclose(a[1:3], 0, atol=1e-15)


def test_stop_of_paraboloid():
    """The stop changes the astigmatism of a paraboloid and not its coma."""
    m = mirror.Parabolic(100.0)
    at_mirror = m.aberrations(-np.inf, 10.0, 6.0)
    at_focus = m.aberrations_with_stop(-np.inf, 10.0, 6.0, -100.0)
    assert np.isclose(at_mirror[1], at_focus[1])
    assert np.isclose(at_focus[2], 0)
    with pytest.raises(ValueError, match="without spherical aberration"):
        m.natural_stop(-np.inf)


@pytest.mark.parametrize("R", [-100.0, 100.0])
@pytest.mark.parametrize("z_object", [-np.inf, -200.0, -60.0, -30.0])
def test_conic_foci(R, z_object):
    """Exact rays from one focus meet at the other one."""
    m = mirror.Conic.for_object(R, z_object, vertex=3)
    assert np.isclose(m.TSC(z_object, 10.0), 0)
    y = np.array([1.0, 10.0, 20.0])
    start = np.stack([0 * y, y, 0 * y + 3], axis=-1)
    direction = [0, 0, 1] if np.isinf(z_object) else start - np.array([0, 0, 3 + z_object])
    p, d = m.reflect_exact(start, direction)
    assert np.allclose(p[:, 2] - p[:, 1] * d[:, 2] / d[:, 1] - 3, m.image_distance(z_object))
    assert all(m.on_surface(*point) for point in p)


def test_known_shapes():
    """The sphere and the paraboloid are special cases."""
    assert np.isclose(mirror.Conic.for_object(-100.0, -100.0).K, 0)
    assert np.isclose(mirror.Conic.for_object(-100.0, -np.inf).K, -1)
    assert np.isclose(mirror.Parabolic(100.0).image_distance(-np.inf), -100)
    assert np.isclose(mirror.Parabolic(100.0).sag(20.0), -(20**2) / 400)
    # a sphere that is made as a conic
    sphere, conic = mirror.Spherical(-100.0), mirror.Conic(-100.0, 0)
    y, z = 28.0, -4.0
    assert conic.on_surface(0, y, z)
    assert np.allclose(conic.normal(0, y, z), sphere.normal(0, y, z))
    with pytest.raises(ValueError, match="must be on the surface"):
        conic.normal(0, y, z + 1, draw=False)
    plt.close("all")


def test_normal_of_paraboloid():
    """The normal bisects the incoming and the reflected ray."""
    m = mirror.Parabolic(100.0)
    p, d = m.reflect_exact([5.0, 40.0, -90.0], [0, 0, 1])
    normal = np.array(m.normal(*p, draw=False))
    bisector = d - np.array([0, 0, 1])
    assert np.allclose(np.abs(normal @ bisector), np.linalg.norm(bisector))


def test_no_color():
    """Mirrors have no chromatic aberration."""
    m = mirror.Spherical(-200.0)
    assert m.LchC(-np.inf, 10.0) == 0
    assert m.TchC(-np.inf, 10.0, 6.0, -50.0) == 0


def test_many_objects():
    """Arrays give the same result as single objects."""
    m = mirror.Conic(-200.0, -0.5)
    z = np.array([-500.0, -130.0])
    assert np.allclose(m.aberrations(z, 10.0, 6.0).T, [m.aberrations(zz, 10.0, 6.0) for zz in z])


def test_two_mirrors():
    """Two confocal paraboloids have no spherical aberration, coma, or astigmatism: Mersenne's telescope."""
    primary, secondary = mirror.Parabolic(100.0), mirror.Parabolic(-25.0)
    y, u, y_chief, u_chief = 10.0, 0.0, 0.0, 0.01
    total = primary.surface_aberrations(y, u, y_chief, u_chief)
    # the secondary is 75 mm in front of the primary, and reflects light that travels towards -z
    y, u = primary.refract_and_move(y, u, -75.0)
    y_chief, u_chief = primary.refract_and_move(y_chief, u_chief, -75.0)
    # turn the system around, so that light travels towards +z again
    total = total + secondary.surface_aberrations(y, -u, y_chief, -u_chief)
    assert np.allclose(total[:3], 0, atol=1e-12)


def test_errors():
    """Impossible mirrors and objects raise an error."""
    m = mirror.Spherical(-200.0)
    with pytest.raises(ValueError, match="cannot be 0"):
        m.aberrations(0, 10.0, 6.0)
    with pytest.raises(ValueError, match="image at infinity"):
        m.aberrations(-100.0, 10.0, 6.0)
    with pytest.raises(ValueError, match="cannot touch"):
        mirror.Conic.for_object(-200.0, 0)
    with pytest.raises(ValueError, match="D must be smaller"):
        mirror.Conic(-200.0, 3.0, D=250.0)
    assert np.isnan(m.reflect_exact([0, 250.0, 0], [0, 0, 1])[0]).all()
    assert mirror.Conic(-200.0, -1, D=900.0).semi_diameter() == 450
    assert mirror.Conic(-200.0, 30.0).semi_diameter() < 200 / np.sqrt(31)


def test_surface_method_is_unchanged():
    """A sphere gives the same contribution as a surface with an index of -1 behind it."""
    rays = (10.0, 0.01, 2.0, 0.05)
    expected = surface.Spherical(1, -1, -200.0).aberrations(*rays)
    assert np.allclose(mirror.Spherical(-200.0).surface_aberrations(*rays), expected)
