"""Compare lenses and mirrors with paraxial matrices, and check their drawings."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import layout, mirror, surface, thick, thick_mirror, thin, two_lenses


def move(t):
    """Matrix for a distance t."""
    return np.array([[1, t], [0, 1]])


def bend(power, n_i, n_t):
    """Matrix for a surface."""
    return np.array([[1, 0], [-power / n_t, n_i / n_t]])


def image(matrix, z_object):
    """Image distance after the system, and magnification."""
    m = matrix @ move(-z_object)
    d = -m[0, 1] / m[1, 1]
    return d, m[0, 0] + d * m[1, 0]


@pytest.mark.parametrize("n_before, n_after", [(1, 1), (1.33, 1), (1, 1.33)])
@pytest.mark.parametrize("z_object", [-500.0, -200.0, -30.0])
def test_thick_lens(n_before, n_after, z_object):
    """Images agree with matrices when the lens is not in air or at the origin."""
    lens = thick.Lens(1.5, 50.0, -80.0, 10.0, n_before=n_before, n_after=n_after, vertex=7.0)
    m = bend((n_after - 1.5) / -80.0, 1.5, n_after) @ move(10.0) @ bend((1.5 - n_before) / 50.0, n_before, 1.5)
    d, mag = image(m, z_object)
    assert np.isclose(lens.image_distance(z_object), 10.0 + d)
    assert np.isclose(lens.object_distance(10.0 + d), z_object)
    assert np.isclose(lens.transverse_magnification(z_object), mag)
    slope = (lens.image_distance(z_object + 1e-3) - lens.image_distance(z_object - 1e-3)) / 2e-3
    assert np.isclose(lens.axial_magnification(z_object), slope, rtol=1e-5)
    pts = lens.cardinal_points() - 7.0
    assert np.isclose(pts[5], 10.0 + image(m, -1e12)[0])
    assert np.isclose(pts[0], lens.object_distance(1e12))
    assert np.isclose(lens.transverse_magnification(pts[2]), 1)
    assert np.isclose(lens.image_distance(pts[2]), pts[3])


@pytest.mark.parametrize("n_env", [1.0, 1.33])
@pytest.mark.parametrize("R1, R2, t", [(200.0, -300.0, 0.0), (200.0, -300.0, 10.0), (-300.0, -200.0, 20.0)])
def test_thick_mirror(R1, R2, t, n_env):
    """Light goes through the glass, reflects, and comes back."""
    n = 1.5
    front = bend((n - n_env) / R1, n_env, n)
    back = bend((n_env - n) / -R1, n, n_env)
    d, mag = image(back @ move(t) @ bend(-2 * n / R2, n, n) @ move(t) @ front, -500.0)
    assert np.isclose(thick_mirror.image_distance(n, R1, R2, -500.0, t, n_env), d)
    assert np.isclose(thick_mirror.object_distance(n, R1, R2, d, t, n_env), -500.0)
    assert np.isclose(thick_mirror.transverse_magnification(n, R1, R2, -500.0, t, n_env), mag)


def test_two_lenses():
    """The axial magnification is how far the image moves."""
    d, mag = image(bend(1 / 80, 1, 1) @ move(20.0) @ bend(1 / 50, 1, 1), -200.0)
    assert np.isclose(two_lenses.image_distance(50, 80, 20, -200.0), 20.0 + d)
    assert np.isclose(two_lenses.transverse_magnification(50, 80, 20, -200.0), mag)
    slope = np.subtract(*[two_lenses.image_distance(50, 80, 20, -200.0 + h) for h in (1e-3, -1e-3)]) / 2e-3
    assert np.isclose(two_lenses.axial_magnification(50, 80, 20, -200.0), slope)


def test_flat_faces():
    """A flat face is drawn as a line, and the edge has the requested thickness."""
    z, y = surface.arc_points(np.inf, 10.0, 5)
    np.testing.assert_allclose(z, 0)
    np.testing.assert_allclose(y, [-10, -5, 0, 5, 10])
    sag = 50 - np.sqrt(50**2 - 10**2)
    for R1, R2 in ((50.0, np.inf), (np.inf, -50.0)):
        lens = thin.Lens(1.5, R1, R2, D=20.0)
        assert np.isclose(lens.nominal_thickness(edge=2), sag + 2)
        pts = lens.polygon()
        assert np.isclose(pts[-1, 0] - pts[0, 0], 1)
        assert np.all(np.isfinite(pts))
    assert np.isclose(thin.Lens(1.5, -50.0, np.inf, D=20.0).nominal_thickness(), 2)
    xy = thick.Thorlabs("LA1509").polygon().get_xy()
    assert np.all(np.isfinite(xy))
    assert np.isclose(np.ptp(xy[:, 1]), 25.4)


def test_powers_are_in_diopters():
    """Lengths are in mm everywhere, so a focal length of 100 mm is 10 diopters."""
    n = 1.5
    assert np.isclose(surface.Spherical(1, n, 50.0).power(), 10)
    assert np.isclose(mirror.Spherical(-200.0).power(), 10)
    assert np.isclose(thin.Simple(100.0).power(), 10)
    assert np.isclose(thick.Lens(n, 50.0, np.inf, 5.0).power(), 10)
    assert np.isclose(two_lenses.power(100.0, 200.0, 0.0), 15)
    # without glass, only the reflection matters
    assert np.isclose(thick_mirror.power(1, -200.0, -200.0), 10)


def test_diameter_of_a_window():
    """A lens without curved faces gets a one-inch diameter."""
    assert np.isclose(thin.Lens(1.5, np.inf, np.inf).D, 25.4)
    with pytest.raises(ValueError, match="positive"):
        thin.Simple(f=100.0, D=-1.0)


def test_thorlabs(capsys):
    """Every lens in the catalog has about the focal length implied by its radii."""
    lens = thick.Thorlabs("LA1509")
    assert np.isclose(lens.EFL(), 51.5 / 0.5168)
    thick.Thorlabs.list()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(thick.thorlabs_singlet_dict)
    assert "LA1254 " in "".join(lines)
    assert next(line for line in lines if line.startswith("LBF254-050")).endswith("best form")
    with pytest.raises(ValueError, match="LA0000"):
        thick.Thorlabs("LA0000")


def test_longitudinal_aberrations():
    """Longitudinal aberrations are transverse ones divided by the slope of the ray."""
    lens = thin.Lens(1.5, 60.0, -300.0)
    z, h, H = -400.0, 8.0, 5.0
    slope = h / lens.image_distance(z)
    assert np.isclose(lens.SC(z, h), lens.TSC(z, h) / slope)
    assert np.isclose(lens.AC(z, h, H), lens.TAC(z, h, H) / slope)
    assert np.isclose(lens.PC(z, h, H), lens.TPC(z, h, H) / slope)
    assert np.isclose(lens.tangential_curvature(z, h, H), lens.PC(z, h, H) + 3 * lens.AC(z, h, H))
    assert np.isclose(lens.CC3(z, h, H), 3 * lens.CC(z, h, H))
    assert lens.TchC(z, h) == 0


def test_axial_color():
    """The focus moves by f/abbe between the F and C lines when the object is far away."""
    lens = thin.Lens(1.5, 60.0, -300.0, abbe=50)
    assert np.isclose(abs(lens.LchC(-1e9, 5.0)), lens.EFL() / 50)


def test_blur_locations():
    """The smallest spots are inside the paraxial focus of a positive lens."""
    lens = thin.Simple(100.0)
    z_image = lens.image_distance(-300.0)
    assert 0 < lens.spherical_blur_location(-300.0, 10.0) < z_image
    assert 0 < lens.astigmatic_blur_location(-300.0, 10.0, 5.0) < z_image


def test_thin_raytrace_of_several_rays():
    """Rays from one point meet at the image."""
    lens = thin.Simple(100.0)
    _, y = lens.raytrace(-300.0, 2.0, np.array([-0.02, 0.0, 0.02]), 150.0)
    np.testing.assert_allclose(np.array(y)[:, 2], -1.0)
    np.testing.assert_allclose(np.array(y)[:, 0], 2.0)


def test_surface_aberrations_agree_with_layout():
    """One surface gives the same aberrations as a system with one surface."""
    s = surface.Spherical(1.0, 1.5, 50.0)
    n, R, d = np.array([1.0, 1.5, 1.5]), np.array([np.inf, 50.0, np.inf]), np.array([-250.0, 100.0, 0.0])
    y_a, u_a = layout.yu_raytrace(n, R, d, 0.0, 0.03)
    y_c, u_c = layout.yu_raytrace(n, R, d, 20.0, 0.02)
    system = layout.aberrations(n, R, y_a, u_a, y_c, u_c)
    np.testing.assert_allclose(s.aberrations(y_a[1], u_a[1], y_c[1], u_c[1]) * y_c[-1], system)
    seidel = layout.aberrations(n, R, y_a, u_a, y_c, u_c, seidel=True)
    np.testing.assert_allclose(seidel, -2 * n[-1] * u_a[-1] * system)


def test_layout_arrays_must_match():
    """Arrays with different lengths, or that are not arrays, are refused."""
    a, b = np.ones(3), np.ones(2)
    assert not layout.arrays_of_same_length([1, 2], a)
    with pytest.raises(ValueError, match="same length"):
        layout.yu_raytrace(a, a, b, 0, 0)
    with pytest.raises(ValueError, match="same length"):
        layout.aberrations(a, a, a, a, a, b)


def test_optical_without_a_lens():
    """The base class draws straight rays, and the principal one goes through the origin."""
    layout.Optical().draw_system(-100.0, 10.0, 50.0)
    lines = {line.get_color(): line for line in plt.gca().lines}
    np.testing.assert_allclose(lines["blue"].get_ydata(), 10)
    np.testing.assert_allclose(lines["red"].get_ydata(), [10, -5])


def test_stop_behind_thick_lens():
    """The marginal ray touches the edge of the stop and the chief ray its center."""
    lens = thick.Thorlabs("LA1509")
    lay = layout.Thin(lens, stop=surface.Stop(30.0, 8.0))
    for y, angle, target in (
        (0.0, lay.starting_axial_angle(-300.0), 4.0),
        (10.0, lay.starting_chief_angle(-300.0, 10.0), 0.0),
    ):
        assert np.isclose(lay.trace(-300.0, y, angle, 30.0, draw=False).y, target)
    lay.draw_object_image(-300.0, 10.0)
    assert plt.gca().patches
    focus = [line.get_xdata()[0] for line in plt.gca().lines if line.get_marker() == "o"]
    np.testing.assert_allclose(focus, lens.t + lens.BFL())


def dotted():
    """Return the dotted lines of the current drawing by color."""
    return {line.get_color(): line.get_xydata() for line in plt.gca().lines if line.get_linestyle() == ":"}


@pytest.mark.parametrize("vertex", [0.0, 40.0])
@pytest.mark.parametrize("f, z_object", [(100.0, -50.0), (-100.0, -50.0)])
def test_virtual_image_of_lens(f, z_object, vertex):
    """Back-projected rays end at the virtual image when the lens is not at the origin."""
    lens = thin.Simple(f, vertex=vertex)
    layout.Thin(lens).draw_object_image(z_object, 5.0)
    tip = [vertex + lens.image_distance(z_object), 5.0 * lens.transverse_magnification(z_object)]
    lines = dotted()
    np.testing.assert_allclose(lines["green"][1], [tip[0], 0])
    if f > 0:
        np.testing.assert_allclose(lines["blue"][1], tip)
        np.testing.assert_allclose(lines["red"], [[vertex + z_object, 5.0], tip])
    else:
        assert "red" not in lines  # the image is between the object and the lens


@pytest.mark.parametrize("R, z_object", [(50.0, -40.0), (-50.0, -200.0)])
def test_virtual_image_of_surface(R, z_object):
    """Back-projected rays start at the surface."""
    s = surface.Spherical(1.0, 1.5, R)
    layout.Spherical(s).draw_object_image(z_object, 5.0)
    np.testing.assert_allclose(dotted()["green"][1], [s.image_distance(z_object), 0])
    assert ("red" in dotted()) == (R > 0)


def test_surface_without_rays_or_travel():
    """The final plane can be at the surface, and rays can be left out."""
    s = surface.Spherical(1.0, 1.5, 50.0)
    s.D = 10.0
    lay = layout.Spherical(s)
    assert np.isclose(lay.starting_axial_angle(-100.0), -0.05)
    lay.trace(-100.0, 1.0, 0.0, 0.0)
    assert len(plt.gca().lines) == 1
    lay.draw_object_image(-200.0, 5.0, rays=False)
    assert not dotted()


@pytest.mark.parametrize("z_object", [-300.0, 300.0])
def test_real_image_of_mirror(z_object):
    """Rays from a mirror stay on the side of the object."""
    m = mirror.Spherical(R=-100.0 * np.sign(-z_object), D=20.0)
    layout.Spherical(m).draw_object_image(z_object, 5.0)
    red = np.concatenate([line.get_xdata() for line in plt.gca().lines if line.get_color() == "red"])
    assert np.all(red * np.sign(z_object) >= 0)
    assert "center" in str(m)
    assert m.semi_diameter() == 10


@pytest.mark.parametrize("bad", [{"D": -1.0}, {"D": 300.0}, {"auto_half_angle_deg": 90}])
def test_mirror_limits(bad):
    """Impossible apertures are refused."""
    with pytest.raises(ValueError, match="must be"):
        mirror.Spherical(R=100.0, **bad)


def test_stops_and_objects():
    """A label is only written when there is one, and arrows can point down."""
    surface.Stop(5.0, 10.0).draw("stop")
    surface.Object(-20.0, 5.0).draw("object")
    surface.Object(20.0, -5.0).draw()
    surface.draw_arrow(0, 0, 1, 1)
    assert [t.get_text() for t in plt.gca().texts] == ["stop", "object", ""]
    np.testing.assert_allclose([c.get_offsets()[0] for c in plt.gca().collections], [[-20, 5], [20, -5]])
