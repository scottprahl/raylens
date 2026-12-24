"""Afocal systems, objects at a focal point, and lenses that cannot be made."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import layout, mirror, surface, thick, thick_mirror, thin, two_lenses

FAR = 1e9


@pytest.mark.parametrize("lens", [thin.Lens(1.5, 50.0, 50.0), thin.Lens(1.5, np.inf, np.inf)])
def test_thin_lens_without_power(lens):
    """The image is at the object, and has the same size."""
    assert lens.power() == 0
    assert np.isinf([lens.EFL(), lens.BFL(), lens.FFL(), lens.position(-100.0), lens.shape()]).all()
    assert lens.image_distance(-100.0) == lens.object_distance(-100.0) == -100.0
    assert lens.image_distance(-np.inf) == np.inf
    assert lens.transverse_magnification(-100.0) == lens.transverse_magnification(-np.inf) == 1
    assert np.allclose(lens.aberrations(-100.0, 5.0, 5.0), 0)
    with pytest.raises(ValueError, match="spherical aberration"):
        lens.natural_stop(-100.0)


@pytest.mark.parametrize("n_before, n_after", [(1.0, 1.0), (1.33, 1.0), (1.0, 1.33)])
def test_object_at_focus(n_before, n_after):
    """The image is at infinity, and an image at the back focus belongs to an object at infinity."""
    for lens in (
        thin.Lens(1.5, 50.0, -80.0, n_before=n_before, n_after=n_after),
        thick.Lens(1.5, 50.0, -80.0, 10.0, n_before=n_before, n_after=n_after),
    ):
        assert abs(lens.image_distance(lens.FFL())) > FAR
        assert abs(lens.object_distance(lens.t + lens.BFL())) > FAR
        assert abs(lens.transverse_magnification(lens.FFL())) > FAR
        assert np.isclose(lens.image_distance(-np.inf), lens.t + lens.BFL())


def test_object_at_lens():
    """An object at the front vertex is imaged by the back surface only."""
    assert thin.Lens(1.5, 50.0, -50.0).image_distance(0.0) == 0
    assert surface.Spherical(1.0, 1.5, 50.0).image_distance(0.0) == 0
    lens = thick.Lens(1.5, 50.0, -50.0, 6.0)
    assert np.isclose(lens.image_distance(0.0), 6.0 + lens.back_surface().image_distance(-6.0))


def test_aberrations_need_an_image():
    """There is no image plane for transverse aberrations."""
    lens = thin.Lens(1.5, 50.0, -50.0)
    assert lens.image_distance(-50.0) == np.inf
    for f in (lens.TSC, lens.TAchC, lens.LchC, lens.SC, lens.spherical_blur_location):
        with pytest.raises(ValueError, match="infinity"):
            f(-50.0, 5.0)
    for f in (lens.CC, lens.TAC, lens.TPC, lens.DC, lens.aberrations, lens.blurs):
        with pytest.raises(ValueError, match="infinity"):
            f(-50.0, 5.0, 5.0)


def test_afocal_thick_lens():
    """A thick lens can be a telescope."""
    n, t = 1.5, 45.0
    # the first surface focuses 30 mm inside the lens, and the second one 15 mm from its back
    lens = thick.Lens(n, 10.0, -5.0, t)
    assert lens.power() == 0
    assert np.isinf(lens.cardinal_points()[[0, 2, 3, 5]]).all()
    assert np.isinf(lens.hiatus())
    assert np.isclose(lens.transverse_magnification(-200.0), -0.5)
    first = lens.front_surface().image_distance(-200.0)
    assert np.isclose(lens.image_distance(-200.0), t + lens.back_surface().image_distance(first - t))
    assert np.isclose(lens.object_distance(lens.image_distance(-200.0)), -200.0)


def test_telescope():
    """Two thin lenses separated by the sum of their focal lengths."""
    f1, f2 = 300.0, 70.0
    d = f1 + f2
    assert two_lenses.power(f1, f2, d) == 0
    assert np.isinf(two_lenses.EFL(f1, f2, d))
    assert np.isinf(np.array(two_lenses.cardinal_points(f1, f2, d))[[0, 2, 3, 5]]).all()
    assert np.isclose(two_lenses.transverse_magnification(f1, f2, d, -1000.0), -f2 / f1)
    assert np.isinf(two_lenses.image_distance(f1, f2, d, -np.inf))
    first = thin.Simple(f1).image_distance(-1000.0)
    expected = d + thin.Simple(f2).image_distance(first - d)
    assert np.isclose(two_lenses.image_distance(f1, f2, d, -1000.0), expected)
    assert np.isclose(two_lenses.object_distance(f1, f2, d, expected), -1000.0)
    # an object at the focus of the first lens
    assert np.isclose(two_lenses.image_distance(f1, f2, 50.0, -f1), 50.0 + f2)


def test_mirrors_with_object_at_focus():
    """The reflected light is parallel."""
    assert np.isinf(mirror.Spherical(-100.0).image_distance(-50.0))
    assert np.isinf(thick_mirror.image_distance(1.5, -100.0, -100.0, -50.0))


@pytest.mark.parametrize("cls, args", [(thin.Aplanatic, ()), (thick.Aplanatic, (5.0,))])
def test_impossible_aplanatic_lenses(cls, args):
    """The index must be greater than one."""
    for z_object in (-300.0, -200.0, -100.0, 0.0):
        with pytest.raises(ValueError, match="index would be"):
            cls(100.0, z_object, *args)
    assert np.isclose(cls(100.0, -50.0, *args).n_lens, 2.0)
    assert np.isclose(cls(100.0, 50.0, *args).n_lens, 1.5)


@pytest.mark.parametrize(
    "lay, z_object",
    [
        (layout.Thin(thin.Lens(1.5, 50.0, -50.0)), -50.0),
        (layout.Thin(thin.Lens(1.5, 50.0, 50.0)), -80.0),
        (layout.Spherical(mirror.Spherical(-100.0)), -50.0),
        (layout.Spherical(surface.Spherical(1.0, 1.5, 50.0)), -100.0),
    ],
)
def test_drawings(lay, z_object):
    """Rays go through the lens and have finite coordinates."""
    lay.draw_object_image(z_object, 5.0)
    plt.gcf().canvas.draw()
    points = [line.get_xydata() for line in plt.gca().lines if line.get_marker() == "None"]
    assert all(np.isfinite(xy).all() for xy in points)
    assert np.isfinite(plt.gca().get_xlim()).all()
    plt.close("all")
