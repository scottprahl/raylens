"""Tests of projectors."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import thin
from raylens.projector import Projector


def oshea(source=9.9, gap=5):
    """Return the slide projector of O'Shea, section 11.5."""
    return Projector.for_screen(2650, 7760, D=24.4, source=source, slide=(34, 22), gap=gap)


def test_oshea_projector():
    """The slide fills the screen, and the lens is about 100 mm f/4.1."""
    p = oshea()
    assert np.isclose(p.screen_size()[0], 2650)
    assert np.isclose(p.screen_size()[1], 2650 * 22 / 34)
    assert np.isclose(p.f_lens, 100, rtol=0.02)
    assert np.isclose(p.f_number(), 4.1, rtol=0.02)
    # the diagonal of the screen seen from the lens
    assert np.isclose(np.tan(p.field_of_view() / 2), np.hypot(*p.screen_size()) / 2 / 7760)
    assert np.isclose(p.condenser_magnification(), -2.44, rtol=0.02)
    assert np.isclose(p.condenser_focal_length(), 29, rtol=0.05)
    # the goal is 100 to 150 lux
    assert 100 < p.illuminance(30, 0.6) < 150


@pytest.mark.parametrize("side, degrees", [(4.4, 53.1), (5.4, 40.8), (7.0, 30.2), (10.0, 20.6)])
def test_oshea_lamps(side, degrees):
    """Table 11.1 has the collection angle for several lamps."""
    assert np.isclose(np.degrees(oshea(side * np.sqrt(2)).collection_angle()), degrees, atol=0.4)


def test_smith_movie_projector():
    """Smith finds 47.9 footcandles in chapter 12, exercise 4."""
    inch = 25.4
    p = Projector(2 * inch, 240 * inch, D=2 * inch / 1.6, source=8, slide=(10, 7.5))
    assert np.isclose(p.illuminance(30, 0.95 * 0.85) / 10.764, 47.9, rtol=2e-3)


def test_smith_maximum_flux():
    """For a distant screen, the flux is pi*A*B*T/(4*F**2): chapter 12, exercise 6."""
    p = Projector(100, 1e6, D=25, source=10)
    assert np.isclose(p.luminous_flux(30, 0.8), np.pi * 36 * 24 * 30 * 0.8 / 4 / 4**2, rtol=1e-3)


def test_corners_are_darker():
    """The illuminance decreases with the fourth power of the cosine."""
    p = oshea()
    assert np.isclose(p.illuminance(30, angle=np.pi / 4), p.illuminance(30) / 4)


@pytest.mark.parametrize("gap", [0, 5, 20])
def test_condenser_images_lamp_into_lens(gap):
    """The condenser forms an image of the lamp that has the size of the projection lens."""
    p = oshea(gap=gap)
    condenser = thin.Simple(p.condenser_focal_length())
    z_source = p.source_position() + gap
    assert np.isclose(condenser.image_distance(z_source), gap + p.lens_position())
    assert np.isclose(condenser.transverse_magnification(z_source) * p.source, -p.D)


@pytest.mark.parametrize("gap", [0, 5, 20])
def test_drawing(gap):
    """The rays obey the lens equation, and fit through the condenser."""
    plt.figure()
    p = oshea(gap=gap)
    p.draw()
    rays = [line.get_xydata() for line in plt.gca().lines if len(line.get_xdata()) == 5]
    assert len(rays) == 9
    largest = 0
    for (z0, y0), (z1, y1), (_, y2), (z3, y3), (z4, y4) in rays:
        largest = max(largest, abs(y1))
        before, after = (y1 - y0) / (z1 - z0), (y3 - y1) / (z3 - z1)
        assert np.isclose(after - before, -y1 / p.condenser_focal_length())
        # the slide does not bend the ray
        assert np.isclose(y2, y3 - after * p.lens_position())
        assert np.isclose((y4 - y3) / (z4 - z3) - after, -y3 / p.f_lens)
    assert np.isclose(2 * largest, p.condenser_diameter())
    plt.close("all")


@pytest.mark.parametrize(
    "create, message",
    [
        (lambda: Projector(-100, 5000, 25, 10), "must be positive"),
        (lambda: Projector(100, 90, 25, 10), "farther from the lens"),
        (lambda: Projector(100, 5000, 25, 10, gap=-1), "in front of the slide"),
        (lambda: oshea(source=4), "too small"),
        (lambda: Projector.for_screen(0, 5000, 25, 10), "width of the screen"),
    ],
)
def test_impossible_projectors(create, message):
    """Mistakes in the arguments raise an error."""
    with pytest.raises(ValueError, match=message):
        create()
