"""Tests of Huygens and Ramsden eyepieces."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import eyepiece

BOTH = [eyepiece.Huygens(25.0), eyepiece.Ramsden(25.0), eyepiece.Eyepiece(40.0, 25.0, 20.0)]


def test_huygens_matches_mahajan():
    """Figure 5-35 has an eyepiece with a focal length of 100 mm."""
    eye = eyepiece.Huygens(100.0)
    assert np.isclose(eye.f_field, 150.0)
    assert np.isclose(eye.f_eye, 75.0)
    assert np.isclose(eye.d, 112.5)
    assert np.isclose(eye.EFL(), 100.0)
    assert np.isclose(eye.BFL(), 25.0)
    assert np.isclose(eye.lateral_color(), 0, atol=1e-15)
    # the image is between the lenses, one focal length in front of the eye lens
    assert np.isclose(eye.field_stop(), 37.5)


def test_ramsden():
    """The image is in front of the field lens."""
    eye = eyepiece.Ramsden(100.0)
    assert np.isclose(eye.EFL(), 100.0)
    assert np.isclose(eye.f_field, eye.f_eye)
    # 30% shorter than for a Huygens eyepiece
    assert np.isclose(eye.d, 0.7 * eye.f_eye)
    assert np.isclose(eye.field_stop(), -30.0)
    assert eye.field_stop() == eye.FFL()
    assert eye.lateral_color() > 0
    assert np.isclose(eye.magnifying_power(), 2.5)
    # lateral color is smaller for a larger spacing
    assert 0 < eyepiece.Ramsden(100.0, spacing=0.9).lateral_color() < eye.lateral_color()


@pytest.mark.parametrize("ratio", [1.2, 2.0, 3.0])
def test_other_ratios(ratio):
    """The focal length does not depend on the ratio."""
    assert np.isclose(eyepiece.Huygens(25.0, ratio=ratio).EFL(), 25.0)
    eye = eyepiece.Ramsden(25.0, ratio=ratio, spacing=0.4)
    assert np.isclose(eye.EFL(), 25.0)
    assert np.isclose(eye.f_field / eye.f_eye, ratio)


@pytest.mark.parametrize("eye", BOTH)
def test_image_is_seen_at_infinity(eye):
    """Rays from a point in the image leave parallel to each other."""
    field, front = 0.5, eye.FFL()
    y_image = eye.EFL() * np.tan(field / 2)
    slopes = np.array([-0.1, 0.0, 0.1])
    _, u = eye.trace(y_image - slopes * front, slopes)
    assert np.allclose(u, -np.tan(field / 2))

    # all of them cross the field stop at its edge
    z = eye.field_stop()
    start = y_image - slopes * front
    inside = slopes if z < 0 else slopes - start / eye.f_field
    assert np.allclose(np.abs(start + inside * z), eye.field_stop_diameter(field) / 2)


@pytest.mark.parametrize("eye", BOTH)
@pytest.mark.parametrize("z_pupil", [-np.inf, -400.0])
def test_exit_pupil_and_color(eye, z_pupil):
    """Trace a chief ray with the focal lengths for blue and red light."""
    u = -1 / z_pupil
    y, u_final = eye.trace(1, u)
    assert np.isclose(y + u_final * eye.eye_relief(z_pupil), 0)

    def slope(change):
        """Return the final slope when the powers change by this fraction."""
        scale = 1 + change
        return eyepiece.Eyepiece(eye.f_field / scale, eye.f_eye / scale, eye.d).trace(1, u)[1]

    tiny = 1e-4 / eye.abbe
    expected = 1e4 * (slope(tiny / 2) - slope(-tiny / 2)) / u_final
    assert np.isclose(eye.lateral_color(z_pupil), expected, atol=1e-9)


@pytest.mark.parametrize("eye", BOTH)
def test_plano_convex_lenses(eye):
    """The lenses have the right focal lengths, and the flat side of the eye lens faces the eye."""
    field_lens, eye_lens = eye.field_lens(), eye.eye_lens(D=5.0)
    assert np.isclose(field_lens.EFL(), eye.f_field)
    assert np.isclose(eye_lens.EFL(), eye.f_eye)
    assert eye_lens.vertex == eye.d
    assert np.isinf(eye_lens.R2)
    assert np.isinf(field_lens.R1 if isinstance(eye, eyepiece.Ramsden) else field_lens.R2)


@pytest.mark.parametrize("eye", BOTH)
def test_drawing(eye):
    """There are nine rays and two lenses."""
    plt.figure()
    eye.draw()
    ax = plt.gca()
    assert len([line for line in ax.lines if len(line.get_xdata()) == 4]) == 9
    assert len(ax.patches) == 2
    eye.draw(z_pupil=-750.0, f_number=5.0)
    plt.close("all")


@pytest.mark.parametrize(
    "create, message",
    [
        (lambda: eyepiece.Eyepiece(-40.0, 25.0, 20.0), "Both lenses"),
        (lambda: eyepiece.Eyepiece(40.0, 25.0, 50.0), "distance between"),
        (lambda: eyepiece.Huygens(-25.0), "must be positive"),
        (lambda: eyepiece.Huygens(25.0, ratio=1), "longer focal length"),
        (lambda: eyepiece.Ramsden(25.0, spacing=1.0), "in front of the field lens"),
    ],
)
def test_impossible_eyepieces(create, message):
    """Mistakes in the arguments raise an error."""
    with pytest.raises(ValueError, match=message):
        create()
