"""Regression checks extracted from docs/03b-thin-lens-aberrations.ipynb."""

import numpy as np
import pytest

from raylens.paraxial import thin


@pytest.mark.parametrize(
    ("n_lens", "r1", "r2", "z_object", "h", "semifield_deg", "reference"),
    [
        (1.5168, 51.68, np.inf, -np.inf, 5.0, 20.0, (-0.013705, -0.012545, -0.331186, -0.218345, 0.0)),
        (1.7, 70.0, np.inf, -np.inf, 5.0, 20.0, (-0.008501, 0.007264, -0.331186, -0.194815, 0.0)),
        (1.5168, 51.68, np.inf, -np.inf, 2.0, 20.0, (-0.000877, -0.002007, -0.132474, -0.087338, 0.0)),
        (1.5168, -12.4, -10.0, -np.inf, 5.0, 20.0, (-1.389819, 0.742368, -0.331186, -0.218345, 0.0)),
        (1.7, np.inf, -35.0, -np.inf, 5.0, 20.0, (-0.147449, 0.220982, -0.331186, -0.194815, 0.0)),
        (1.7, -11.667, -10.0, -np.inf, 5.0, 20.0, (-1.372997, 0.72985, -0.331186, -0.194815, 0.0)),
        (1.5168, -12.4, -10.0, -200.0, 5.0, 20.0, (-2.391456, 1.363749, -0.662201, -0.436577, 0.0)),
        (1.5168, -12.4, -10.0, -300.0, 5.0, 20.0, (-1.888388, 1.053059, -0.496715, -0.327475, 0.0)),
    ],
)
def test_oslo_reference_table_cases(n_lens, r1, r2, z_object, h, semifield_deg, reference):
    """OSLO values from the notebook should match thin-lens outputs."""
    lens = thin.Lens(n_lens, r1, r2)
    z_image = lens.image_distance(z_object)
    H = z_image * np.tan(np.radians(semifield_deg))
    got = lens.aberrations(z_object, h, H)

    assert np.allclose(got, np.asarray(reference), atol=1e-3)


@pytest.mark.parametrize(
    ("z_object", "ast_ref", "ptz_ref"),
    [
        (-55.0, 0.404845, 0.18218),
        (33.0, -0.082199, -0.0621803),
    ],
)
def test_aplanatic_examples_match_oslo_aberrations(z_object, ast_ref, ptz_ref):
    """Aplanatic examples from the notebook should preserve OSLO agreement."""
    lens = thin.Aplanatic(f=100.0, z_object=z_object)
    z_image = lens.image_distance(z_object)
    H = z_image * np.tan(np.radians(20.0))
    sa3, cma3, ast3, ptz3, dis3 = lens.aberrations(z_object, 5.0, H)

    assert sa3 == pytest.approx(0.0, abs=1e-6)
    assert cma3 == pytest.approx(0.0, abs=1e-6)
    assert ast3 == pytest.approx(ast_ref, abs=1e-3)
    assert ptz3 == pytest.approx(ptz_ref, abs=1e-3)
    assert dis3 == pytest.approx(0.0, abs=1e-6)


def test_oshea_example_6b_thin_lens_close_to_4mm_reference():
    """O'Shea Example 6B uses a 4mm lens; thin-lens values should remain close."""
    lens = thin.Lens(1.517, 40.0, -120.0)
    h = 10.0
    f = lens.EFL()
    u2 = -h / f

    tsa = lens.TSC(-np.inf, h)
    lsa = lens.SC(-np.inf, h)
    b_coef = tsa * (-2 * u2)

    assert tsa == pytest.approx(-0.3075, abs=0.02)
    assert lsa == pytest.approx(-1.80, abs=0.08)
    assert b_coef == pytest.approx(-0.1051, abs=0.01)


def test_oshea_example_6c_thin_lens_close_to_4mm_reference():
    """O'Shea Example 6C uses a 4mm lens; thin-lens values should remain close."""
    lens = thin.Lens(1.517, 40.0, -120.0)
    h = 10.0
    f = lens.EFL()
    u2 = -h / f
    H = f * np.tan(np.radians(10.0))

    tcoma = lens.CC3(-np.inf, h, H)
    f_coef = tcoma * (-2 * u2) / 3

    assert tcoma == pytest.approx(0.2028, abs=0.05)
    assert f_coef == pytest.approx(0.0231, abs=0.006)
