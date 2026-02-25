"""Regression checks extracted from docs/03a-thin-lens-aberrations.ipynb."""

import numpy as np
import pytest

from raylens.paraxial import thin


@pytest.mark.parametrize(
    ("n_lens", "r1", "r2", "z_object", "h", "sc_ref_abs", "tsc_ref_abs"),
    [
        (1.5, 100.0, -100.0, -200.0, 10.0, 4.400, 0.2250),
        (1.6, 360.0, -180.0, -np.inf, 10.0, 0.974, 0.0490),
        (1.6, -360.0, 180.0, -np.inf, 10.0, 0.974, 0.0490),
    ],
)
def test_jenkins_examples_match_magnitude(n_lens, r1, r2, z_object, h, sc_ref_abs, tsc_ref_abs):
    """Jenkins values in the notebook match magnitudes (signs use different conventions)."""
    lens = thin.Lens(n_lens, r1, r2)

    assert abs(lens.SC(z_object, h)) == pytest.approx(sc_ref_abs, abs=0.11)
    assert abs(lens.TSC(z_object, h)) == pytest.approx(tsc_ref_abs, abs=0.002)


def test_oslo_aberration_vector_matches_doc_case():
    """OSLO comparison case in the notebook should remain numerically stable."""
    lens = thin.Lens(1.6520, 150.0, -300.0)
    z_object = np.inf
    h = 25.0
    H = 50.0

    # SA3, CMA3, AST3, PTZ3, DIS3 from the notebook.
    expected = np.array([-0.6580, 0.592695, -1.3285, -0.80414, 0.0])
    got = lens.aberrations(z_object, h, H)
    assert np.allclose(got, expected, atol=1e-4)

    assert lens.CC3(z_object, h, H) == pytest.approx(3 * 0.592695, abs=2e-5)

    s1, s2, s3, s4, _ = lens.aberrations(z_object, h, H, seidel=True)
    seidel_factor = -2 * lens.u_k_prime(z_object, h)
    assert s2 / seidel_factor == pytest.approx(0.592695, abs=1e-5)
    assert s3 / seidel_factor == pytest.approx(-1.3285, abs=1e-4)
    assert s4 / seidel_factor == pytest.approx(-0.80414, abs=1e-5)


@pytest.mark.parametrize(
    ("shape", "lsa_ref_abs"),
    [
        (-2.0, 8.8),
        (-1.0, 4.3),
        (-0.5, 2.6),
        (0.0, 1.5),
        (0.5, 1.0),
        (1.0, 1.1),
        (2.0, 2.9),
    ],
)
def test_table_9_ii_lsa_matches_jenkins_magnitude(shape, lsa_ref_abs):
    """Table 9-II values (Jenkins & White) should match LSA magnitude."""
    lens = thin.Shaped(n_lens=1.5, f=100.0, shape=shape)
    lsa = lens.SC(-np.inf, 10.0)
    assert abs(lsa) == pytest.approx(lsa_ref_abs, rel=0.10, abs=0.2)


def test_mahajan_1991_section_2_5_reference_values():
    """Section 2.5 comparisons from the notebook should stay near cited values."""
    n_lens = 1.5
    lens = thin.MinSpherical(n_lens=n_lens, f=150.0, z_object=-np.inf)
    s1, s2, s3, _, _ = lens.aberrations(-np.inf, 10.0, 13.1, seidel=True)

    as_term = s1 * 1000 / 8
    ac_term = s2 * 1000 / 2
    aa_term = s3 * 1000 / 2
    ad_term = aa_term * (n_lens + 1) / (2 * n_lens)

    assert lens.R1 == pytest.approx(87.5, abs=1e-8)
    assert lens.R2 == pytest.approx(-525.0, abs=1e-8)
    assert as_term == pytest.approx(-0.79, abs=0.01)
    assert ac_term == pytest.approx(0.28, abs=0.01)
    assert aa_term == pytest.approx(-2.5, abs=0.05)
    assert ad_term == pytest.approx(-2.1, abs=0.03)
