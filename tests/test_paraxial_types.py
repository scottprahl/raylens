"""Tests for typed paraxial boundary APIs."""

import numpy as np

from raylens import paraxial


def test_trace_input_mm_vs_m_equivalence():
    """Tracing with meter inputs should match mm inputs after conversion."""
    n = np.array([1.0, 1.5, 1.0])
    r_mm = np.array([np.inf, 50.0, -50.0])
    d_mm = np.array([-250.0, 4.0, 60.0])

    spec_mm = paraxial.TraceInput(n=n, R=r_mm, d=d_mm, y_start=0.0, u_start=0.08, unit="mm")
    out_mm = paraxial.yu_raytrace(spec_mm, output_unit="mm")

    spec_m = paraxial.TraceInput(n=n, R=r_mm * 0.001, d=d_mm * 0.001, y_start=0.0, u_start=0.08, unit="m")
    out_m_to_mm = paraxial.yu_raytrace(spec_m, output_unit="mm")

    assert np.allclose(out_mm.y, out_m_to_mm.y)
    assert np.allclose(out_mm.u, out_m_to_mm.u)


def test_aberration_input_mm_vs_m_equivalence():
    """System aberration terms should be unit-consistent at boundaries."""
    n = np.array([1.0, 1.5, 1.0])
    r_mm = np.array([np.inf, 50.0, -50.0])
    d_mm = np.array([-250.0, 4.0, 60.0])

    axial = paraxial.yu_raytrace(paraxial.TraceInput(n=n, R=r_mm, d=d_mm, y_start=0.0, u_start=0.08, unit="mm"))
    chief = paraxial.yu_raytrace(paraxial.TraceInput(n=n, R=r_mm, d=d_mm, y_start=20.0, u_start=0.02, unit="mm"))

    inp_mm = paraxial.AberrationInput(
        n=n, R=r_mm, y_axial=axial.y, u_axial=axial.u, y_chief=chief.y, u_chief=chief.u, unit="mm"
    )
    out_mm = paraxial.aberrations(inp_mm, seidel=False, output_unit="mm")

    inp_m = paraxial.AberrationInput(
        n=n,
        R=r_mm * 0.001,
        y_axial=axial.y * 0.001,
        u_axial=axial.u,
        y_chief=chief.y * 0.001,
        u_chief=chief.u,
        unit="m",
    )
    out_m = paraxial.aberrations(inp_m, seidel=False, output_unit="m")

    assert np.allclose(out_mm * 0.001, out_m)


def test_make_surface_and_lenses_use_mm_internal_values():
    """Factory helpers should convert meter specs to mm constructors."""
    surf = paraxial.make_surface(paraxial.SphericalSurfaceSpec(n_before=1.0, n_after=1.5, R=0.1, vertex=0.01, unit="m"))
    assert np.isclose(surf.R, 100.0)
    assert np.isclose(surf.vertex, 10.0)

    tlens = paraxial.make_thin_lens(paraxial.ThinLensSpec(n_lens=1.5, R1=0.1, R2=-0.1, vertex=0.01, D=0.0254, unit="m"))
    assert np.isclose(tlens.R1, 100.0)
    assert np.isclose(tlens.R2, -100.0)
    assert np.isclose(tlens.vertex, 10.0)
    assert np.isclose(tlens.D, 25.4)

    klens = paraxial.make_thick_lens(
        paraxial.ThickLensSpec(n_lens=1.5, R1=0.1, R2=-0.1, t=0.005, vertex=0.01, D=0.025, unit="m")
    )
    assert np.isclose(klens.R1, 100.0)
    assert np.isclose(klens.R2, -100.0)
    assert np.isclose(klens.t, 5.0)
    assert np.isclose(klens.vertex, 10.0)
    assert np.isclose(klens.D, 25.0)

