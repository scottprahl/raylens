"""Coma of the thick lens in O'Shea, Elements of Modern Optical Design, examples 6.B to 6.D."""

import numpy as np

from raylens import thick
from raylens.sequential import trace_exact

LENS = thick.Lens(1.517, 40.0, -120.0, 4.0)
FIELD = np.radians(10)


def test_corrected_table():
    """O'Shea's table gives our coma when the angle of incidence 0.1127 is corrected."""
    i_chief = -0.4602 / 120 + 0.1151
    F = -0.5616 * 0.25 * 0.1745 + -2.5496 * -0.1657 * i_chief
    coma = 3 * F / (2 * 0.1709)
    assert np.isclose(3 * LENS.CC(-np.inf, 10, LENS.EFL() * FIELD), coma, rtol=2e-3)


def test_exact_rays():
    """Exact rays have the same coma when the aperture and the field are small."""
    scale = 0.02
    angle = np.arctan(scale * np.tan(FIELD))
    surfaces = [LENS.front_surface(), LENS.back_surface()]

    def height(y):
        start = y - 10 * np.tan(angle)
        uvw = (0, np.sin(angle), np.cos(angle))
        return trace_exact(-10.0, start, surfaces, z_plane=LENS.image_distance(-np.inf), uvw_start=uvw).y

    coma = (height(10 * scale) + height(-10 * scale)) / 2 - height(0)
    expected = 3 * LENS.CC(-np.inf, 10 * scale, LENS.EFL() * np.tan(angle))
    assert np.isclose(coma, expected, rtol=1e-3)
