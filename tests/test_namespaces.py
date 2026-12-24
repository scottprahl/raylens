"""Tests for package namespaces and exports."""

from __future__ import annotations

import raylens
from raylens import exact, paraxial, plotting


def test_root_namespace_exports():
    """Root package should expose primary namespaces and shared trace API."""
    required = {
        "paraxial",
        "exact",
        "plotting",
        "plane",
        "prism",
        "surface",
        "thin",
        "thick",
        "mirror",
        "two_lenses",
        "telescope",
        "eyepiece",
        "microscope",
        "projector",
        "SequentialSystem",
        "trace_paraxial",
        "trace_exact",
    }
    assert required.issubset(set(raylens.__all__))


def test_subnamespace_exports():
    """Subnamespaces should expose the documented symbols."""
    assert {"Exact", "Plane", "Prism", "SequentialSystem", "trace_exact"} == set(exact.__all__)
    assert "trace_paraxial" in paraxial.__all__
    assert "SequentialSystem" in paraxial.__all__
    assert {"Optical", "Spherical", "Thin", "Object", "Stop", "draw_arrow"} == set(plotting.__all__)
