"""Tests for package namespaces, exports, and legacy compatibility shims."""

from __future__ import annotations

import importlib
import warnings

import raylens
from raylens import exact, legacy, paraxial, plotting
from raylens.legacy import raytrace1 as legacy_rt1


def test_root_namespace_exports():
    """Root package should expose primary namespaces and shared trace API."""
    required = {
        "paraxial",
        "exact",
        "plotting",
        "legacy",
        "plane",
        "prism",
        "surface",
        "thin",
        "thick",
        "mirror",
        "two_lenses",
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
    assert {"raytrace1"} == set(legacy.__all__)


def test_raytrace1_shim_warns_and_exports_symbols():
    """Top-level deprecated raytrace1 shim should emit a deprecation warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shim = importlib.import_module("raylens.raytrace1")
        importlib.reload(shim)
    assert any("deprecated" in str(w.message).lower() for w in caught)
    assert hasattr(shim, "Ray")
    assert hasattr(shim, "SphericalSurface")
    assert hasattr(shim, "trace_ray")


def test_legacy_raytrace1_public_api_exists():
    """Legacy raytrace1 module should expose historical class/function names."""
    assert hasattr(legacy_rt1, "Ray")
    assert hasattr(legacy_rt1, "SphericalSurface")
    assert hasattr(legacy_rt1, "trace_ray")
