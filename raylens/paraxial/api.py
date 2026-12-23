"""Typed boundary API for paraxial calculations.

This module provides high-level paraxial functions that accept dataclass
inputs, validate shape/type expectations, convert all lengths to mm
internally, and convert results at the boundary when requested.

Prefer these helpers over calling low-level `raylens.layout` functions
directly when building external APIs or notebooks.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .. import layout, surface, thick, thin
from .types import (
    AberrationInput,
    LengthUnit,
    SphericalSurfaceSpec,
    ThickLensSpec,
    ThinLensSpec,
    TraceInput,
    TraceResult,
)


def yu_raytrace(spec: TraceInput, *, output_unit: LengthUnit = "mm") -> TraceResult:
    """Trace a paraxial ray through a sequence of spherical surfaces.

    Args:
        spec: Dataclass boundary input. Length values may be in mm or m.
        output_unit: Unit for returned heights.

    Returns:
        `TraceResult` with arrays in the requested output unit.
    """
    if not isinstance(spec, TraceInput):
        raise TypeError("yu_raytrace requires a TraceInput dataclass argument")

    mm = spec.to_mm()
    y_mm, u = layout.yu_raytrace(mm.n, mm.R, mm.d, mm.y_start, mm.u_start)
    result = TraceResult(y=np.asarray(y_mm, dtype=float), u=np.asarray(u, dtype=float), unit="mm")
    return result if output_unit == "mm" else result.to_unit(output_unit)


def aberrations(
    spec: AberrationInput, *, seidel: bool = False, output_unit: LengthUnit = "mm"
) -> npt.NDArray[np.float64]:
    """Compute system aberration terms from paraxial axial/chief rays.

    Args:
        spec: Dataclass boundary input. Length values may be in mm or m.
        seidel: If True, return Seidel form; otherwise return Smith form.
        output_unit: Unit for returned aberration lengths.

    Returns:
        Numpy array `[tsc, cc, tac, tpc, dc]` in requested output unit.
    """
    if not isinstance(spec, AberrationInput):
        raise TypeError("aberrations requires an AberrationInput dataclass argument")

    mm = spec.to_mm()
    out = layout.aberrations(mm.n, mm.R, mm.y_axial, mm.u_axial, mm.y_chief, mm.u_chief, seidel=seidel)
    out = np.asarray(out, dtype=float)
    if output_unit == "mm":
        return out
    if output_unit == "m":
        return out * 0.001
    raise ValueError("output_unit must be 'mm' or 'm'")


def make_surface(spec: SphericalSurfaceSpec) -> surface.Spherical:
    """Create a spherical surface from a typed boundary spec."""
    if not isinstance(spec, SphericalSurfaceSpec):
        raise TypeError("make_surface requires a SphericalSurfaceSpec dataclass argument")
    mm = spec.to_mm()
    return surface.Spherical(mm.n_before, mm.n_after, mm.R, vertex=mm.vertex)


def make_thin_lens(spec: ThinLensSpec) -> thin.Lens:
    """Create a thin lens from a typed boundary spec."""
    if not isinstance(spec, ThinLensSpec):
        raise TypeError("make_thin_lens requires a ThinLensSpec dataclass argument")
    mm = spec.to_mm()
    return thin.Lens(
        n_lens=mm.n_lens,
        R1=mm.R1,
        R2=mm.R2,
        n_before=mm.n_before,
        n_after=mm.n_after,
        vertex=mm.vertex,
        D=mm.D,
        abbe=mm.abbe,
    )


def make_thick_lens(spec: ThickLensSpec) -> thick.Lens:
    """Create a thick lens from a typed boundary spec."""
    if not isinstance(spec, ThickLensSpec):
        raise TypeError("make_thick_lens requires a ThickLensSpec dataclass argument")
    mm = spec.to_mm()
    return thick.Lens(
        n_lens=mm.n_lens,
        R1=mm.R1,
        R2=mm.R2,
        t=mm.t,
        n_before=mm.n_before,
        n_after=mm.n_after,
        vertex=mm.vertex,
        D=mm.D,
        abbe=mm.abbe,
    )
