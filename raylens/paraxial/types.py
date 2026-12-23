"""Dataclass boundary types for paraxial APIs.

Raylens paraxial internals operate in millimeters. These types make unit
handling explicit at API boundaries by allowing caller-facing values in
either mm or m and providing deterministic conversion helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

LengthUnit = Literal["mm", "m"]


def _scale_to_mm(unit: LengthUnit) -> float:
    if unit == "mm":
        return 1.0
    if unit == "m":
        return 1000.0
    raise ValueError("unit must be 'mm' or 'm'")


def _scale_from_mm(unit: LengthUnit) -> float:
    if unit == "mm":
        return 1.0
    if unit == "m":
        return 0.001
    raise ValueError("unit must be 'mm' or 'm'")


@dataclass(frozen=True)
class TraceInput:
    """Boundary inputs for sequential paraxial y-u tracing."""

    n: npt.NDArray[np.float64]
    R: npt.NDArray[np.float64]
    d: npt.NDArray[np.float64]
    y_start: float
    u_start: float
    unit: LengthUnit = "mm"

    def __post_init__(self) -> None:
        """Convert the arrays and check that their lengths match."""
        n = np.asarray(self.n, dtype=float)
        r = np.asarray(self.R, dtype=float)
        d = np.asarray(self.d, dtype=float)
        if not (len(n) == len(r) == len(d)):
            raise ValueError("n, R, and d must have the same length")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "R", r)
        object.__setattr__(self, "d", d)

    def to_mm(self) -> "TraceInput":
        """Return an equivalent input expressed in mm."""
        scale = _scale_to_mm(self.unit)
        if scale == 1:
            return self
        return TraceInput(
            n=self.n,
            R=self.R * scale,
            d=self.d * scale,
            y_start=self.y_start * scale,
            u_start=self.u_start,
            unit="mm",
        )


@dataclass(frozen=True)
class TraceResult:
    """Paraxial y-u trace outputs with explicit length unit."""

    y: npt.NDArray[np.float64]
    u: npt.NDArray[np.float64]
    unit: LengthUnit = "mm"

    def to_unit(self, unit: LengthUnit) -> "TraceResult":
        """Return output converted from mm to the requested unit."""
        if self.unit != "mm":
            raise ValueError("TraceResult must be in mm before conversion")
        scale = _scale_from_mm(unit)
        return TraceResult(y=np.asarray(self.y, dtype=float) * scale, u=np.asarray(self.u, dtype=float), unit=unit)


@dataclass(frozen=True)
class AberrationInput:
    """Boundary inputs for system aberration aggregation."""

    n: npt.NDArray[np.float64]
    R: npt.NDArray[np.float64]
    y_axial: npt.NDArray[np.float64]
    u_axial: npt.NDArray[np.float64]
    y_chief: npt.NDArray[np.float64]
    u_chief: npt.NDArray[np.float64]
    unit: LengthUnit = "mm"

    def __post_init__(self) -> None:
        """Convert the arrays and check that their lengths match."""
        n = np.asarray(self.n, dtype=float)
        r = np.asarray(self.R, dtype=float)
        y_a = np.asarray(self.y_axial, dtype=float)
        u_a = np.asarray(self.u_axial, dtype=float)
        y_c = np.asarray(self.y_chief, dtype=float)
        u_c = np.asarray(self.u_chief, dtype=float)
        size = len(n)
        if not (len(r) == len(y_a) == len(u_a) == len(y_c) == len(u_c) == size):
            raise ValueError("all aberration input arrays must have the same length")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "R", r)
        object.__setattr__(self, "y_axial", y_a)
        object.__setattr__(self, "u_axial", u_a)
        object.__setattr__(self, "y_chief", y_c)
        object.__setattr__(self, "u_chief", u_c)

    def to_mm(self) -> "AberrationInput":
        """Return equivalent aberration input expressed in mm."""
        scale = _scale_to_mm(self.unit)
        if scale == 1:
            return self
        return AberrationInput(
            n=self.n,
            R=self.R * scale,
            y_axial=self.y_axial * scale,
            u_axial=self.u_axial,
            y_chief=self.y_chief * scale,
            u_chief=self.u_chief,
            unit="mm",
        )


@dataclass(frozen=True)
class SphericalSurfaceSpec:
    """Boundary specification for building a paraxial spherical surface."""

    n_before: float
    n_after: float
    R: float
    vertex: float = 0.0
    unit: LengthUnit = "mm"

    def to_mm(self) -> "SphericalSurfaceSpec":
        """Return an equivalent specification expressed in mm."""
        scale = _scale_to_mm(self.unit)
        if scale == 1:
            return self
        return SphericalSurfaceSpec(
            n_before=self.n_before,
            n_after=self.n_after,
            R=self.R * scale,
            vertex=self.vertex * scale,
            unit="mm",
        )


@dataclass(frozen=True)
class ThinLensSpec:
    """Boundary specification for building a paraxial thin lens."""

    n_lens: float
    R1: float
    R2: float
    n_before: float = 1.0
    n_after: float = 1.0
    vertex: float = 0.0
    D: float = 25.4
    abbe: float = 65.0
    unit: LengthUnit = "mm"

    def to_mm(self) -> "ThinLensSpec":
        """Return an equivalent specification expressed in mm."""
        scale = _scale_to_mm(self.unit)
        if scale == 1:
            return self
        return ThinLensSpec(
            n_lens=self.n_lens,
            R1=self.R1 * scale,
            R2=self.R2 * scale,
            n_before=self.n_before,
            n_after=self.n_after,
            vertex=self.vertex * scale,
            D=self.D * scale,
            abbe=self.abbe,
            unit="mm",
        )


@dataclass(frozen=True)
class ThickLensSpec:
    """Boundary specification for building a paraxial thick lens."""

    n_lens: float
    R1: float
    R2: float
    t: float
    n_before: float = 1.0
    n_after: float = 1.0
    vertex: float = 0.0
    D: float = 25.0
    abbe: float = 65.0
    unit: LengthUnit = "mm"

    def to_mm(self) -> "ThickLensSpec":
        """Return an equivalent specification expressed in mm."""
        scale = _scale_to_mm(self.unit)
        if scale == 1:
            return self
        return ThickLensSpec(
            n_lens=self.n_lens,
            R1=self.R1 * scale,
            R2=self.R2 * scale,
            t=self.t * scale,
            n_before=self.n_before,
            n_after=self.n_after,
            vertex=self.vertex * scale,
            D=self.D * scale,
            abbe=self.abbe,
            unit="mm",
        )
