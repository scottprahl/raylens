"""Deprecated compatibility shim for :mod:`raylens.legacy.raytrace1`."""

import warnings

from .legacy.raytrace1 import Ray, SphericalSurface, trace_ray

warnings.warn(
    "raylens.raytrace1 is deprecated; use raylens.legacy.raytrace1 instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["Ray", "SphericalSurface", "trace_ray"]
