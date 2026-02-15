"""Deprecated shim for :mod:`raylens.legacy.raytrace1`.

Importing from this module emits `DeprecationWarning`.
Use `raylens.legacy.raytrace1` directly while migrating.
"""

import warnings

from .legacy.raytrace1 import Ray, SphericalSurface, trace_ray

warnings.warn(
    "raylens.raytrace1 is deprecated; use raylens.legacy.raytrace1 instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["Ray", "SphericalSurface", "trace_ray"]
