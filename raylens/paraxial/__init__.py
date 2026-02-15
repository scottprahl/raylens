"""Paraxial optics namespace.

This namespace groups first-order (small-angle) modeling utilities:

- surface/lens models (`surface`, `thin`, `thick`, `mirror`, `two_lenses`)
- sequential paraxial helpers (`yu_raytrace`, `aberrations`) via typed
  dataclass boundaries.
"""

from .. import mirror, surface, thick, thin, two_lenses
from ..ray import Paraxial
from ..sequential import SequentialSystem, trace_paraxial
from .api import aberrations, make_surface, make_thick_lens, make_thin_lens, yu_raytrace
from .types import AberrationInput, SphericalSurfaceSpec, ThickLensSpec, ThinLensSpec, TraceInput, TraceResult

__all__ = [
    "surface",
    "thin",
    "thick",
    "mirror",
    "two_lenses",
    "Paraxial",
    "SequentialSystem",
    "TraceInput",
    "TraceResult",
    "AberrationInput",
    "SphericalSurfaceSpec",
    "ThinLensSpec",
    "ThickLensSpec",
    "yu_raytrace",
    "aberrations",
    "make_surface",
    "make_thin_lens",
    "make_thick_lens",
    "trace_paraxial",
]
