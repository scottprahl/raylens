"""Paraxial namespace for first-order optics.

Use this namespace for small-angle models and typed boundary APIs.

Key exports:

- Core optical models re-exported from the package root:
  `surface`, `thin`, `thick`, `mirror`, `two_lenses`, `telescope`,
  `eyepiece`, `microscope`, `projector`.
- Ray primitive: `Paraxial`.
- Typed/dataclass API: `TraceInput`, `TraceResult`, `AberrationInput`,
  `SphericalSurfaceSpec`, `ThinLensSpec`, `ThickLensSpec`.
- Functional API wrappers: `yu_raytrace`, `aberrations`, `make_surface`,
  `make_thin_lens`, `make_thick_lens`.
- Shared sequential entry points: `SequentialSystem`, `trace_paraxial`.
"""

from .. import eyepiece, microscope, mirror, projector, surface, telescope, thick, thin, two_lenses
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
    "telescope",
    "eyepiece",
    "microscope",
    "projector",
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
