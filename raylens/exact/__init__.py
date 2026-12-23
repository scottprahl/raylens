"""Exact namespace for non-paraxial ray tracing.

Key exports:

- `Exact`: 3D ray primitive using direction cosines.
- `Plane`: 3D geometric plane helper.
- `SequentialSystem`: shared ordered-surface tracer used by both exact and
  paraxial workflows.
- `trace_exact(...)`: one-shot convenience wrapper around
  `SequentialSystem.trace_exact(...)`.
"""

from ..plane import Plane
from ..prism import Prism
from ..ray import Exact
from ..sequential import SequentialSystem, trace_exact

__all__ = ["Exact", "Plane", "Prism", "SequentialSystem", "trace_exact"]
