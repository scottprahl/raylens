"""Plotting namespace for ray diagrams.

This namespace re-exports layout helpers and drawing primitives:

- `Optical`, `Spherical`, `Thin`: paraxial diagram models from
  `raylens.layout`.
- `Object`, `Stop`, `draw_arrow`: scene elements from `raylens.surface`.

Use this namespace for visualization. For numerical tracing APIs, use
`raylens.paraxial` or `raylens.exact`.
"""

from ..layout import Optical, Spherical, Thin
from ..surface import Object, Stop, draw_arrow

__all__ = ["Optical", "Spherical", "Thin", "Object", "Stop", "draw_arrow"]
