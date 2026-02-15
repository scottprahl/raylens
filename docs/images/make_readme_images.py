#!/usr/bin/env python3
"""Generate README figures from the quick-start code snippets.

Run from the repository root:

    PYTHONPATH=. python docs/images/make_readme_images.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raylens import SequentialSystem, layout, surface, thin  # noqa: E402


OUT_DIR = Path(__file__).resolve().parent
FIGSIZE = (8, 4.5)


def _save_current_figure(filename: str) -> Path:
    """Save current matplotlib figure to docs/images."""
    path = OUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def _readme_sequential_example():
    """Run the exact SequentialSystem quick-start setup from README.rst."""
    # 25 mm diameter, 10 mm thick biconvex singlet
    clear_aperture_mm = 25.0
    z_object = -40.0
    z_plane = 80.0
    system = SequentialSystem(
        (
            surface.Spherical(1.0, 1.5, R=50.0, vertex=0.0),
            surface.Spherical(1.5, 1.0, R=-50.0, vertex=10.0),
        )
    )

    # Launch near the edge with zero initial angle.
    h_ray = 0.8 * clear_aperture_mm / 2
    paraxial_ray = system.trace_paraxial(z_object=z_object, h_ray=h_ray, z_plane=z_plane, u_start=0.0)
    exact_ray = system.trace_exact(
        z_object=z_object,
        h_ray=h_ray,
        z_plane=z_plane,
        uvw_start=(0.0, 0.0, 1.0),
    )
    return {
        "clear_aperture_mm": clear_aperture_mm,
        "z_object": z_object,
        "z_plane": z_plane,
        "h_ray": h_ray,
        "system": system,
        "paraxial_ray": paraxial_ray,
        "exact_ray": exact_ray,
    }


def make_quickstart_sequential_plot() -> Path:
    """Generate a plot from the SequentialSystem README snippet."""
    # Keep this image generation anchored to the exact README code block.
    spec = _readme_sequential_example()
    clear_aperture_mm = spec["clear_aperture_mm"]
    z_object = spec["z_object"]
    z_plane = spec["z_plane"]
    h_ray = spec["h_ray"]
    system = spec["system"]
    paraxial_ray = spec["paraxial_ray"]
    exact_ray = spec["exact_ray"]
    surfaces = system.surfaces

    _, ax = plt.subplots(figsize=FIGSIZE)

    for s in surfaces:
        s.draw()
        ax.axvline(s.vertex, color="tab:gray", lw=0.9, alpha=0.45)
    half_aperture = clear_aperture_mm / 2
    ax.plot([surfaces[0].vertex, surfaces[0].vertex], [-half_aperture, half_aperture], color="k", lw=2.0)
    ax.plot([surfaces[1].vertex, surfaces[1].vertex], [-half_aperture, half_aperture], color="k", lw=2.0)

    system.trace_paraxial(z_object=z_object, h_ray=h_ray, z_plane=z_plane, u_start=0.0, draw=True, lw=2)
    paraxial_color = ax.lines[-1].get_color()
    system.trace_exact(z_object=z_object, h_ray=h_ray, z_plane=z_plane, uvw_start=(0.0, 0.0, 1.0), draw=True)
    exact_color = ax.lines[-1].get_color()

    ax.scatter([paraxial_ray.z], [paraxial_ray.y], color=paraxial_color, s=25, zorder=3)
    ax.scatter([exact_ray.z], [exact_ray.y], color=exact_color, s=25, zorder=3)

    ax.plot([], [], color=paraxial_color, lw=2, label="Paraxial trace")
    ax.plot([], [], color=exact_color, lw=1.5, label="Exact trace")
    ax.axhline(0, color="black", linestyle="-.", lw=1)
    ax.set_xlim(z_object - 5, z_plane + 5)
    ax.set_ylim(-28, 14)
    ax.set_xlabel("Optical axis z (mm)")
    ax.set_ylabel("Height y (mm)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)

    return _save_current_figure("readme_quickstart_sequential.svg")


def make_quickstart_layout_plot() -> Path:
    """Generate a layout figure for README insertion."""
    lens = thin.Simple(f=75.0, vertex=10.0)
    system = layout.Thin(lens)
    with plt.rc_context({"figure.figsize": FIGSIZE}):
        system.draw_object_image(z_object=-250.0, y_object=20.0, rays=True, virtual=True)

    return _save_current_figure("readme_quickstart_layout.svg")


def main() -> None:
    """Generate all README images."""
    generated = [
        make_quickstart_sequential_plot(),
        make_quickstart_layout_plot(),
    ]
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
