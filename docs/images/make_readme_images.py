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
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raylens import SequentialSystem, layout, paraxial, surface, thin  # noqa: E402


OUT_DIR = Path(__file__).resolve().parent
FIGSIZE = (8, 4.5)


def _save_current_figure(filename: str) -> Path:
    """Save current matplotlib figure to docs/images."""
    path = OUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def make_quickstart_paraxial_plot() -> Path:
    """Generate a plot from the typed paraxial trace README snippet."""
    # This block mirrors the README Quick Start paraxial example.
    spec = paraxial.TraceInput(
        n=np.array([1.0, 1.5, 1.0]),
        R=np.array([np.inf, 50.0, -50.0]),
        d=np.array([-250.0, 4.0, 60.0]),
        y_start=0.0,
        u_start=0.08,
        unit="mm",
    )
    out = paraxial.yu_raytrace(spec, output_unit="mm")

    z = np.zeros_like(out.y)
    z[1:] = np.cumsum(spec.d[: len(out.y) - 1])

    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax1.plot(z, out.y, marker="o", color="tab:blue", linewidth=2, label="Ray height y (mm)")
    ax1.set_xlabel("Axial position z (mm)")
    ax1.set_ylabel("Height y (mm)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(z, out.u, marker="s", color="tab:red", linewidth=2, label="Ray angle u (rad)")
    ax2.set_ylabel("Angle u (rad)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.suptitle("README Quick Start: Typed Paraxial Trace")
    return _save_current_figure("readme_quickstart_paraxial.svg")


def make_quickstart_sequential_plot() -> Path:
    """Generate a plot from the SequentialSystem README snippet."""
    # This block mirrors the README Quick Start sequential tracing example.
    surfaces = (
        surface.Spherical(1.0, 1.5, R=80.0, vertex=0.0),
        surface.Spherical(1.5, 1.0, R=-80.0, vertex=6.0),
    )
    system = SequentialSystem(surfaces)

    z_object = -120.0
    h_ray = 10.0
    z_plane = 70.0

    _, ax = plt.subplots(figsize=FIGSIZE)

    for s in surfaces:
        s.draw()
        ax.axvline(s.vertex, color="tab:gray", lw=0.9, alpha=0.45)

    system.trace_paraxial(z_object=z_object, h_ray=h_ray, z_plane=z_plane, draw=True, color="tab:green", lw=2)
    system.trace_exact(z_object=z_object, h_ray=h_ray, z_plane=z_plane, draw=True)

    paraxial_ray = system.trace_paraxial(z_object=z_object, h_ray=h_ray, z_plane=z_plane, draw=False)
    exact_ray = system.trace_exact(z_object=z_object, h_ray=h_ray, z_plane=z_plane, draw=False)

    ax.scatter([paraxial_ray.z], [paraxial_ray.y], color="tab:green", s=25, zorder=3)
    ax.scatter([exact_ray.z], [exact_ray.y], color="tab:blue", s=25, zorder=3)

    ax.plot([], [], color="tab:green", lw=2, label="Paraxial trace")
    ax.plot([], [], color="tab:blue", lw=1.5, label="Exact trace")
    ax.axhline(0, color="black", linestyle="-.", lw=1)
    ax.set_xlim(z_object - 5, z_plane + 5)
    ax.set_xlabel("Optical axis z (mm)")
    ax.set_ylabel("Height y (mm)")
    ax.set_title("README Quick Start: Sequential Paraxial vs Exact Trace")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)

    return _save_current_figure("readme_quickstart_sequential.svg")


def make_quickstart_layout_plot() -> Path:
    """Generate a layout figure for README insertion."""
    lens = thin.Simple(f=75.0, vertex=10.0)
    system = layout.Thin(lens)
    with plt.rc_context({"figure.figsize": FIGSIZE}):
        system.draw_object_image(z_object=-250.0, y_object=20.0, rays=True, virtual=True)

    plt.title("README Example: Thin-Lens Object/Image Layout")
    return _save_current_figure("readme_quickstart_layout.svg")


def main() -> None:
    """Generate all README images."""
    generated = [
        make_quickstart_paraxial_plot(),
        make_quickstart_sequential_plot(),
        make_quickstart_layout_plot(),
    ]
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
