.. |pypi| image:: https://img.shields.io/pypi/v/raylens?color=68CA66
   :target: https://pypi.org/project/raylens/
   :alt: PyPI

.. |github| image:: https://img.shields.io/github/v/tag/scottprahl/raylens?label=github&color=68CA66
   :target: https://github.com/scottprahl/raylens
   :alt: GitHub

.. |conda| image:: https://img.shields.io/conda/vn/conda-forge/raylens?label=conda&color=68CA66
   :target: https://github.com/conda-forge/raylens-feedstock
   :alt: Conda

.. |doi| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.7949263.svg
   :target: https://doi.org/10.5281/zenodo.7949263
   :alt: DOI

.. |license| image:: https://img.shields.io/github/license/scottprahl/raylens?color=68CA66
   :target: https://github.com/scottprahl/raylens/blob/main/LICENSE.txt
   :alt: License

.. |test| image:: https://github.com/scottprahl/raylens/actions/workflows/test.yaml/badge.svg
   :target: https://github.com/scottprahl/raylens/actions/workflows/test.yaml
   :alt: Testing

.. |docs| image:: https://readthedocs.org/projects/raylens/badge?color=68CA66
   :target: https://raylens.readthedocs.io
   :alt: Docs

.. |downloads| image:: https://img.shields.io/pypi/dm/raylens?color=68CA66
   :target: https://pypi.org/project/raylens/
   :alt: Downloads

.. |lite| image:: https://img.shields.io/badge/try-JupyterLite-68CA66.svg
   :target: https://scottprahl.github.io/raylens/
   :alt: Try JupyterLite


raylens
========

|pypi| |github| |conda| |doi|

|license| |test| |docs| |downloads|

|lite|

Paraxial and exact ray tracing for spherical optics
---------------------------------------------------

``raylens`` is a Python package for first-order (paraxial) and exact
(direction-cosine) ray tracing through spherical refracting surfaces, thin
lenses, thick lenses, and mirrors.

It is designed for optics education, lens design exploration, and engineering
workflows where you want both analytical first-order behavior and geometric
exact tracing in one API.

The package includes:

- paraxial tracing and third-order Seidel/Smith aberration calculations
- exact 3D ray primitives for spherical interfaces
- sequential system tracing through ordered surfaces
- plotting/layout helpers for object-image and principal-ray diagrams
- notebook-friendly examples for surfaces, mirrors, thin/thick lenses, and
  multi-element systems


Namespaces
----------

Primary namespaces are explicit and separated by purpose:

- ``raylens.paraxial``: first-order optics and typed paraxial APIs
- ``raylens.exact``: exact direction-cosine ray tracing
- ``raylens.plotting``: layout and drawing helpers
- ``raylens.legacy``: deprecated APIs kept for migration


JupyterLite Implementation
--------------------------

You can run the project notebooks in the browser using JupyterLite:

|lite|

This is useful for teaching, demos, and quick experiments without local
installation.


Installation
------------

Install from PyPI:

.. code-block:: bash

    pip install raylens

Conda (if/when available):

.. code-block:: bash

    conda install -c conda-forge raylens


Quick Start
-----------

Typed paraxial trace with mm-internal boundary conversion:

.. code-block:: python

    import numpy as np
    from raylens import paraxial

    spec = paraxial.TraceInput(
        n=np.array([1.0, 1.5, 1.0]),
        R=np.array([np.inf, 50.0, -50.0]),
        d=np.array([-250.0, 4.0, 60.0]),
        y_start=0.0,
        u_start=0.08,
        unit="mm",
    )
    out = paraxial.yu_raytrace(spec, output_unit="mm")
    print(f"{'surface':>7} {'y (mm)':>10} {'u (deg)':>8}")
    for i, (y_val, u_val) in enumerate(zip(out.y, out.u), start=1):
        print(f"{i:7d} {y_val:10.3f} {np.degrees(u_val):8.1f}")

.. code-block:: text

    surface     y (mm)  u (deg)
          1      0.000      4.6
          2    -20.000      4.6
          3    -19.253     10.7

Shared sequential tracing for paraxial and exact pathways:

.. code-block:: python

    from raylens import SequentialSystem, surface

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
    print(f"paraxial y @ z=80 mm: {paraxial_ray.y:.3f} mm")
    print(f"exact y @ z=80 mm:    {exact_ray.y:.3f} mm")
    print(f"difference:           {paraxial_ray.y - exact_ray.y:.3f} mm")

.. code-block:: text

    paraxial y @ z=80 mm: -4.200 mm
    exact y @ z=80 mm:    -19.098 mm
    difference:           14.898 mm

.. image:: docs/images/readme_quickstart_sequential.svg
   :alt: Sequential paraxial and exact quick-start plot

Thin-lens object/image layout:

.. code-block:: python

    from raylens import layout, thin

    lens = thin.Simple(f=75.0, vertex=10.0)
    system = layout.Thin(lens)
    system.draw_object_image(z_object=-250.0, y_object=20.0, rays=True, virtual=True)

.. image:: docs/images/readme_quickstart_layout.svg
   :alt: Thin-lens object-image layout quick-start plot

Both figures above are generated by:
``docs/images/make_readme_images.py``.


Documentation and Examples
--------------------------

Project documentation and API reference:

- https://raylens.readthedocs.io

Repository notebooks and examples:

- https://github.com/scottprahl/raylens/tree/main/docs


Testing
-------

The repository uses separate test targets for Python tests and notebook
execution:

.. code-block:: bash

    make test

Runs the non-notebook test suite.

.. code-block:: bash

    make note-test

Runs notebook execution tests only.


Citation
--------

If you use ``raylens`` in research, teaching, or technical work, cite:

Prahl, S. *raylens: paraxial and exact ray tracing with python.*
https://doi.org/10.5281/zenodo.7949263

BibTeX:

.. code-block:: bibtex

    @software{prahl_raylens,
      author  = {Scott Prahl},
      title   = {raylens: paraxial and exact ray tracing with python},
      doi     = {10.5281/zenodo.7949263},
      url     = {https://github.com/scottprahl/raylens}
    }


Support
-------

Issues and feature requests:

- https://github.com/scottprahl/raylens/issues


License
-------

``raylens`` is released under the MIT License.
