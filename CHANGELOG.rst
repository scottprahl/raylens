Changelog
=========

0.5.0 (unreleased)
------------------
* fix exact ray tracing, which gave wrong heights and directions in ``Exact.move()``, ``Exact.move_and_bend()``, and ``trace_exact()``
* aim the default ray in ``trace_exact()`` at the origin, as in ``trace_paraxial()``
* fix ``thick.Lens.image_distance()``, which gave the same result for all object positions
* fix ``object_distance()`` and the magnifications of thick lenses, which left out the principal planes
* fix the focal lengths ``BFL()`` and ``FFL()`` of thick lenses that are not in air
* fix the thick ``ComaFree``, ``MinSpherical``, and ``Aplanatic`` lenses, which did not have the requested focal length
* fix ``image_distance()``, ``object_distance()``, and the sign of the magnification in ``thick_mirror``
* fix ``two_lenses.axial_magnification()``
* fix rays through a stop behind a thick lens, and the position of its focal point in drawings
* fix ``Sphere.draw_zy()`` for spheres that are not on the axis
* fix ``Spherical.normal()`` and ``Spherical.on_surface()``, which had the center of the sphere at the vertex of the surface
* fix drawings and ``nominal_thickness()`` of lenses with a flat side
* fix the back-projected principal ray and the right edge in ``draw_object_image()`` for lenses that are not at the origin
* fix ``LchC()`` and ``SchC()``, which rounded down to a whole number, and use the primary color in ``LchC()``
* fix ``astigmatic_blur_location()``, which was not halfway between the sagittal and tangential foci
* swap ``z`` and ``y`` in the description of a ``Paraxial`` ray, which were reversed
* raise ``ValueError`` for an unknown lens in ``Thorlabs()``
* remove ``raylens.legacy``, ``raylens.raytrace1``, and ``layout.raytrace()``; use ``ray.Exact``, ``surface.Spherical``, and ``layout.yu_raytrace()``
* move the notebook ``paraxial-testing.ipynb`` to ``pyraytrace``
* add ``Ray``, ``Sphere``, ``ThinLens``, and ``Prism``, and draw planes on both sides of the axis
* require Python 3.11 or later, and support Python 3.15
* remove ``scipy`` from the requirements, because it was not used
* add tests against independent calculations, and require 100% coverage
* test the built wheel, on Linux for each push, and also on macOS and Windows before a release
* move the Makefile targets shared with other packages to ``common.mk``, and run the checks in ``make rcheck`` in parallel
* add ``make citation`` and remove the citation workflow, so that a tagged release contains its own citation
* remove the DOI from the citation, which was the one for ``miepython``

0.4.0 (never released)
----------------------
* migrate package metadata and dependencies into ``pyproject.toml`` and remove legacy ``setup.py``, ``setup.cfg``, and ``requirements.txt`` files
* adopt the miepython-style Makefile with venv-based workflows, JupyterLite build targets, and updated developer task commands
* align GitHub Actions with miepython by updating PyPI publishing, replacing the legacy test workflow, and renaming citation automation
* align Read the Docs builds with pyproject extras by adding ``.readthedocs.yaml`` and removing ``docs/requirements.txt``
* minimize sdist contents by simplifying ``MANIFEST.in`` and moving broad file exclusions into ``pyproject.toml`` check-manifest settings
* remove obsolete repository files and legacy notebook copies from doc/ while keeping maintained notebooks under docs/
* replace ``docs/conf.py`` with a miepython-style Sphinx configuration and include ``docs/_static/custom.css`` for notebook image rendering
* improve API and test documentation with Google-style docstrings, ordered Args sections, and added missing module/function docstrings
* remove inline pylint disable comments from source files and resolve related lint issues including dict literals, keyword-only args, and unused args
* update notebook and source formatting/lint conformance across the repository to satisfy black, ruff, and pylint checks
