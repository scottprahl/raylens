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
* fix ``LchC()``, which rounded down to a whole number and used the secondary color
* remove ``TSchC()`` and ``SchC()``, because their estimate of the secondary spectrum was wrong
* fix ``aberrations_with_stop()`` for a stop in front of the lens and an object that is not at infinity
* fix the aberrations, axial color, and natural stop of thin lenses that are not in air
* fix ``spherical_blur_location()`` and the chromatic blur in ``blurs()`` for objects that are not at infinity
* fix ``astigmatic_blur_location()``, which was not halfway between the sagittal and tangential foci
* add third-order aberrations, axial and lateral color, blurs, ``aberrations_with_stop()``, and ``natural_stop()`` to thick lenses
* raise ``ValueError`` in ``natural_stop()`` if no position of the stop eliminates coma, instead of returning a wrong position
* add ``thick.Amici`` and ``thick.Bravais`` lenses, and ``two_lenses.bravais()``
* add Galilean and Newtonian telescopes in ``raylens.telescope``, and a notebook that shows how they are used
* add Huygens and Ramsden eyepieces in ``raylens.eyepiece``, and a notebook that compares them and shows how to remove their coma
* add classic and infinity-corrected microscopes in ``raylens.microscope``, and a notebook that shows how they are used
* add projectors with a condenser in ``raylens.projector``, and a notebook that shows how to design one
* sympy is no longer required
* add a notebook on the aberrations of thick lenses
* allow a height and a stop position in ``TchC()``, because moving the stop gives a thin lens lateral color
* add third-order aberrations, blurs, ``aberrations_with_stop()``, and ``natural_stop()`` to mirrors, and a notebook that shows them; the old ``aberrations()`` of a mirror is now ``surface_aberrations()``
* add ``mirror.Conic`` and ``mirror.Parabolic``, and ``reflect_exact()`` for exact rays
* return a parabolic mirror from ``Newtonian.primary()``
* add ``ray_fan()`` and ``draw_ray_fan()``, which give the transverse aberration as a function of the slope of the ray
* add ``marginal=True`` to ``draw_system()`` and ``draw_object_image()``, which draws dotted marginal rays
* add ``Thorlabs.draw_catalog()``, which draws lenses with their name, shape, diameter, and focal length
* add ``two_lenses.Pair``, which combines two lens objects and has the same methods as a single lens, including aberrations and color; pairs can be combined to make a triplet
* return diopters from ``power()`` in all modules, as thin lenses did; it was 1/mm for surfaces, mirrors, thick lenses, and pairs of lenses
* describe all lengths in mm
* swap ``z`` and ``y`` in the description of a ``Paraxial`` ray, which were reversed
* raise ``ValueError`` for an unknown lens in ``Thorlabs()``
* allow ``thick.Thorlabs.list()`` without a lens, and also list the diameter and shape
* remove the lowercase letter at the end of 15 Thorlabs part numbers, such as ``LA1254c``
* raise ``ValueError`` for ``Aplanatic`` lenses that would need an index of one or less
* return infinity instead of raising ``ZeroDivisionError`` for lenses without power and objects at a focal point
* raise ``ValueError`` for transverse aberrations when the image is at infinity
* remove ``raylens.legacy``, ``raylens.raytrace1``, and ``layout.raytrace()``; use ``ray.Exact``, ``surface.Spherical``, and ``layout.yu_raytrace()``
* reword the problems in the notebooks, and give each one a descriptive heading
* give the notebooks titles in the same style, remove their dates, and group them by topic in the documentation
* fix the image location, defocus, and radii printed in ``03a-thin-lens-aberrations.ipynb``
* fix lens powers, focal points, the image formed by a glass sphere, and drawings with a stop in the notebooks
* install ``raylens`` instead of ``miepython`` when ``01-surface.ipynb`` runs in JupyterLite
* fix the Amici prism in ``01c-prism.ipynb``, so that light goes through all three prisms
* rename the notebooks to ``01b-raytrace-basics.ipynb``, ``01c-prism.ipynb``, and ``05-two-lenses.ipynb``
* remove the notebook ``06-layout.ipynb``, which repeated ``06-multi-lens-aberrations.ipynb``
* move the notebook ``paraxial-testing.ipynb`` to ``pyraytrace``
* add ``Ray``, ``Sphere``, ``ThinLens``, and ``Prism``, and draw planes on both sides of the axis
* require Python 3.11 or later, and support Python 3.15
* remove ``scipy`` from the requirements, because it was not used
* add tests against independent calculations, and require 100% coverage
* test the built wheel, on Linux for each push, and also on Windows before a release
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
