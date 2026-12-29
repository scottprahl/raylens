.. |test-badge| image:: https://github.com/scottprahl/raylens/actions/workflows/test.yaml/badge.svg
   :target: https://github.com/scottprahl/raylens/actions/workflows/test.yaml
   :alt: Testing

.. |coverage-badge| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/scottprahl/raylens/main/.github/coverage.json
   :target: https://github.com/scottprahl/raylens/blob/main/.github/coverage.json
   :alt: Coverage

.. |pypi-badge| image:: https://img.shields.io/pypi/v/raylens?color=4c1
   :target: https://pypi.org/project/raylens/
   :alt: PyPI

.. |pyversions-badge| image:: https://img.shields.io/pypi/pyversions/raylens?color=4c1
   :target: https://pypi.org/project/raylens/
   :alt: Python versions

.. |conda-badge| image:: https://img.shields.io/conda/vn/conda-forge/raylens?label=conda&color=4c1
   :target: https://github.com/conda-forge/raylens-feedstock
   :alt: Conda

.. |downloads-badge| image:: https://img.shields.io/pypi/dm/raylens?color=4c1
   :target: https://pypi.org/project/raylens/
   :alt: Downloads

.. |license-badge| image:: https://img.shields.io/badge/license-MIT-4c1
   :target: https://github.com/scottprahl/raylens/blob/main/LICENSE.txt
   :alt: License

.. |readthedocs-badge| image:: https://readthedocs.org/projects/raylens/badge
   :target: https://raylens.readthedocs.io
   :alt: Docs

.. |doi-badge| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25614685-4c1
   :target: https://doi.org/10.5281/zenodo.25614685
   :alt: DOI

.. |lite-badge| image:: https://img.shields.io/badge/try-JupyterLite-4c1.svg
   :target: https://scottprahl.github.io/raylens/
   :alt: Try JupyterLite


raylens
=======

=================  =====================================================================
**Testing**        |test-badge| |coverage-badge|
**Package**        |pypi-badge| |conda-badge| |pyversions-badge| |downloads-badge|
**Documentation**  |readthedocs-badge| |doi-badge| |license-badge|
**Explore**        |lite-badge|
=================  =====================================================================

Paraxial and exact ray tracing for spherical optics
---------------------------------------------------

``raylens`` is a Python package for designing and teaching with lenses and
mirrors.  It finds images with first-order (paraxial) optics, calculates
third-order aberrations, traces exact rays, and draws the results.

- **Lenses and mirrors:** thin and thick lenses, pairs of lenses, spherical,
  parabolic, and other conic mirrors, and prisms
- **Images:** focal lengths, principal planes, positions, and magnifications
- **Aberrations:** spherical aberration, coma, astigmatism, field curvature,
  distortion, axial and lateral color, blur sizes, and the effect of the stop
- **Exact rays:** through any sequence of spherical surfaces, and from conic
  mirrors
- **Lens design:** lenses with minimum spherical aberration or without coma,
  and aplanatic, Amici, and Bravais lenses
- **Instruments:** Galilean and Newtonian telescopes, Huygens and Ramsden
  eyepieces, microscopes, and projectors
- **Catalog:** more than 150 Thorlabs singlets

All lengths are in mm, and light travels towards +z.  An object in front of a
lens has a negative position.


Installation
------------

.. code-block:: bash

    pip install raylens

You can also run all of the notebooks in your browser, without installing
anything:

|lite-badge|


Examples
--------

Image formed by a lens
~~~~~~~~~~~~~~~~~~~~~~

An object that is 10 mm high is 250 mm in front of a lens with a focal length
of 75 mm.

.. code-block:: python

    from raylens import thin

    lens = thin.Simple(f=75, D=30)
    lens.draw_object_image(-250, 10, marginal=True)
    print("image position %.1f mm" % lens.image_distance(-250))
    print("magnification  %.2f" % lens.transverse_magnification(-250))

.. code-block:: text

    image position 107.1 mm
    magnification  -0.43

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_thin_lens.svg
   :alt: Rays from an object through a thin lens to its image


Exact rays through a thick lens
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Exact rays at the edge of a lens cross the axis too close to the lens.  This is
spherical aberration.

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from raylens import SequentialSystem, thick

    lens = thick.Lens(n_lens=1.5, R1=50, R2=-50, t=10, D=36)
    system = SequentialSystem([lens.front_surface(), lens.back_surface()])

    fig, ax = plt.subplots(figsize=(8, 4))
    lens.draw(ax)
    for y in np.linspace(-15, 15, 11):
        system.trace_exact(-15, y, z_plane=70, uvw_start=(0, 0, 1), draw=True, color="blue", lw=1)
    ax.plot([lens.image_distance(-np.inf)], [0], "ro", label="paraxial focus")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    ax.legend()

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_exact_rays.svg
   :alt: Exact rays through a biconvex lens miss the paraxial focus


Which way should a plano-convex lens face?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A plano-convex lens focuses parallel light much better when its curved side
faces the light.  The graphs show how far each ray lands from the ideal focus.

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from raylens import thick

    curved_first = thick.Lens(1.5168, 51.5, np.inf, 3.6)
    flat_first = thick.Lens(1.5168, np.inf, -51.5, 3.6)

    plt.figure(figsize=(9, 4))
    for i, lens in enumerate([curved_first, flat_first]):
        plt.subplot(1, 2, i + 1)
        lens.draw_ray_fan(z_object=-np.inf, h_lens=10)
        plt.ylim(-0.5, 0.5)
        plt.title(["curved side first", "flat side first"][i])
        print("spherical aberration %.3f mm" % lens.TSC(-np.inf, 10))
    plt.tight_layout()

.. code-block:: text

    spherical aberration -0.110 mm
    spherical aberration -0.434 mm

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_ray_fans.svg
   :alt: Transverse aberration of a plano-convex lens in both directions


Achromatic doublet
~~~~~~~~~~~~~~~~~~

Two lenses can be combined, and then have the same methods as a single lens.
The crown and flint glass in this pair almost cancel the axial color.

.. code-block:: python

    import numpy as np
    from raylens import thick, two_lenses

    crown = thick.Lens(1.5168, 44.8, -44.8, 6.0, abbe=64.17)
    flint = thick.Lens(1.6200, -44.8, -814.0, 2.5, abbe=36.37, vertex=6.0)
    doublet = two_lenses.Pair(crown, flint)
    singlet = thick.MinSpherical(1.5168, f=doublet.EFL(), t=6.0, z_object=-np.inf)
    singlet.abbe = 64.17

    for name, lens in [("doublet", doublet), ("singlet", singlet)]:
        color = lens.LchC(-np.inf, 10)
        spherical = lens.TSC(-np.inf, 10)
        print("%s  f=%.1f mm  color %6.3f mm  spherical %6.3f mm" % (name, lens.EFL(), color, spherical))

.. code-block:: text

    doublet  f=99.5 mm  color -0.111 mm  spherical -0.030 mm
    singlet  f=99.5 mm  color -1.527 mm  spherical -0.102 mm

Spherical and parabolic mirrors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A parabolic mirror has a perfect image on its axis, but it has the same coma as
a spherical mirror.  These are the images of a star that is 0.5° from the axis.

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from raylens import mirror

    f = 1000
    r, phi = np.meshgrid(np.linspace(0, 100, 12), np.linspace(0, 2 * np.pi, 61))
    start = np.stack([r * np.cos(phi), r * np.sin(phi), 0 * r], axis=-1)
    angle = np.radians(0.5)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
    for ax, m in zip(axes, [mirror.Spherical(R=-2 * f), mirror.Parabolic(f)]):
        p, d = m.reflect_exact(start, [0, np.sin(angle), np.cos(angle)])
        image = p + d * (-f - p[..., 2:]) / d[..., 2:]
        ax.plot(1000 * image[..., 0], 1000 * (image[..., 1] - f * np.tan(angle)), "b.", markersize=2)
        ax.set_aspect("equal")
        ax.set_title(type(m).__name__)
        ax.set_xlabel("x (µm)")
    axes[0].set_ylabel("y (µm)")

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_mirrors.svg
   :alt: Images of a star formed by a spherical and a parabolic mirror


Newtonian telescope
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import matplotlib.pyplot as plt
    from raylens import telescope

    scope = telescope.Newtonian(f_objective=750, f_eyepiece=25, D=150)
    plt.figure(figsize=(10, 4))
    scope.draw()
    print("magnification %.0f" % scope.magnification())
    print("exit pupil    %.1f mm" % scope.exit_pupil_diameter())

.. code-block:: text

    magnification -30
    exit pupil    5.0 mm

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_telescope.svg
   :alt: Rays through a Newtonian telescope


Microscope
~~~~~~~~~~

.. code-block:: python

    import matplotlib.pyplot as plt
    from raylens import microscope

    scope = microscope.InfinityCorrected.from_powers(objective=10, eyepiece=10, NA=0.25)
    plt.figure(figsize=(9, 4))
    scope.draw()
    print("magnification %.0f" % scope.magnification())
    print("resolution    %.2f µm" % (1000 * scope.resolution()))
    print("field of view %.1f mm" % scope.field_of_view(field_number=18))

.. code-block:: text

    magnification -100
    resolution    1.34 µm
    field of view 1.8 mm

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_microscope.svg
   :alt: Rays through an infinity-corrected microscope


Slide projector
~~~~~~~~~~~~~~~

The condenser forms an image of the lamp in the projection lens, so that light
through every point of the slide fills the lens.

.. code-block:: python

    import matplotlib.pyplot as plt
    from raylens import projector

    p = projector.Projector.for_screen(width=2650, distance=7760, D=24.4, source=9.9, slide=(34, 22))
    plt.figure(figsize=(10, 4))
    p.draw()
    print("focal length of projection lens %.0f mm" % p.f_lens)
    print("focal length of condenser       %.0f mm" % p.condenser_focal_length())
    print("brightness of the screen        %.0f lux" % p.illuminance(luminance=30, transmission=0.6))

.. code-block:: text

    focal length of projection lens 98 mm
    focal length of condenser       30 mm
    brightness of the screen        140 lux

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_projector.svg
   :alt: Light from the lamp of a slide projector through the slide and the projection lens


Lenses from the Thorlabs catalog
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import matplotlib.pyplot as plt
    from raylens import thick

    plt.figure(figsize=(10, 6))
    thick.Thorlabs.draw_catalog(["LA1131", "LB1471", "LBF254-050", "LC1715", "LD2297", "LE1076", "LF1547"])

.. image:: https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/readme_catalog.svg
   :alt: Seven Thorlabs lenses with their shape, diameter, and focal length


Documentation
-------------

The documentation at https://raylens.readthedocs.io has notebooks on all of
these topics, with examples from well-known optics textbooks, and a description
of every function.


Citation
--------

If you use ``raylens`` in academic, instructional, or applied technical work, please cite:

Prahl, S. (2026). *raylens: Paraxial and exact ray tracing for spherical optics* (Version 0.5.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25614685

BibTeX
~~~~~~

.. code-block:: bibtex

   @software{raylens_prahl_2026,
     author    = {Scott Prahl},
     title     = {raylens: Paraxial and exact ray tracing for spherical optics},
     year      = {2026},
     version   = {0.5.0},
     doi       = {10.5281/zenodo.25614685},
     url       = {https://github.com/scottprahl/raylens},
     publisher = {Zenodo}
   }

Citing an earlier version
~~~~~~~~~~~~~~~~~~~~~~~~~

The DOI above always resolves to the newest release.  Zenodo also assigns a separate DOI
to each release.  To cite the version that you used:

1. Find your version with ``print(raylens.__version__)``.
2. Open the `Zenodo record <https://doi.org/10.5281/zenodo.25614685>`_ and select that
   version from the list of versions.
3. In the citation above, replace the version, the year, and the DOI with those shown on
   that page.

For example, version 0.5.0 was released in 2026 and its DOI is
`10.5281/zenodo.25614686 <https://doi.org/10.5281/zenodo.25614686>`_.


License
-------

``raylens`` is released under the MIT License.
