"""Tests of planes, prisms, spheres, and rays at their limits."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import paraxial, plane, prism, ray, sequential, surface, thin


def drawn():
    """Return the points of the last line."""
    return plt.gca().lines[-1].get_xydata()


@pytest.mark.parametrize("make", [plane.Plane, ray.Ray])
def test_zero_direction(make):
    """A direction needs a length."""
    with pytest.raises(ValueError, match="non-zero"):
        make((0, 0, 0), (0, 0, 0))


def test_plane_arguments():
    """Vectors have three parts, and rays need a position and direction."""
    with pytest.raises(ValueError, match="length-3"):
        plane.Plane((0, 0), (0, 0, 1))
    with pytest.raises(TypeError, match="ray must provide"):
        plane.Plane().distance("not a ray")


@pytest.mark.parametrize("sign", [1, -1])
def test_clip_tilted_plane(sign):
    """A line at 45 degrees is cut at the limits for z."""
    p = plane.Plane((0, 0, 0), (0, sign, 1))
    p.draw_zy(ymin=5, ymax=-5, zmin=-2, zmax=3)
    np.testing.assert_allclose(sorted(drawn()[:, 0]), [-2, 3], atol=1e-12)
    np.testing.assert_allclose(drawn()[:, 1], -sign * drawn()[:, 0], atol=1e-12)
    p.draw_zy(ymax=1, zmin=5)
    assert len(plt.gca().lines) == 1


def test_clip_vertical_and_horizontal_planes():
    """Planes outside the limits are not drawn."""
    vertical = plane.Plane((0, 0, 2), (0, 0, 1))
    vertical.draw_zy(zmin=3)
    vertical.draw_zy(zmax=1)
    horizontal = plane.Plane((0, 3, 0), (0, 1, 0))
    horizontal.draw_zy(ymax=1)
    plane.Plane((3, 0, 0), (1, 0, 0)).draw_zy()  # parallel to the drawing
    assert not plt.gca().lines
    horizontal.draw_zy(ymax=5)
    np.testing.assert_allclose(drawn(), [[-1, 3], [1, 3]])


def equilateral(n=1.5):
    """Return a prism with one side along the axis from z=0 to z=1."""
    c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
    base = plane.Plane((0, 0, 0), (0, -1, 0))
    return prism.Prism(base, plane.Plane((0, 0, 0), (0, c, -s)), plane.Plane((0, 0, 1), (0, c, s)), n=n)


def test_minimum_deviation():
    """A ray along the base inside the prism is deviated by 2*asin(n*sin(A/2)) - A."""
    p = equilateral()
    incidence = np.arcsin(1.5 / 2)
    angle = incidence - np.pi / 6
    r = ray.Ray((0, 0.3 - 0.5 * np.tan(angle), 0.3 / np.tan(np.pi / 3) - 0.5), (0, np.sin(angle), np.cos(angle)))
    assert p.trace_through(r)
    assert np.isclose(np.arcsin(r.uvw[1]), -angle)
    assert np.isclose(r.xyz[1], 0.3)


def test_prism_details():
    """Faces, descriptions, and rays that miss."""
    p = equilateral()
    assert "n=1.5" in str(p)
    assert repr(p).startswith("Prism(Plane(")
    np.testing.assert_allclose(p.unit_normal_at((0, 0, 0.5)), (0, -1, 0))
    p.draw_zy(ymin=0)
    assert len(plt.gca().lines) == 3

    miss = ray.Ray((0, -1, 0.5), (0, -1, 0))
    assert not p.trace_through(miss)
    assert p.distance(miss) == np.inf
    with pytest.raises(ValueError, match="not on a prism face"):
        p.refract(miss)
    np.testing.assert_allclose(p.refract(ray.Ray((0, 0, 0.5), (0, 1, 0))), (0, 1, 0))


def test_ray_stays_in_wedge():
    """A ray that enters parallel to the other faces never leaves."""
    front = plane.Plane((0, 0, 0), (0, 0, -1))
    side = plane.Plane((0, 1, 0), (0, 1, 0))
    p = prism.Prism(front, side, plane.Plane((0, -1, 0), (0, -1, 0)), n=1.5)
    assert not p.trace_through(ray.Ray((0, 0, -1), (0, 0, 1)))


def test_total_internal_reflection():
    """Beyond the critical angle light is reflected."""
    out = prism.refract_direction((0, 1, 1), (0, 0, 1), 1.5, 1.0)
    np.testing.assert_allclose(out, np.array([0, 1, -1]) / np.sqrt(2))
    with pytest.raises(ValueError, match="non-zero"):
        prism.refract_direction((0, 0, 0), (0, 0, 1), 1, 1)


def test_sphere():
    """Rays that start inside leave by the far side, and spheres behind are not seen."""
    s = surface.Sphere((0, 0, 5), R=2)
    assert np.isclose(s.distance(ray.Ray((0, 0, 5))), 2)
    assert s.distance(ray.Ray((0, 0, 10))) == np.inf
    np.testing.assert_allclose(s.unit_normal_at((0, 2, 5)), (0, 1, 0))
    with pytest.raises(ValueError, match="center"):
        s.unit_normal_at((0, 0, 5))
    with pytest.raises(TypeError, match="xyz"):
        s.distance("not a ray")


@pytest.mark.parametrize("side, count", [("left", 1), ("right", 1), ("both", 2)])
def test_draw_sphere(side, count):
    """Every point that is drawn is on the sphere, also when it is not on the axis."""
    surface.Sphere((0, 3, 5), R=2).draw_zy(side=side)
    assert len(plt.gca().lines) == count
    for line in plt.gca().lines:
        z, y = line.get_data()
        np.testing.assert_allclose((z - 5) ** 2 + (y - 3) ** 2, 4)
        assert np.isclose(np.ptp(y), 4)


def test_surface_normal():
    """Points must be on the surface, and the drawn normal starts at the center."""
    s = surface.Spherical(1, 1.5, 10, vertex=3)
    np.testing.assert_allclose(s.normal(0, 6, 5), (0, 0.6, -0.8))
    np.testing.assert_allclose(drawn(), [[13, 0], [5, 6]])
    with pytest.raises(ValueError, match="on the spherical surface"):
        s.normal(0, 0, 0)
    surface.Spherical(1, 1.5, -10).draw()
    assert np.isclose(drawn()[:, 0].max(), 0, atol=0.01)


def test_descriptions():
    """Rays and surfaces describe themselves."""
    assert str(ray.Ray((1, 2, 3))) == "xyz=[1.000,2.000,3.000], uvw=[0.000,0.000,1.000] norm=1.0000"
    assert repr(ray.Ray()).startswith("Ray([0.000000")
    assert str(ray.Paraxial(z=1, y=2, u=0.5)) == "z=1.00 y=2.00 u=0.5000"
    assert "norm=1.0000" in str(ray.Exact((0, 0, 0), (0, 0, 1)))


def test_draw_rays():
    """Rays are drawn with z horizontal."""
    ray.Ray((0, 1, 2)).move(3, draw_zy=True)
    np.testing.assert_allclose(drawn(), [[2, 1], [5, 1]])
    ray.Exact((0, 1, 2), (0, 0.6, 0.8)).move(4)
    np.testing.assert_allclose(drawn(), [[2, 1], [6, 4]])


def test_thin_lens_with_rays():
    """The two halves of the lens bend a parallel ray to the focus."""
    lens = thin.ThinLens((0, 1, 10), focal_length=50, thickness=1e-6)
    r = ray.Ray((0, 3, 0))
    for side in (1, 2):
        r.move(lens.distance(r, side))
        r.uvw = lens.refract(r, side)
    assert np.isclose(r.uvw[1] / r.uvw[2], -2 / 50)
    assert lens.distance(ray.Ray((0, 0, 0), (0, 1, 0))) == np.inf
    for method in (lens.distance, lens.refract):
        with pytest.raises(TypeError, match="xyz"):
            method("not a ray")


def test_sequential_limits():
    """Surfaces are checked, and the output plane and direction can be left out."""
    with pytest.raises(TypeError, match="missing"):
        sequential.SequentialSystem(["not a surface"])
    s = surface.Spherical(1, 1.5, 50, vertex=10)
    assert sequential.trace_paraxial(-20, 1, [s]).z == 40
    assert sequential.SequentialSystem([s], default_z_plane=70).trace_exact(-20, 1).z == 70
    for trace in (sequential.trace_paraxial, sequential.trace_exact):
        with pytest.raises(ValueError, match="non-zero"):
            trace(0, 1, [s])


def test_typed_inputs():
    """Inputs are checked before anything is calculated."""
    for function in (
        paraxial.yu_raytrace,
        paraxial.aberrations,
        paraxial.make_surface,
        paraxial.make_thin_lens,
        paraxial.make_thick_lens,
    ):
        with pytest.raises(TypeError, match="dataclass"):
            function(None)
    a, b = np.ones(3), np.ones(2)
    with pytest.raises(ValueError, match="same length"):
        paraxial.TraceInput(a, a, b, 0, 0)
    with pytest.raises(ValueError, match="same length"):
        paraxial.AberrationInput(a, a, a, a, a, b)
    with pytest.raises(ValueError, match="unit must"):
        paraxial.TraceInput(a, a, a, 0, 0, unit="cm").to_mm()


def test_typed_units():
    """Results can be in meters, and specifications in mm are used as they are."""
    n, R, d = np.array([1.0, 1.5, 1.0]), np.array([np.inf, 50.0, -50.0]), np.array([-250.0, 4.0, 60.0])
    spec = paraxial.TraceInput(n, R, d, 1.0, 0.02)
    mm = paraxial.yu_raytrace(spec)
    m = paraxial.yu_raytrace(spec, output_unit="m")
    np.testing.assert_allclose(m.y, mm.y / 1000)
    with pytest.raises(ValueError, match="must be in mm"):
        m.to_unit("mm")
    with pytest.raises(ValueError, match="unit must"):
        mm.to_unit("cm")
    np.testing.assert_allclose(mm.to_unit("mm").y, mm.y)
    chief = paraxial.yu_raytrace(paraxial.TraceInput(n, R, d, 5.0, 0.0))
    with pytest.raises(ValueError, match="output_unit"):
        paraxial.aberrations(paraxial.AberrationInput(n, R, mm.y, mm.u, chief.y, chief.u), output_unit="cm")
    assert paraxial.make_surface(paraxial.SphericalSurfaceSpec(1, 1.5, 50)).R == 50
    assert paraxial.make_thin_lens(paraxial.ThinLensSpec(1.5, 50, -50)).R1 == 50
    assert paraxial.make_thick_lens(paraxial.ThickLensSpec(1.5, 50, -50, 5)).t == 5
