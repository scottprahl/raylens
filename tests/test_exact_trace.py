"""Compare exact traces with an independent calculation using vectors and Snell's law."""

import numpy as np
import pytest

from raylens import ray, surface, thick, thin
from raylens.sequential import trace_exact, trace_paraxial


def independent_trace(point, direction, surfaces, z_plane):
    """Trace by intersecting spheres and applying the vector form of Snell's law."""
    p = np.array(point, dtype=float)
    d = np.array(direction, dtype=float)
    d /= np.linalg.norm(d)
    for s in surfaces:
        if np.isinf(s.R):
            p = p + (s.vertex - p[2]) / d[2] * d
            normal = np.array([0.0, 0.0, -1.0])
        else:
            center = np.array([0.0, 0.0, s.vertex + s.R])
            b = np.dot(d, p - center)
            root = np.sqrt(b**2 - np.dot(p - center, p - center) + s.R**2)
            # the side of the sphere at the vertex
            p = p + (-b - np.sign(s.R) * root) * d
            normal = (p - center) / s.R
        cos_i = -np.dot(normal, d)
        cos_t = np.sqrt(1 - s.mu**2 * (1 - cos_i**2))
        d = s.mu * d + (s.mu * cos_i - cos_t) * normal
    return p + (z_plane - p[2]) / d[2] * d, d


def random_surfaces(rng):
    """Return four surfaces with random curvatures, indices, and spacings."""
    index = [1.0, *rng.uniform(1.3, 1.9, 3), 1.0]
    vertex = np.cumsum(rng.uniform(4, 10, 4))
    radius = rng.choice([-1, 1], 4) * rng.uniform(40, 200, 4)
    radius[rng.integers(4)] = np.inf
    return [surface.Spherical(index[i], index[i + 1], radius[i], vertex=vertex[i]) for i in range(4)]


@pytest.mark.parametrize("seed", range(20))
def test_skew_rays_through_random_systems(seed):
    """Skew rays end at the same point, with the same direction."""
    rng = np.random.default_rng(seed)
    surfaces = random_surfaces(rng)
    xyz = (*rng.uniform(-4, 4, 2), -30.0)
    uvw = np.array([*rng.uniform(-0.1, 0.1, 2), 1.0])
    uvw /= np.linalg.norm(uvw)
    point, direction = independent_trace(xyz, uvw, surfaces, 60.0)

    r = ray.Exact(xyz, uvw)
    for s in surfaces:
        r.move_and_bend(s, 0, draw=False)
        assert np.isinf(s.R) or s.on_surface(r.x, r.y, r.z)
    r.move_to_plane(60.0, draw=False)
    np.testing.assert_allclose([r.x, r.y, r.z], point, atol=1e-10)
    np.testing.assert_allclose([r.u, r.v, r.w], direction, atol=1e-12)


def test_small_rays_are_paraxial():
    """The exact and paraxial traces differ by the cube of the ray height."""
    surfaces = [surface.Spherical(1.0, 1.5, 80.0), surface.Spherical(1.5, 1.0, -80.0, vertex=6.0)]
    difference = []
    for h in (4.0, 2.0, 1.0):
        exact_ray = trace_exact(-120.0, h, surfaces, z_plane=40.0, uvw_start=(0.0, 0.0, 1.0))
        paraxial_ray = trace_paraxial(-120.0, h, surfaces, z_plane=40.0, u_start=0.0)
        difference.append(exact_ray.y - paraxial_ray.y)
    assert np.isclose(difference[0] / difference[1], 8, rtol=0.02)
    assert np.isclose(difference[1] / difference[2], 8, rtol=0.02)


def test_default_ray_is_aimed_at_the_origin():
    """Without a direction, both traces start toward z=0 on the axis."""
    flat = [surface.Spherical(1.0, 1.0, np.inf, vertex=-50.0)]
    assert np.isclose(trace_exact(-100.0, 10.0, flat, z_plane=0.0).y, 0)
    assert np.isclose(trace_paraxial(-100.0, 10.0, flat, z_plane=0.0).y, 0)


@pytest.mark.parametrize("R1, R2, z_object", [(100, -100, -300.0), (60, -300, -1e5), (-100, 100, -300.0)])
def test_astigmatic_foci(R1, R2, z_object):
    """Rays close to the chief ray through the center of a thin lens meet at the predicted foci."""
    lens = thin.Lens(1.5, R1, R2)
    y_object = -0.02 * z_object
    surfaces = [surface.Spherical(1.0, 1.5, R1), surface.Spherical(1.5, 1.0, R2, vertex=1e-7)]

    def trace(x, y):
        """Trace from the object to a point on the lens."""
        direction = np.array([x, y - y_object, -z_object])
        r = ray.Exact((0.0, y_object, z_object), direction / np.linalg.norm(direction))
        for s in surfaces:
            r.move_and_bend(s, 0, draw=False)
        return r

    side, top, bottom = trace(1e-3, 0), trace(0, 1e-3), trace(0, -1e-3)
    sagittal = side.z - side.x * side.w / side.u
    slopes = top.v / top.w, bottom.v / bottom.w
    tangential = ((bottom.y - slopes[1] * bottom.z) - (top.y - slopes[0] * top.z)) / (slopes[0] - slopes[1])

    z_image = lens.image_distance(z_object)
    H = lens.transverse_magnification(z_object) * y_object
    assert np.isclose(tangential - z_image, lens.tangential_curvature(z_object, 5.0, H), rtol=0.01)
    for h_lens in (5.0, 10.0):
        middle = lens.astigmatic_blur_location(z_object, h_lens, H)
        assert np.isclose((sagittal + tangential) / 2 - z_image, middle - z_image, rtol=0.01)


@pytest.mark.parametrize("t", [0.1, 5.0])
@pytest.mark.parametrize("z_object", [-50.0, 150.0])
def test_thick_aplanatic_lens(z_object, t):
    """Every ray from an aplanatic lens meets the axis at the paraxial image."""
    lens = thick.Aplanatic(f=100.0, z_object=z_object, t=t)
    z_image = lens.image_distance(z_object)
    for y in (1.0, 5.0, 10.0):
        direction = np.array([0.0, np.sign(-z_object) * y, abs(z_object)])
        direction /= np.linalg.norm(direction)
        start = np.array([0.0, 0.0, z_object]) + (-20.0 - z_object) / direction[2] * direction
        r = ray.Exact(start, direction)
        r.move_and_bend(lens.front_surface(), 0, draw=False)
        r.move_and_bend(lens.back_surface(), 0, draw=False)
        assert np.isclose(r.z - r.y * r.w / r.v, z_image)


@pytest.mark.parametrize("name", ["ComaFree", "MinSpherical"])
@pytest.mark.parametrize("z_object", [-300.0, -1000.0])
def test_thick_designs_have_requested_focal_length(name, z_object):
    """The thickness changes the back face, and not the focal length."""
    lens = getattr(thick, name)(n_lens=1.5, f=100.0, t=5.0, z_object=z_object)
    assert np.isclose(lens.EFL(), 100.0)
    very_thin = getattr(thick, name)(n_lens=1.5, f=100.0, t=1e-6, z_object=z_object)
    ideal = getattr(thin, name)(n_lens=1.5, f=100.0, z_object=z_object)
    np.testing.assert_allclose([very_thin.R1, very_thin.R2], [ideal.R1, ideal.R2], rtol=1e-5)


def test_flat_back_face():
    """The front face alone can give the focal length."""
    assert np.isinf(thick.back_radius(1.5, 100.0, 50.0, 5.0))
