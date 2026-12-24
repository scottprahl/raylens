"""Third-order aberrations of lenses, pairs of lenses, and mirrors."""

# the lens classes supply the surfaces and the first-order properties
# pylint: disable=no-member

import matplotlib.pyplot as plt
import numpy as np

from raylens._paraxial_math import divide
from raylens.ray import Exact


class ThirdOrder:
    """
    Aberrations and blurs of a lens, as a sum over all of its surfaces.

    The lens needs `vertex`, `n_before`, `n_after`, and `image_distance()`.
    A single lens also needs `n_lens`, `abbe`, `front_surface()`, and
    `back_surface()`.  Anything else has its own `_surfaces()` and
    `_dispersions()`.

    Distances and the height `h_lens` of the ray are measured at the front
    vertex, and the stop is there unless its position is given.  For a ray
    that is bent before it gets there, `h_lens` is where the ray would have
    crossed the plane of the front vertex without the lens.
    """

    # thin lenses have no room for the curved surfaces that bend exact rays
    _has_exact_rays = True

    def _surfaces(self):
        """Return all surfaces in the order in which light reaches them."""
        return [self.front_surface(), self.back_surface()]

    def _dispersions(self):
        """
        Return the dispersion divided by the index, in front of, between, and behind the surfaces.

        Only the lens is dispersive.  Its index changes by (n_lens-1)/abbe
        between the F and C lines.
        """
        return [0, (self.n_lens - 1) / self.abbe / self.n_lens, 0]

    def _finite_image(self, z_object):
        """Return the image distance, or raise an error if it is infinite."""
        z_image = self.image_distance(z_object)
        if np.ndim(z_image) == 0 and np.isinf(z_image):
            raise ValueError("Transverse aberrations are not defined for an image at infinity")
        return z_image

    def _rays(self, z_object):
        """
        Trace an axial and a chief ray through all surfaces.

        The axial ray has a height of 1 at the front vertex.  The chief ray
        passes through the front vertex and has a height of 1 in the image.

        Args:
            z_object:  object distance from vertex           [mm]

        Returns:
            y_axial, u_axial, y_chief, u_chief
            with heights at all surfaces, and slopes in front of, between, and behind them
        """
        if np.ndim(z_object) == 0 and z_object == 0:
            raise ValueError("Aberrations need an axial ray with a height at the front vertex, so z_object cannot be 0")

        surfaces = self._surfaces()

        def trace(y, u):
            """Return the heights and slopes of a ray."""
            heights, slopes = [y], [u, surfaces[0].refract(y, u)]
            for before, after in zip(surfaces, surfaces[1:]):
                heights.append(heights[-1] + slopes[-1] * (after.vertex - before.vertex))
                slopes.append(after.refract(heights[-1], slopes[-1]))
            return np.array(heights), np.array(slopes)

        zero, one = np.zeros(np.shape(z_object)), np.ones(np.shape(z_object))
        y_axial, u_axial = trace(one, -1 / z_object)
        y_chief, u_chief = trace(zero, one)
        y_image = y_chief[-1] + u_chief[-1] * (self._finite_image(z_object) + self.vertex - surfaces[-1].vertex)
        return y_axial, u_axial, y_chief / y_image, u_chief / y_image

    def u_k_prime(self, z_object, h_lens):
        """
        Return the final slope of the axial ray [radians].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return h_lens * self._rays(z_object)[1][-1]

    def _unit_aberrations(self, z_object):
        """Return the sum of the aberrations of all surfaces, for h_lens=1 and H=1."""
        y_a, u_a, y_c, u_c = self._rays(z_object)
        return sum(s.aberrations(*ray) for s, *ray in zip(self._surfaces(), y_a, u_a, y_c, u_c))

    def _scaled_aberrations(self, z_object, h_lens, H, seidel=False):
        """
        Return the transverse aberrations as a sum over all surfaces [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [mm]
        """
        # the rays have unit heights because h_lens and H may be zero
        total = self._unit_aberrations(z_object)
        factor = self._seidel_factor(z_object, h_lens) if seidel else 1
        powers = (h_lens**3, h_lens**2 * H, h_lens * H**2, h_lens * H**2, H**3)
        return [factor * a * p for a, p in zip(total, powers)]

    def _seidel_factor(self, z_object, h_lens):
        """Return the ratio of Seidel to transverse aberrations."""
        return -2 * self.n_after * self.u_k_prime(z_object, h_lens)

    def TSC(self, z_object, h_lens, seidel=False):
        """
        Return the transverse spherical aberration [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            seidel:    whether to return Seidel coefficients
        """
        return self._scaled_aberrations(z_object, h_lens, 0, seidel)[0]

    def CC(self, z_object, h_lens, H, seidel=False):
        """
        Return the sagittal coma [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        return self._scaled_aberrations(z_object, h_lens, H, seidel)[1]

    def TAC(self, z_object, h_lens, H, seidel=False):
        """
        Return the transverse astigmatism [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        return self._scaled_aberrations(z_object, h_lens, H, seidel)[2]

    def TPC(self, z_object, h_lens, H, seidel=False):
        """
        Return the Petzval curvature [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        return self._scaled_aberrations(z_object, h_lens, H, seidel)[3]

    def DC(self, z_object, h_lens, H, seidel=False):
        """
        Return the distortion [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        return self._scaled_aberrations(z_object, h_lens, H, seidel)[4]

    def SC(self, z_object, h_lens):
        """
        Return the longitudinal spherical aberration [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        tsc = self.TSC(z_object, h_lens)
        sc = tsc / (-self.u_k_prime(z_object, h_lens))
        return sc

    def CC3(self, z_object, h_lens, H):
        """
        Return the tangential coma [mm].

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        return 3 * self.CC(z_object, h_lens, H)

    def AC(self, z_object, h_lens, H):
        """
        Return the longitudinal astigmatism [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        tac = self.TAC(z_object, h_lens, H)
        tc = tac / (-self.u_k_prime(z_object, h_lens))
        return tc

    def PC(self, z_object, h_lens, H):
        """
        Return the longitudinal Petzval [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        tpc = self.TPC(z_object, h_lens, H)
        tc = tpc / (-self.u_k_prime(z_object, h_lens))
        return tc

    def tangential_curvature(self, z_object, h_lens, H):
        """
        Return the tangential curvature [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        ac = self.AC(z_object, h_lens, H)
        pc = self.PC(z_object, h_lens, H)
        z_t = pc + 3 * ac
        return z_t

    def _color(self, z_object):
        """Return the first-order axial and lateral color for rays of unit height."""
        y_a, u_a, y_c, u_c = self._rays(z_object)
        dispersions = self._dispersions()
        axial, lateral = 0, 0
        for i, s in enumerate(self._surfaces()):
            factor = s.n_i * y_a[i] * (dispersions[i + 1] - dispersions[i])
            axial = axial + factor * (y_a[i] / s.R + u_a[i])
            lateral = lateral + factor * (y_c[i] / s.R + u_c[i])
        scale = 1 / (self.n_after * u_a[-1])
        return scale * axial, scale * lateral

    def TAchC(self, z_object, h_lens):
        """
        Return the first-order transverse axial color [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return h_lens * self._color(z_object)[0]

    def LchC(self, z_object, h_lens):
        """
        Return the first-order longitudinal axial color [mm].

        Args:
            z_object:  location of object                    [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return self.TAchC(z_object, h_lens) / (-self.u_k_prime(z_object, h_lens))

    def TchC(self, z_object, _h_lens, H=0, z_stop=0):
        """
        Return the first-order lateral color [mm].

        This is the height of the image for the F line minus that for the C
        line.  It is zero for a thin lens with the stop at the lens, and does
        not depend on the height of the ray.

        Args:
            z_object:  object distance from vertex           [mm]
            _h_lens:   height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            z_stop:    location of stop relative to vertex   [mm]
        """
        axial, lateral = self._color(z_object)
        return H * (lateral + self._stop_shift(z_object, 1, 1, z_stop) * axial)

    def natural_stop(self, z_object):
        """
        Return the natural stop position relative to lens vertex [mm].

        A limiting aperture located at the natural stop location eliminates
        coma.  See Hopkins 1950 page 103.

        The stop may be in front of, inside, or behind the lens.  If the chief
        ray crosses the axis more than once, the first place is returned.  A
        ``ValueError`` is raised if there is no spherical aberration, or if the
        chief ray would only cross the axis when extended backwards.

        Args:
            z_object:  object distance from vertex           [mm]
        """
        # heights do not affect the position of the stop
        tsc = self.TSC(z_object, 1)
        y_a, u_a, y_c, u_c = self._rays(z_object)
        curvature = sum(abs(1 / s.R) for s in self._surfaces())
        if abs(tsc * u_a[-1]) <= 1e-12 * curvature**3:
            raise ValueError("No position of the stop changes the coma of a lens without spherical aberration")

        # the chief ray for which the stop-shift equations give no coma
        Q = -self.CC(z_object, 1, 1) / tsc
        y, u = y_c + Q * y_a, u_c + Q * u_a

        # look for the place where it crosses the axis, in front of, between, and behind the surfaces
        z = np.array([s.vertex - self.vertex for s in self._surfaces()])
        starts, ends = [-np.inf, *z], [*z, np.inf]
        for i, (start, end) in enumerate(zip(starts, ends)):
            k = max(i - 1, 0)
            crossing = z[k] - divide(y[k], u[i])
            if start < crossing < end or np.isfinite(crossing) and crossing in (start, end):
                return crossing
        raise ValueError("No position of the stop eliminates coma, because the chief ray does not cross the axis")

    def spherical_blur_location(self, z_object, h_lens):
        """
        Return the minimum spherical blur location relative to vertex [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        defocus = 0.75 * self.SC(z_object, h_lens)
        return defocus + self.image_distance(z_object)

    def astigmatic_blur_location(self, z_object, h_lens, H):
        """
        Return the minimum astigmatism location relative to vertex [mm].

        This location is halfway between the sagittal focus (PC + AC from the
        paraxial image) and the tangential focus (PC + 3*AC).  It includes the
        field curvature, and does not depend on h_lens.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
        """
        defocus = self.PC(z_object, h_lens, H) + 2 * self.AC(z_object, h_lens, H)
        return defocus + self.image_distance(z_object)

    def _spherical_blur(self, z_object, h_lens):
        """
        Return the minimum spherical blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        tsc = self.TSC(z_object, h_lens)
        blur = abs(tsc / 2)
        return blur

    def _chromatic_blur(self, z_object, h_lens):
        """
        Return the minimum chromatic blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return abs(self.TAchC(z_object, h_lens))

    def _comatic_blur(self, z_object, h_lens, H):
        """
        Return the minimum comatic blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
        """
        return abs(self.CC(z_object, h_lens, H))

    def _astigmatic_blur(self, z_object, h_lens, H):
        """
        Return the minimum astigmatic blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
        """
        return abs(2 * self.TAC(z_object, h_lens, H))

    def blurs(self, z_object, h_lens, H):
        """
        Return a list of blur diameters (all in [mm]).

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]

        Returns:
            [Spherical, Chromatic, Comatic, Astigmatic]
        """
        spy_blur = self._spherical_blur(z_object, h_lens)
        chr_blur = self._chromatic_blur(z_object, h_lens)
        com_blur = self._comatic_blur(z_object, h_lens, H)
        ast_blur = self._astigmatic_blur(z_object, h_lens, H)
        return np.array([spy_blur, chr_blur, com_blur, ast_blur])

    def aberrations(self, z_object, h_lens, H, seidel=False):
        """
        Return the transverse third-order aberrations.

        By default, Smith aberrations are returned, if Seidel
        aberrations [S1,S2,S3,S4,S5] are desired, pass seidel=True.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
            seidel:    whether to return Seidel coefficients

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [mm]
        """
        tsc = self.TSC(z_object, h_lens, seidel=seidel)
        cc = self.CC(z_object, h_lens, H, seidel=seidel)
        tac = self.TAC(z_object, h_lens, H, seidel=seidel)
        tpc = self.TPC(z_object, h_lens, H, seidel=seidel)
        dc = self.DC(z_object, h_lens, H, seidel=seidel)
        return np.array(np.broadcast_arrays(tsc, cc, tac, tpc, dc))

    def _stop_shift(self, z_object, h_lens, H, z_stop):
        """
        Return the change in height of the chief ray, relative to the height of the axial ray.

        This ratio is the same at every surface.  The stop may be in front of,
        inside, or behind the lens.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            z_stop:    location of stop relative to vertex   [mm]
        """
        y_a, u_a, y_c, u_c = self._rays(z_object)
        positions = [s.vertex - self.vertex for s in self._surfaces()]
        # the space with the stop starts at the last surface in front of it
        space = sum(z < z_stop for z in positions)
        surface = max(space - 1, 0)
        z = z_stop - positions[surface]
        # the chief ray must pass through the center of the stop
        return -H * (y_c[surface] + u_c[space] * z) / (h_lens * (y_a[surface] + u_a[space] * z))

    def aberrations_with_stop(self, z_object, h_lens, H, z_stop, seidel=False):
        """
        Return the aberrations based on stop position (all in mm).

        The stop-shift equations are used to determine the appropriate
        aberrations.  This means that the diameter of the stop DOES NOT
        affect the aberrations.  Instead, the stop is implicitly resized
        so that the marginal ray at the lens just touches the edge of the
        stop.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
            z_stop:    location of stop relative to vertex   [mm]
            seidel:    whether to return Seidel coefficients

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [mm]
        """
        S1, S2, S3, S4, S5 = self.aberrations(z_object, h_lens, H, seidel=seidel)
        Q = self._stop_shift(z_object, h_lens, H, z_stop)

        S1_star = S1
        S2_star = S2 + Q * S1
        S3_star = S3 + 2 * Q * S2 + Q**2 * S1
        S4_star = S4
        S5_star = S5 + Q * S4 + 3 * Q * S3 + 3 * Q**2 * S2 + Q**3 * S1

        return np.array([S1_star, S2_star, S3_star, S4_star, S5_star])

    def ray_fan(self, z_object, h_lens, H=0, z_stop=0, exact=False, N=101):
        """
        Return the transverse aberration as a function of the slope of the ray.

        The rays are in the plane of the page, and fill the stop from its
        bottom edge to its top edge.  See Smith, Modern Optical Engineering,
        section 5.8.

        Exact rays go through the paraxial entrance pupil.  This is the stop
        itself, unless the stop is inside or behind the lens.  Rays that miss
        the lens return ``nan``.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of the axial ray at lens       [mm]
            H:         distance to axis in image plane       [mm]
            z_stop:    location of stop relative to vertex   [mm]
            exact:     trace exact rays, instead of using third-order aberrations
            N:         number of rays

        Returns:
            tangent of the angle behind the lens             [-]
            height above the ideal image point               [mm]
        """
        if h_lens <= 0:
            raise ValueError("The height of the ray at the lens must be positive")
        y_a, u_a, y_c, u_c = self._rays(z_object)
        aperture = np.linspace(-1, 1, N)
        axial = h_lens * (aperture + self._stop_shift(z_object, h_lens, H, z_stop))

        if exact:
            if not self._has_exact_rays:
                raise ValueError("Exact rays need a thick lens or a mirror")
            y, slope = axial * y_a[0] + H * y_c[0], axial * u_a[0] + H * u_c[0]
            heights, tan_u = self._exact_fan(y, slope, self.image_distance(z_object))
            return tan_u, heights - H

        tsc, cc, tac, tpc, dc = self.aberrations_with_stop(z_object, h_lens, H, z_stop)
        error = tsc * aperture**3 + 3 * cc * aperture**2 + (3 * tac + tpc) * aperture + dc
        return axial * u_a[-1] + H * u_c[-1], error

    def _exact_fan(self, y, slope, z_plane):
        """Return the heights and slopes in a plane of exact rays that start in the plane of the vertex."""
        with np.errstate(invalid="ignore"):
            rays = Exact((0, y, self.vertex), np.array([0 * y, slope, 1 + 0 * y]) / np.hypot(1, slope))
            for surface in self._surfaces():
                rays.move_and_bend(surface, 0, draw=False)
            rays.move_to_plane(self.vertex + z_plane, draw=False)
        return rays.y, rays.v / rays.w

    def draw_ray_fan(self, z_object, h_lens, H=0, z_stop=0, exact=True):
        """
        Draw the transverse aberration as a function of the slope of the ray.

        The ray through the top of the lens is on the right, which is the
        usual convention.  The vertical line is the chief ray.  The third-order aberration is dashed.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of the axial ray at lens       [mm]
            H:         distance to axis in image plane       [mm]
            z_stop:    location of stop relative to vertex   [mm]
            exact:     also draw exact rays, except for thin lenses
        """
        tan_u, error = self.ray_fan(z_object, h_lens, H, z_stop)
        if exact and self._has_exact_rays:
            plt.plot(*self.ray_fan(z_object, h_lens, H, z_stop, exact=True), color="black", label="exact")
        plt.plot(tan_u, error, color="blue", linestyle="--", label="third-order")
        plt.axhline(0, color="gray", lw=0.5)
        plt.axvline(tan_u[len(tan_u) // 2], color="gray", lw=0.5)
        axis = plt.gca()
        if (tan_u[-1] < tan_u[0]) != axis.xaxis_inverted():
            axis.invert_xaxis()
        plt.xlabel("tan(u') of the ray behind the lens")
        plt.ylabel("transverse aberration (mm)")
        plt.legend()
