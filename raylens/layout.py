"""
Paraxial layout, tracing, and visualization helpers for optical systems.

This module provides utilities to model ray layout through one or more
spherical interfaces using paraxial (small-angle) approximations. It
combines:

1. Array-based helpers (`yu_raytrace`, `aberrations`) for sequential surface
   calculations.
2. Plot-oriented classes (`Optical`, `Spherical`, `Thin`) for drawing
   intuitive ray diagrams with `matplotlib`.

The layout classes build on `raylens.ray.Paraxial` and reuse surface/lens
objects from other `raylens` modules, so you can move between numerical
analysis and visual inspection with the same models.

API positioning:
    - For shared paraxial/exact surface-by-surface tracing, prefer
      `raylens.sequential.SequentialSystem` and
      `raylens.trace_paraxial(...)` / `raylens.trace_exact(...)`.
    - For typed boundary inputs and unit conversion, prefer
      `raylens.paraxial.api`.
    - Keep using this module for plotting/layout workflows and low-level
      paraxial array helpers.

Conventions:
    - `z` is the optical-axis coordinate (positive to the right in plots).
    - `y` is height above the optical axis.
    - `u` is paraxial ray angle in radians.
    - Sign conventions for refracting surfaces follow
      `raylens.surface.Spherical`.
    - Lengths are in mm.

Examples:
    Trace and draw rays through one spherical refracting surface::

        from raylens import layout, surface

        s = surface.Spherical(n_before=1.0, n_after=1.5, R=100.0, vertex=0.0)
        system = layout.Spherical(s)
        system.draw_system(z_start=-200.0, y_start=15.0, z_final=220.0, rays=True)

    Draw object and image rays for a thin lens model::

        from raylens import layout, thin

        lens = thin.Simple(f=75.0, vertex=0.0)
        system = layout.Thin(lens)
        system.draw_object_image(z_object=-250.0, y_object=20.0, rays=True, virtual=True)

    Compute third-order aberrations from an axial ray and a chief ray::

        import numpy as np
        from raylens import layout

        # object, front of the lens, back of the lens, and image
        n = np.array([1, 1.5168, 1, 1])
        R = np.array([np.inf, 51.5, -51.5, np.inf])
        d = np.array([200, 6, 65.9, 0])

        # the object is 20 mm high, and the chief ray goes through the middle of the lens
        y_axial, u_axial = layout.yu_raytrace(n, R, d, y_start=0, u_start=0.05)
        y_chief, u_chief = layout.yu_raytrace(n, R, d, y_start=-20, u_start=0.1)
        smith = layout.aberrations(n, R, y_axial, u_axial, y_chief, u_chief)
        seidel = layout.aberrations(n, R, y_axial, u_axial, y_chief, u_chief, seidel=True)
"""

import matplotlib.pyplot as plt
import numpy as np
from raylens import ray, surface


def arrays_of_same_length(*args):
    """Check if all arguments are numpy arrays.

    Args:
        *args (Any): Additional positional arguments forwarded internally.
    """
    # Backward-compatible support for a single iterable argument.
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = tuple(args[0])

    if all(isinstance(arg, np.ndarray) for arg in args):
        first_length = len(args[0])
        return all(len(arg) == first_length for arg in args)
    return False


def yu_raytrace(n, R, d, y_start, u_start):
    """
    Paraxial height angle of ray exiting each spherical surface.

    Args:
        n: array of refractive indices of transmitted medium
        R: array of radius of curvatures of surfaces [mm]
        d: array of distances to next surface        [mm]
        y_start: axial ray height at first surface   [mm]
        u_start: axial ray angle at first surface    [radians]

    Returns:
        y, u: arrays with height and angle for each surface  [mm, radians]
    """
    if not arrays_of_same_length(n, R, d):
        raise ValueError("n, R, and d must be arrays with the same length")

    u = np.zeros_like(R)
    y = np.zeros_like(R)

    # set up the object point
    u[0] = u_start
    y[0] = y_start

    # just move to the first surface from the object surface
    y[1] = y[0] + u[0] * d[0]
    u[1] = u[0]

    for i in range(1, len(R) - 1):
        s = surface.Spherical(n[i - 1], n[i], R[i])
        y[i + 1], u[i + 1] = s.refract_and_move(y[i], u[i], d[i])

    return y, u


def aberrations(n, R, y_axial, u_axial, y_chief, u_chief, seidel=False):
    """
    Aberrations of ray exiting a y-u optical system.

    Args:
        n:         refractive index of transmitted medium
        R:         radius of curvature of surface          [mm]
        y_axial:   axial ray height at surface             [mm]
        u_axial:   axial ray angle at surface              [radians]
        y_chief:   chief ray height at surface             [mm]
        u_chief:   chief ray angle at surface              [radians]
        seidel: False => smith abberations, True => Seidel abberations

    Returns:
        Smith (or Seidel) aberrations [tsc,cc,tac,tpc,dc]              [mm]
    """
    if not arrays_of_same_length(n, R, y_axial, u_axial, y_chief, u_chief):
        raise ValueError("n, R, y_axial, u_axial, y_chief, and u_chief must be arrays with the same length")

    tsc = 0
    cc = 0
    tac = 0
    tpc = 0
    dc = 0
    inv = n[0] * (y_chief[1] * u_axial[1] - y_axial[1] * u_chief[1])

    for i in range(1, len(n) - 1):
        c = 1 / R[i]
        n_i = n[i - 1]
        n_t = n[i]

        i_axial = c * y_axial[i] + u_axial[i]
        i_chief = c * y_chief[i] + u_chief[i]

        factor = n_i * (n_t - n_i) / (2 * n_t * inv)
        B_axial = factor * y_axial[i] * (u_axial[i + 1] + i_axial)
        B_chief = factor * y_chief[i] * (u_chief[i + 1] + i_chief)

        tsc += B_axial * i_axial**2
        cc += B_axial * i_axial * i_chief
        tac += B_axial * i_chief**2
        tpc += -(n_i - n_t) * c * inv / (2 * n_i * n_t)
        dc += B_chief * i_axial * i_chief + 0.5 * (u_chief[i + 1] ** 2 - u_chief[i] ** 2)

    a = np.array([tsc, cc, tac, tpc, dc]) * y_chief[-1]
    if seidel:
        return -2 * n[-1] * u_axial[-1] * a
    return a


def _finite(*positions):
    """Return the positions that are not at infinity."""
    return [z for z in positions if np.isfinite(z)]


def _last_plane(vertex, *positions):
    """Return the plane behind the vertex where rays from the first position end."""
    z_final = max(_finite(*positions))
    return z_final if z_final > vertex else 2 * vertex - positions[0]


class Optical:
    """Base interface for paraxial layout models used for ray diagrams.

    `Optical` provides shared plotting/tracing behavior for concrete layout
    classes such as :class:`Spherical` and :class:`Thin`.

    Subclasses typically override:
        - :meth:`trace` to model how rays interact with an optical element.
        - :meth:`starting_axial_angle` and :meth:`starting_chief_angle` to
          define the three canonical rays drawn by :meth:`draw_system`.

    Coordinates and units:
        - `z`: optical-axis position (positive to the right).
        - `y`: height above optical axis.
        - `u`: paraxial angle in radians.
        - Lengths are in mm.

    Attributes:
        axis: Matplotlib axis used for drawing after :meth:`draw_system`.
    """

    def __init__(self):
        """Initialize shared layout state.

        This base class does not create optical elements. It only initializes
        plotting state used by drawing helpers.
        """
        self.axis = None

    def trace(self, z_start, y_start, u_start, z_final, draw=True, **kwargs):
        """
        Trace a paraxial ray through a system.

        Args:
             z_start:  starting position relative to lens      [mm]
             y_start:  starting height above optical axis      [mm]
             u_start:  starting angle                          [radians]
             z_final:  final position on optical axis          [mm]
             draw: boolean if ray should be drawn
             **kwargs: extra drawing arguments
        """
        r = ray.Paraxial(z_start, y_start, u_start)
        r.move(z_final - z_start, draw=draw, **kwargs)

    def starting_axial_angle(self, _z_start):
        """
        Return the starting axial angle of 10°.

        Args:
             z_start:  starting position relative to lens      [mm]
        """
        return np.radians(10)

    def starting_chief_angle(self, z_start, y_start):
        """
        Return the starting chief angle.

        Args:
             z_start:  starting position relative to lens      [mm]
             y_start:  starting height above optical axis      [mm]
        """
        return -y_start / z_start

    def draw_system(self, z_start, y_start, z_final, rays=True, marginal=False):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
             z_start:  starting position relative to lens      [mm]
             y_start:  starting height above optical axis      [mm]
             z_final:  final position      [mm]
             rays:      include rays in drawing
             marginal:  include dotted marginal rays
        """
        _, self.axis = plt.subplots()

        if rays:
            # axial ray
            u_start = self.starting_axial_angle(z_start)
            self.trace(z_start, 0, u_start, z_final, color="green")

            # horizontal ray
            u_start = 0
            self.trace(z_start, y_start, u_start, z_final, color="blue")

            # principal ray
            u_start = self.starting_chief_angle(z_start, y_start)
            self.trace(z_start, y_start, u_start, z_final, color="red")

        if marginal:
            # both edges of the light from the point of the object on the axis
            u_start = self.starting_axial_angle(z_start)
            for u in (-u_start, u_start):
                self.trace(z_start, 0, u, z_final, color="green", linestyle=":")

        plt.axhline(0, color="black", linestyle="-.")
        plt.xlabel("Position along Optical Axis [mm]")
        plt.ylabel("Height above Optical Axis [mm]")


class Spherical(Optical):
    """Paraxial layout model for a single refracting spherical surface.

    The object wraps a :class:`raylens.surface.Spherical` instance and traces
    rays by propagating to the surface vertex, refracting once, and then
    propagating to the requested final plane.

    This is useful for first-order inspection of one interface, including
    visualization of front/back focal points.

    Args:
        spherical (surface.Spherical): Surface model containing refractive
            indices, curvature radius, and vertex position.

    Attributes:
        surface (surface.Spherical): Wrapped surface used for all tracing and
            drawing operations.
    """

    def __init__(self, spherical):
        """Initialize a single surface system.

        Args:
            spherical (surface.Spherical): Spherical surface model used by the layout object.
        """
        self.surface = spherical
        super().__init__()

    def trace(self, z_start, y_start, u_start, z_final, draw=True, **kwargs):
        """Trace a ray through a single spherical surface.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
            u_start (float): Starting paraxial ray angle.
            z_final (float): Final axial position for drawing/tracing.
            draw (bool): If True, draw the operation in the current plot.
            **kwargs (Any): Additional keyword arguments forwarded internally.
        """
        r = ray.Paraxial(z_start, y_start, u_start)
        v = self.surface.vertex
        r.move(v - z_start, draw=draw, **kwargs)
        r.bend(self.surface)
        if not np.isclose(z_final, v):
            r.move(z_final - v, draw=draw, **kwargs)

    def starting_axial_angle(self, z_start):
        """Return the starting axial angle.

        Args:
            z_start (float): Starting axial position.
        """
        if hasattr(self.surface, "semi_diameter"):
            y_edge = self.surface.semi_diameter()
        elif hasattr(self.surface, "D"):
            y_edge = abs(self.surface.D) / 2
        else:
            y_edge = abs(self.surface.R) / 2
        return -y_edge / (self.surface.vertex - z_start)

    def starting_chief_angle(self, z_start, y_start):
        """Return the starting chief angle.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
        """
        return y_start / (self.surface.vertex - z_start)

    def draw_system(self, z_start, y_start, z_final, rays=True, marginal=False):
        """
        Draw paraxial rays from a starting point through a spherical surface.

        Args:
             z_start:  starting position relative to lens      [mm]
             y_start:  starting height above optical axis      [mm]
             z_final:  final position      [mm]
             rays:      include rays in drawing
             marginal:  include dotted marginal rays
        """
        super().draw_system(z_start, y_start, z_final, rays=rays, marginal=marginal)

        plt.title("$n_i$=%.4f, $n_t$=%.4f, R=%.0fmm" % (self.surface.n_i, self.surface.n_t, self.surface.R))

        self.surface.draw()

        # plot focal points
        bfl = self.surface.BFL() + self.surface.vertex
        ffl = self.surface.FFL() + self.surface.vertex
        plt.plot([ffl, bfl], [0, 0], "o", color="black", markersize=6)

    def draw_object_image(self, z_object, y_object, rays=True, virtual=True, marginal=False):
        """Draw object and image layout for a single spherical surface.

        Args:
            z_object (float): Object distance referenced from the surface vertex.
            y_object (float): Object height.
            rays (bool): If True, draw principal paraxial rays.
            virtual (bool): If True, include dotted back-projections for
                virtual images.
            marginal (bool): If True, include dotted marginal rays.
        """
        v = self.surface.vertex
        z_image_rel = self.surface.image_distance(z_object)
        z_image = z_image_rel + v
        y_image = self.surface.transverse_magnification(z_object) * y_object

        bfl = self.surface.BFL() + v
        ffl = self.surface.FFL() + v

        z_start = z_object + v
        is_mirror = bool(getattr(self.surface, "is_mirror", False))
        is_virtual = z_image < v

        if is_mirror:
            # Mirrors form real images on the same side as the object and
            # virtual images on the opposite side.
            is_virtual = np.isfinite(z_image) and z_object * z_image_rel < 0

            if is_virtual:
                # For virtual mirror images, keep solid rays to the mirror
                # and use dashed extensions through the mirror to the image.
                z_final = v
            else:
                # Draw reflected rays on the object side of the surface.
                if z_start <= v:
                    z_final = min(_finite(z_start, z_image, bfl, ffl))
                else:
                    z_final = max(_finite(z_start, z_image, bfl, ffl))
        else:
            z_final = _last_plane(v, z_start, z_image, bfl, ffl)

        self.draw_system(z_start, y_object, z_final, rays=False, marginal=marginal)

        if rays:
            if not is_mirror:
                # axial ray from object base
                u_start = self.starting_axial_angle(z_start)
                self.trace(z_start, 0, u_start, z_final, color="green")

            # horizontal ray from object tip
            self.trace(z_start, y_object, 0, z_final, color="blue")

            # principal ray from object tip
            u_start = self.starting_chief_angle(z_start, y_object)
            self.trace(z_start, y_object, u_start, z_final, color="red")

        if rays and virtual and is_virtual:
            if is_mirror:
                # Dashed extensions through the mirror locate the virtual image.
                plt.plot([v, z_image], [y_object, y_image], color="blue", linestyle=":")
                plt.plot([v, z_image], [0, y_image], color="red", linestyle=":")
            else:
                # axial ray back-projection
                u_start = self.starting_axial_angle(z_start)
                y_surface = u_start * z_object
                plt.plot([v, z_image], [y_surface, 0], color="green", linestyle=":")

                # horizontal ray back-projection
                if bfl > v:
                    plt.plot([v, z_image], [y_object, y_image], color="blue", linestyle=":")
                else:  # negative power surface
                    plt.plot([v, bfl], [y_object, 0], color="blue", linestyle=":")

                # principal ray back-projection
                if z_image < z_start:
                    plt.plot([z_start, z_image], [y_object, y_image], color="red", linestyle=":")


class Thin(Optical):
    """Paraxial layout model for a lens with an optional aperture stop.

    Rays are traced in first order by propagating to the front lens vertex,
    applying paraxial refraction at front and back surfaces, and propagating
    to a user-selected final plane.

    If `stop` is provided, chief/marginal launch angles are computed from the
    stop location when appropriate; otherwise the lens is treated as the stop.

    Expected lens interface:
        `vertex`, `t`, `D`, `power()`, `front_surface()`, `back_surface()`,
        `EFL()`, `FFL()`, `BFL()`, `image_distance()`, and
        `transverse_magnification()`.

    Args:
        lens: Lens-like object with the interface above.
        stop: Optional stop-like object with `vertex`, `D`, and `draw()`.
    """

    def __init__(self, lens, stop=None):
        """Build a thin-lens layout wrapper.

        Args:
            lens: Lens model used for paraxial tracing and drawing.
            stop: Optional aperture stop object; if omitted, lens diameter is
                used to determine marginal/chief launch conditions.
        """
        self.lens = lens
        self.stop = stop
        super().__init__()

    def trace(self, z_start, y_start, u_start, z_final, draw=True, **kwargs):
        """
        Trace paraxial rays from a starting point through lens to a final plane.

        Propagate rays through a lens using the paraxial approximation but
        and assuming that any bending takes place in a plane containing the
        lens vertex.

        Args:
             z_start:   starting position on optical axis   [mm]
             y_start:   starting height above optical axis  [mm]
             u_start:   starting angle                      [radians]
             z_final:   ending position on the optical axis [mm]
             draw: True to show ray trace
             **kwargs: extra drawing arguments

        Returns:
            the ray at the final plane
        """
        z_lens = self.lens.vertex
        r = ray.Paraxial(z_start, y_start, u_start)
        r.move(z_lens - z_start, draw=draw, **kwargs)
        r.bend(self.lens.front_surface())
        r.move(self.lens.t, draw=draw, **kwargs)
        r.bend(self.lens.back_surface())
        r.move(z_final - z_lens - self.lens.t, draw=draw, **kwargs)
        return r

    def start_angle(self, z_start, y_start, z_final, y_final):
        """Return starting angle to reach final point after lens.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
            z_final (float): Final axial position for drawing/tracing.
            y_final (float): Final ray height target.
        """
        # the final height is linear in the starting angle
        y0 = self.trace(z_start, y_start, 0, z_final, draw=False).y
        y1 = self.trace(z_start, y_start, 1, z_final, draw=False).y
        return (y_final - y0) / (y1 - y0)

    def starting_axial_angle(self, z_start):
        """Return the starting axial angle.

        Args:
            z_start (float): Starting axial position.
        """
        y_start = 0
        y_lens = self.lens.D / 2
        z_lens = self.lens.vertex

        # marginal angle when lens is the stop
        u_start = -y_lens / (z_lens - z_start)

        if self.stop:
            y_stop = self.stop.D / 2
            z_stop = self.stop.vertex
            if z_start < z_stop < z_lens:
                u_start = -y_stop / (z_stop - z_start)
            if z_lens < z_stop:
                u_start = self.start_angle(z_start, y_start, z_stop, y_stop)
        return u_start

    def starting_chief_angle(self, z_start, y_start):
        """Return the starting chief angle.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
        """
        z_lens = self.lens.vertex

        # chief angle when lens is the stop
        u_start = y_start / (z_lens - z_start)

        if self.stop:
            z_stop = self.stop.vertex
            if z_start < z_stop < z_lens:
                u_start = y_start / (z_stop - z_start)
            if z_lens < z_stop:
                # Chief ray must pass through stop center (y=0), not edge.
                u_start = self.start_angle(z_start, y_start, z_stop, 0)
        return u_start

    def draw_system(self, z_start, y_start, z_final, rays=True, marginal=False):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
             z_start:   starting position on optical axis   [mm]
             y_start:   starting height above optical axis  [mm]
             z_final:   ending position on the optical axis [mm]
             rays:      include rays in drawing
             marginal:  include dotted marginal rays
        """
        super().draw_system(z_start, y_start, z_final, rays=rays, marginal=marginal)

        f = self.lens.EFL()
        plt.title("f=%.0fmm" % f)

        self.lens.draw(self.axis)

        # plot focal point
        plt.plot([self.lens.vertex + self.lens.t + self.lens.BFL()], [0], "o", color="black", markersize=6)

        #        obj = surface.Object(z_start, y_start)
        #        obj.draw()

        if self.stop:
            self.stop.draw()

    def draw_object_image(self, z_object, y_object, rays=True, virtual=True, marginal=False):
        """Draw object and image.

        Args:
            z_object (float): Object distance referenced from the first vertex.
            y_object (float): Object height.
            rays (int): Number of rays to draw for system visualizations.
            virtual (bool): If True, include virtual rays/images in drawings.
            marginal (bool): If True, include dotted marginal rays.
        """
        v = self.lens.vertex
        z_image = self.lens.image_distance(z_object) + v
        y_image = self.lens.transverse_magnification(z_object) * y_object

        bfl = self.lens.BFL() + v + self.lens.t
        ffl = self.lens.FFL() + v

        z_start = z_object + v
        z_final = _last_plane(v, z_start, z_image, bfl, ffl)
        self.draw_system(z_start, y_object, z_final, rays=rays, marginal=marginal)

        if rays and virtual and z_image < v:
            # axial ray
            u_start = self.starting_axial_angle(z_start)
            y_lens = u_start * z_object
            plt.plot([v, z_image], [y_lens, 0], color="green", linestyle=":")

            # horizontal ray
            if bfl > v:
                plt.plot([v, z_image], [y_object, y_image], color="blue", linestyle=":")
            else:  # negative lens
                plt.plot([v, bfl], [y_object, 0], color="blue", linestyle=":")

            # principal ray
            if z_image < z_start:
                plt.plot([z_start, z_image], [y_object, y_image], color="red", linestyle=":")
