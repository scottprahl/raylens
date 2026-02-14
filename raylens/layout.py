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

Conventions:
    - `z` is the optical-axis coordinate (positive to the right in plots).
    - `y` is height above the optical axis.
    - `u` is paraxial ray angle in radians.
    - Sign conventions for refracting surfaces follow
      `raylens.surface.Spherical`.
    - Inputs to a calculation should use one consistent length unit.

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

    Compute third-order aberration terms from precomputed axial/chief rays::

        # y_axial, u_axial, y_chief, and u_chief are matching arrays evaluated
        # at each surface in the system.
        smith = layout.aberrations(n, R, y_axial, u_axial, y_chief, u_chief)
        seidel = layout.aberrations(n, R, y_axial, u_axial, y_chief, u_chief, seidel=True)
"""

import numpy as np
import matplotlib.pyplot as plt
from raylens import ray, surface


def arrays_of_same_length(*args):
    """Check if all arguments are numpy arrays.

    Args:
        *args (Any): Additional positional arguments forwarded internally.
    """
    if all(isinstance(arg, np.ndarray) for arg in args):
        first_length = len(args[0])
        return all(len(arg) == first_length for arg in args)
    return False


def yu_raytrace(n, R, d, y_start, u_start):
    """
    Paraxial height angle of ray exiting each spherical surface.

    Args:
        n: array of refractive indices of transmitted medium
        R: array of radius of curvatures of surfaces [m]
        d: array of distances to next surface        [m]
        y_start: axial ray height at first surface   [m]
        u_start: axial ray angle at first surface    [radians]

    Returns:
        y, u: arrays with height and angle for each surface  [m, radians]
    """
    if not arrays_of_same_length([n, R, d]):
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
        R:         radius of curvature of surface          [m]
        y_axial:   axial ray height at surface             [m]
        u_axial:   axial ray angle at surface              [radians]
        y_chief:   chief ray height at surface             [m]
        u_chief:   chief ray angle at surface              [radians]
        seidel: False => smith abberations, True => Seidel abberations

    Returns:
        Smith (or Seidel) aberrations [tsc,cc,tac,tpc,dc]              [m]
    """
    if not arrays_of_same_length([n, R, y_axial, u_axial, y_chief, u_chief]):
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


class Optical:
    """Base class for surface, thin, thick, and multi-surface layouts."""

    def __init__(self):
        """Create a thin lens with focal length f."""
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
        return y_start / z_start

    def draw_system(self, z_start, y_start, z_final, rays=True):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
             z_start:  starting position relative to lens      [mm]
             y_start:  starting height above optical axis      [mm]
             z_final:  final position      [mm]
             rays:      include rays in drawing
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

        plt.axhline(0, color="black", linestyle="-.")
        plt.xlabel("Position along Optical Axis [mm]")
        plt.ylabel("Height above Optical Axis [mm]")


class Spherical(Optical):
    """Create an optical system with one spherical surface."""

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
        print("doing spherical trace")
        r = ray.Paraxial(z_start, y_start, u_start)
        v = self.surface.vertex
        r.move(v - z_start, draw=draw, **kwargs)
        r.bend(self.surface)
        r.move(z_final - v, draw=draw, **kwargs)

    def starting_axial_angle(self, z_start):
        """Return the starting axial angle.

        Args:
            z_start (float): Starting axial position.
        """
        return -(self.surface.R / 2) / (self.surface.vertex - z_start)

    def starting_chief_angle(self, z_start, y_start):
        """Return the starting chief angle.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
        """
        return y_start / (self.surface.vertex - z_start)

    def draw_system(self, z_start, y_start, z_final, rays=True):
        """
        Draw paraxial rays from a starting point through a spherical surface.

        Args:
             z_start:  starting position relative to lens      [mm]
             y_start:  starting height above optical axis      [mm]
             z_final:  final position      [mm]
             rays:      include rays in drawing
        """
        super().draw_system(z_start, y_start, z_final, rays=rays)

        plt.title("$n_i$=%.4f, $n_t$=%.4f, R=%.0fmm" % (self.surface.n_i, self.surface.n_t, self.surface.R))

        self.surface.draw()

        # plot focal points
        bfl = self.surface.BFL() + self.surface.vertex
        ffl = self.surface.FFL() + self.surface.vertex
        plt.plot([ffl, bfl], [0, 0], "o", color="black", markersize=6)


class Thin(Optical):
    """Create a new thin lens system."""

    def __init__(self, lens, stop=None):
        """
        Create a thin lens with focal length f.

        Args:
            lens:     thin lens object
            stop:  boolean if there is a stop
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

        If more than one ray is traced, then the returned heights are a 2D
        array with each row corresponding to a different ray.

        Args:
             z_start:   starting position on optical axis   [mm]
             y_start:   starting height above optical axis  [mm]
             u_start:   starting angle                      [mm]
             z_final:   ending position on the optical axis [mm]
             draw: True to show ray trace
             **kwargs: extra drawing arguments

        Returns:
            z, y
        """
        print("doing lens trace")
        z_lens = self.lens.vertex
        r = ray.Paraxial(z_start, y_start, u_start)
        r.move(z_lens - z_start, draw=draw, **kwargs)
        r.bend(self.lens.front_surface())
        r.move(self.lens.t, draw=draw, **kwargs)
        r.bend(self.lens.back_surface())
        r.move(z_final - z_lens - self.lens.t, draw=draw, **kwargs)

    def start_angle(self, z_start, y_start, z_final, y_final):
        """Return starting angle to reach final point after lens.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
            z_final (float): Final axial position for drawing/tracing.
            y_final (float): Final ray height target.
        """
        ds = self.lens.vertex - z_start
        df = z_final - self.lens.vertex
        phi = self.lens.power()
        u_start = (y_final - y_start + df * y_start * phi) / (ds + df - df * ds * phi)
        return u_start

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
                u_start = y_stop / (z_stop - z_start)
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
            y_stop = self.stop.D / 2
            z_stop = self.stop.vertex
            if z_start < z_stop < z_lens:
                u_start = -y_start / (z_stop - z_start)
            if z_lens < z_stop:
                u_start = self.start_angle(z_start, y_start, z_stop, y_stop)
        return u_start

    def draw_system(self, z_start, y_start, z_final, rays=True):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
             z_start:   starting position on optical axis   [mm]
             y_start:   starting height above optical axis  [mm]
             z_final:   ending position on the optical axis [mm]
             rays:      include rays in drawing
        """
        super().draw_system(z_start, y_start, z_final, rays=rays)

        f = self.lens.EFL()
        plt.title("f=%.0fmm" % f)

        self.lens.draw(self.axis)

        # plot focal point
        plt.plot([f + self.lens.vertex], [0], "o", color="black", markersize=6)

        #        obj = surface.Object(z_start, y_start)
        #        obj.draw()

        if self.stop:
            self.stop.draw()

    def draw_object_image(self, z_object, y_object, rays=True, virtual=True):
        """Draw object and image.

        Args:
            z_object (float): Object distance referenced from the first vertex.
            y_object (float): Object height.
            rays (int): Number of rays to draw for system visualizations.
            virtual (bool): If True, include virtual rays/images in drawings.
        """
        v = self.lens.vertex
        z_image = self.lens.image_distance(z_object) + v
        y_image = self.lens.transverse_magnification(z_object) * y_object

        bfl = self.lens.BFL() + v
        ffl = self.lens.FFL() + v

        z_start = z_object + v
        z_final = max([z_object, z_image, bfl, ffl])
        self.draw_system(z_start, y_object, z_final, rays=rays)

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
            if z_image < z_object:
                plt.plot([z_object, z_image], [y_object, y_image], color="red", linestyle=":")
