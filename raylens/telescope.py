"""
Galilean and Newtonian telescopes for looking at distant objects.

Both have an objective that forms an image at its focal point, and an eyepiece
that turns the light from that image into parallel rays for a relaxed eye:

- `Galilean`: a converging lens and a diverging eyepiece.  It is short, and
  its image is erect, but its field of view is small.
- `Newtonian`: a parabolic mirror and a converging eyepiece.  A small flat
  mirror, the diagonal, sends the light out of the side of the tube.
- `Telescope`: the relations that both of them share.  With two converging
  lenses, it is an astronomical (Keplerian) telescope.

Conventions:
    - Lengths are in mm, and angles are in radians.
    - The magnification is positive for an erect image.
    - Fields of view are full angles, from one edge of the field to the other.

See Smith, Modern Optical Engineering, section 13.1.

Examples:
    Find the properties of a Galilean telescope::

        from raylens import telescope

        scope = telescope.Galilean(f_objective=200.0, f_eyepiece=-50.0, D=30.0)
        print(scope.magnification(), scope.length(), scope.field_of_view(eye_distance=10.0))

    Find the size of the diagonal of a Newtonian telescope::

        scope = telescope.Newtonian(f_objective=750.0, f_eyepiece=25.0, D=150.0)
        print(scope.magnification(), scope.diagonal_width(), scope.obstruction())
        scope.draw(angle=0.005)
"""

import matplotlib.pyplot as plt
import numpy as np

from raylens import mirror, thin

__all__ = ["Telescope", "Galilean", "Newtonian"]


def _reflect(direction, normal):
    """Return the direction of a ray after a mirror."""
    normal = normal / np.linalg.norm(normal)
    return direction - 2 * np.dot(direction, normal) * normal


class Telescope:
    """An objective and an eyepiece that share a focal point."""

    def __init__(self, f_objective, f_eyepiece, D, vertex=0):
        """
        Create a telescope.

        Args:
            f_objective (float): Focal length of the objective, which is positive.
            f_eyepiece (float): Focal length of the eyepiece.
            D (float): Diameter of the objective.
            vertex (float): Position of the objective on the optical axis.
        """
        if f_objective <= 0:
            raise ValueError("The focal length of the objective must be positive")
        if f_eyepiece == 0 or f_eyepiece <= -f_objective:
            raise ValueError("The eyepiece must have a focal length that is shorter than that of the objective")
        if D <= 0:
            raise ValueError("D must be positive")
        self.f_objective = f_objective
        self.f_eyepiece = f_eyepiece
        self.D = D
        self.vertex = vertex

    @classmethod
    def from_length(cls, m, length, D, **kwargs):
        """
        Create a telescope with a given magnification and length.

        Args:
            m (float): Magnification, negative for an inverted image.
            length (float): Distance from the objective to the eyepiece.
            D (float): Diameter of the objective.
            **kwargs: Other arguments of the telescope.
        """
        if 0 <= m <= 1:
            raise ValueError("The magnification must be negative or greater than 1")
        return cls(m * length / (m - 1), length / (1 - m), D, **kwargs)

    def magnification(self):
        """Return the angular magnification [-]."""
        return -self.f_objective / self.f_eyepiece

    def length(self):
        """Return the distance that light on the axis travels from the objective to the eyepiece [mm]."""
        return self.f_objective + self.f_eyepiece

    def exit_pupil_diameter(self):
        """Return the diameter of the beam that leaves the eyepiece [mm]."""
        return self.D / abs(self.magnification())

    def eye_relief(self):
        """
        Return the distance from the eyepiece to the exit pupil [mm].

        The exit pupil is the image of the objective.  An eye placed there
        sees the entire field.  The distance is negative for a Galilean
        telescope, where the exit pupil is inside the telescope.
        """
        return self.f_eyepiece * self.length() / self.f_objective

    def focus_shift(self, z_object):
        """
        Return how far to move the eyepiece away from the objective to focus on a nearby object [mm].

        Args:
            z_object:  object distance from the objective, negative in front of it [mm]
        """
        return -(self.f_objective**2) / (z_object + self.f_objective)

    def trace(self, y, u):
        """
        Trace a paraxial ray through the objective and the eyepiece.

        Args:
            y:  height of the ray at the objective  [mm]
            u:  slope of the ray, positive upwards  [radians]

        Returns:
            height at the eyepiece and slope behind it  [mm, radians]
        """
        u_inside = u - y / self.f_objective
        y_eyepiece = y + u_inside * self.length()
        return y_eyepiece, u_inside - y_eyepiece / self.f_eyepiece

    def _draw_rays(self, points, blocked=False):
        """Draw one ray through a list of points."""
        z, y = np.transpose(points)
        plt.plot(z, y, color="gray" if blocked else "blue", lw=1)

    def draw(self, angle=0, N=5):
        """
        Draw the telescope and parallel rays from a distant object.

        Args:
            angle (float): Angle between the rays and the axis [radians].
            N (int): Number of rays across the objective.
        """
        behind = self.length() / 3
        z_eyepiece = self.vertex + self.length()
        heights = np.linspace(-self.D / 2, self.D / 2, N)
        outer = 0
        for y in heights:
            y_eyepiece, u = self.trace(y, angle)
            outer = max(outer, abs(y_eyepiece))
            points = [
                (self.vertex - behind, y - behind * angle),
                (self.vertex, y),
                (z_eyepiece, y_eyepiece),
                (z_eyepiece + behind, y_eyepiece + behind * u),
            ]
            self._draw_rays(points)

        thin.Simple(self.f_objective, vertex=self.vertex, D=self.D).draw(plt.gca())
        D_eyepiece = min(2.5 * outer, 1.9 * abs(self.f_eyepiece))
        thin.Simple(self.f_eyepiece, vertex=z_eyepiece, D=D_eyepiece).draw(plt.gca())
        plt.axhline(0, color="k", lw=0.5)
        plt.xlabel("z (mm)")
        plt.ylabel("y (mm)")
        plt.title("Magnification %.1f" % self.magnification())


class Galilean(Telescope):
    """
    Galilean telescope, which has a diverging eyepiece and an erect image.

    Light sent through it backwards leaves as a wider beam, so it is also used
    as a beam expander.
    """

    def __init__(self, f_objective, f_eyepiece, D, vertex=0):
        """
        Create a Galilean telescope.

        Args:
            f_objective (float): Focal length of the objective, which is positive.
            f_eyepiece (float): Focal length of the eyepiece, which is negative.
            D (float): Diameter of the objective.
            vertex (float): Position of the objective on the optical axis.
        """
        if f_eyepiece >= 0:
            raise ValueError("The eyepiece of a Galilean telescope has a negative focal length")
        super().__init__(f_objective, f_eyepiece, D, vertex=vertex)

    def field_of_view(self, eye_distance=0):
        """
        Return the full angle that can be seen [radians].

        The pupil of the eye is the aperture stop, and the edge of the
        objective limits the field.  The rays considered here pass through the
        center of the pupil.

        Args:
            eye_distance:  distance from the eyepiece to the pupil of the eye  [mm]
        """
        m = self.magnification()
        return 2 * np.arctan(self.D / 2 / m / (self.length() + m * eye_distance))


class Newtonian(Telescope):
    """
    Newtonian telescope, which has a parabolic mirror and an inverted image.

    Light travels towards +z until the primary mirror reflects it.  The
    diagonal is a flat mirror at 45 degrees that sends the light upwards to
    the eyepiece.
    """

    def __init__(self, f_objective, f_eyepiece, D, offset=None, vertex=0):
        """
        Create a Newtonian telescope.

        Args:
            f_objective (float): Focal length of the primary mirror, which is positive.
            f_eyepiece (float): Focal length of the eyepiece, which is positive.
            D (float): Diameter of the primary mirror.
            offset (float | None): Distance from the axis of the primary mirror
                to its image outside the tube.  When None, it is 3/4 of D.
            vertex (float): Position of the primary mirror on the optical axis.
        """
        if f_eyepiece <= 0:
            raise ValueError("The eyepiece of a Newtonian telescope has a positive focal length")
        super().__init__(f_objective, f_eyepiece, D, vertex=vertex)
        self.offset = 0.75 * D if offset is None else offset
        if not 0 < self.offset < f_objective:
            raise ValueError("The offset must be positive and less than the focal length of the primary mirror")

    def primary(self):
        """Return a spherical mirror with the focal length and the diameter of the primary mirror."""
        return mirror.Spherical(-2 * self.f_objective, vertex=self.vertex, D=self.D)

    def field_of_view(self, field_stop):
        """
        Return the full angle that can be seen [radians].

        Args:
            field_stop:  diameter of the opening in the eyepiece at the image  [mm]
        """
        return 2 * np.arctan(field_stop / 2 / self.f_objective)

    def diagonal_width(self, field=0):
        """
        Return the short axis of the elliptical diagonal [mm].

        This is the smallest diagonal that reflects all of the light from
        every point in the field.  The long axis is larger by sqrt(2).

        Args:
            field:  full angle of the field that gets all of the light  [radians]
        """
        image = 2 * self.f_objective * np.tan(field / 2)
        return image + (self.D - image) * self.offset / self.f_objective

    def obstruction(self, field=0):
        """
        Return the fraction of the light that is blocked by the diagonal [-].

        Args:
            field:  full angle of the field that gets all of the light  [radians]
        """
        return (self.diagonal_width(field) / self.D) ** 2

    def trace_exact(self, y, angle):
        """
        Trace an exact ray to the primary mirror, the diagonal, and the eyepiece.

        The primary mirror is a paraboloid.  The eyepiece is an ideal thin lens.

        Args:
            y:      height of the ray in the plane of the vertex  [mm]
            angle:  angle of the ray, positive upwards            [radians]

        Returns:
            points on the primary mirror, the diagonal, and the eyepiece as
            (z, y) pairs, and the slope dz/dy of the ray behind the eyepiece
        """
        f = self.f_objective

        # mirror surface is z = -y**2/(4*f)
        p, d = np.array([0.0, y]), np.array([np.cos(angle), np.sin(angle)])
        a, b, c = d[1] ** 2 / (4 * f), d[0] + y * d[1] / (2 * f), y**2 / (4 * f)
        p = p - d * 2 * c / (b + np.sqrt(b**2 - 4 * a * c))
        d = _reflect(d, np.array([1, p[1] / (2 * f)]))
        points = [p]

        normal, center = np.array([1.0, 1.0]), np.array([self.offset - f, 0.0])
        p = p + d * np.dot(center - p, normal) / np.dot(d, normal)
        d = _reflect(d, normal)
        points.append(p)

        p = p + d * (self.offset + self.f_eyepiece - p[1]) / d[1]
        points.append(p)
        slope = d[0] / d[1] - (p[0] - center[0]) / self.f_eyepiece
        return [(q[0] + self.vertex, q[1]) for q in points], slope

    def draw(self, angle=0, N=6):
        """
        Draw the telescope and parallel rays from a distant object.

        Rays that hit the back of the diagonal are gray.

        Args:
            angle (float): Angle between the rays and the axis [radians].
            N (int): Number of rays across the primary mirror.
        """
        z_diagonal = self.vertex - self.f_objective + self.offset
        half = self.diagonal_width(2 * abs(angle)) / 2
        z_start = z_diagonal - self.D
        behind = 2 * self.eye_relief()

        for y in np.linspace(-self.D / 2, self.D / 2, N):
            points, slope = self.trace_exact(y, angle)
            start = (z_start, y + (z_start - self.vertex) * np.tan(angle))
            y_diagonal = y + (z_diagonal - self.vertex) * np.tan(angle)
            if abs(y_diagonal) < half:
                self._draw_rays([start, (z_diagonal - y_diagonal, y_diagonal)], blocked=True)
                continue
            z_eyepiece, y_eyepiece = points[-1]
            self._draw_rays([start, *points, (z_eyepiece + slope * behind, y_eyepiece + behind)])

        # primary mirror, diagonal, eyepiece, and tube
        y = np.linspace(-self.D / 2, self.D / 2, 50)
        plt.plot(self.vertex - y**2 / (4 * self.f_objective), y, "k", lw=3)
        plt.plot([z_diagonal - half, z_diagonal + half], [half, -half], "k", lw=3)
        width = max(self.exit_pupil_diameter(), self.D / 10)
        y_eyepiece = self.offset + self.f_eyepiece
        plt.plot([z_diagonal - width, z_diagonal + width], [y_eyepiece, y_eyepiece], "k", lw=3)
        wall = 0.55 * self.D
        plt.plot([z_start, self.vertex], [-wall, -wall], "k", lw=0.5)
        plt.plot([z_start, z_diagonal - width], [wall, wall], "k", lw=0.5)
        plt.plot([z_diagonal + width, self.vertex], [wall, wall], "k", lw=0.5)

        plt.gca().set_aspect("equal")
        plt.xlabel("z (mm)")
        plt.ylabel("y (mm)")
        plt.title("Magnification %.0f" % self.magnification())
