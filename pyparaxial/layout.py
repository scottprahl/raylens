# pylint: disable=invalid-name
# pylint: disable=line-too-long
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments

"""
Useful routines for groups of spherical surfaces

    Use like this
        import pyparaxial.layout as layout

Todo:
    add drawing
    documentation

Scott Prahl
Dec 2019
"""

__all__ = [
    'raytrace',
    'aberrations'
]

import numpy as np
import matplotlib.pyplot as plt

import pyparaxial.surface as surface


def raytrace(n, R, d, y_object, u_object):
    """
    Paraxial angle of ray exiting  of the image by an object created by spherical surface
    args:
        n        - refractive index of transmitted medium
        R        - radius of curvature of surface          [m]
        y_axial  - axial ray height at surface             [m]
        u_axial  - axial ray angle at surface              [radians]
        y_chief  - chief ray height at surface             [m]
        u_chief  - chief ray angle at surface              [radians]
    returns
        Smith aberrations [tsc,cc,tac,tpc,dc]              [m]
    """

    u = np.zeros_like(R)
    y = np.zeros_like(R)

    # set up the object point
    u[0] = u_object
    y[0] = y_object

    # just move to the first surface from the object surface
    y[1] = y[0] + u[0] * d[0]
    u[1] = u[0]

    last_surface = len(R)-1
    first_surface = 1
    for i in range(1, len(R)-1):
        y[i+1],u[i+1] = surface.refract_and_move(n[i-1],n[i],R[i],y[i],u[i],d[i])

    return y,u


def aberrations(n, R, y_axial, u_axial, y_chief, u_chief, seidel=False):
    """
    Paraxial angle of ray exiting  of the image by an object created by spherical surface
    args:
        n        - refractive index of transmitted medium
        R        - radius of curvature of surface          [m]
        y_axial  - axial ray height at surface             [m]
        u_axial  - axial ray angle at surface              [radians]
        y_chief  - chief ray height at surface             [m]
        u_chief  - chief ray angle at surface              [radians]
    returns
        Smith aberrations [tsc,cc,tac,tpc,dc]              [m]
    """

    tsc = 0
    cc = 0
    tac = 0
    tpc = 0
    dc = 0
    inv = n[0] * (y_chief[1]*u_axial[1] - y_axial[1]*u_chief[1])

    for i in range(1,len(n)-1):
        c = 1/R[i]
        n_i = n[i-1]
        n_t = n[i]

        i_axial = c * y_axial[i] + u_axial[i]
        i_chief = c * y_chief[i] + u_chief[i]

        factor = n_i*(n_t-n_i)/(2*n_t*inv)
        B_axial = factor * y_axial[i] * (u_axial[i+1] + i_axial)
        B_chief = factor * y_chief[i] * (u_chief[i+1] + i_chief)

        tsc += B_axial * i_axial**2
        cc += B_axial * i_axial*i_chief
        tac += B_axial * i_chief**2
        tpc += -(n_i-n_t)*c*inv/(2*n_i*n_t)
        dc += B_chief*i_axial*i_chief+0.5*(u_chief[i+1]**2-u_chief[i]**2)

    a = np.array([tsc, cc, tac, tpc, dc])*y_chief[-1]
    if seidel:
        return -2*n[-1]*u_axial[-1]*a
    return a



def draw_axial_ray(obj, lens, img, aperture=None, virtual=True):
    """
    Draw an axial ray from base of object through lens (at z=0)
    when a stop is present, it will be a marginal ray set by the stop
    * not really tested for objects on the right side of the lens
    args:
        f          - focal length of lens
        z_object   - position of lens
        h_lens     - diameter of lens
        z_stop     - location of aperture stop
        D_stop     - diameter of aperture stop
        virtual    - include lines to virtual image
    returns
        nothing
    """
    z_object = obj.vertex
    h_object = obj.height

    z_image = img.vertex
    h_image = img.height

    h_lens = lens.D/2

    if aperture:
        h_stop = aperture.D/2
        z_stop = aperture.vertex
        if z_object < z_stop < lens.vertex:
            h_lens = h_stop * z_object/(z_object-z_stop)
        if lens.vertex < z_stop < z_image:
            h_lens = h_stop * z_image/(z_image-z_stop)

    if z_image > 0:
        plt.plot([z_object, lens.vertex, z_image], [0, h_lens, 0], 'b')
    else:
        plt.plot([z_object, lens.vertex, -z_image], [0, h_lens, 2*h_lens], 'b')
        if virtual:
            plt.plot([lens.vertex, z_image], [h_lens, 0], ':b')


def draw_principal_ray(obj, lens, img, aperture=None, virtual=True):
    """
    Draw an principal ray from top of object through lens (at z=0)
    args:
        f          - focal length of lens
        z_object   - position of lens
        h_lens     - diameter of lens
        z_stop     - location of aperture stop
        D_stop     - diameter of aperture stop
        virtual    - include lines to virtual image
    returns
        nothing
    """
    z_object = obj.vertex
    h_object = obj.height

    z_image = img.vertex
    h_image = img.height

    h_lens = 0

    if aperture:
        z_stop = aperture.vertex
        h_stop = aperture.D/2
        if z_object < z_stop < 0:
            h_lens = -h_object * z_stop/(z_object-z_stop)
        if 0 < z_stop < z_image:
            h_lens = -h_image * z_stop/(z_image-z_stop)

    if z_image > 0:
        plt.plot([z_object, 0, z_image], [h_object, h_lens, h_image], 'r')
    else:
        plt.plot([z_object, 0, -z_image], [h_object, h_lens, -h_image+2*h_lens], 'r')
        if virtual:
            plt.plot([0, z_image], [h_lens, h_image], ':r')

def draw_object_ray(obj, lens, img, aperture=None, virtual=True):
    """
    Draw horizontal ray from top of object through lens (at z=0)
    args:
        f          - focal length of lens
        z_object   - position of lens
        h_lens     - diameter of lens
        virtual    - include lines to virtual image
    returns
        nothing
    """
    z_object = obj.vertex
    h_object = obj.height

    z_image = img.vertex
    h_image = img.height

    if z_image > 0:
        plt.plot([z_object, 0, z_image], [h_object, h_object, h_image], 'g')
    else:
        plt.plot([z_object, 0, -z_image], [h_object, h_object, 2*h_object-h_image], 'g')
        if virtual:
            plt.plot([0, z_image], [h_object, h_image], ':g')

def draw_thin_system(lens, z_object, h_object, aperture=None, virtual=True, rays=True):
    """
    Draw a ray trace for a lens with diameter D located at z=0
    args:
        lens       - thin lens object
        z_object   - position of object
        h_object   - height of object
        virtual    - include lines to virtual image
        rays       - include rays in drawing
    returns
        nothing
    """
    z_image = lens.image_distance(z_object)
    h_image = h_object * z_image/z_object

    obj = surface.Object(z_object,h_object)
    obj.draw()

    lens.draw()

    if aperture:
        aperture.draw()

    if rays:
        img = surface.Object(z_image,h_image)
        draw_axial_ray(obj, lens, img, aperture, virtual=virtual)
        draw_object_ray(obj, lens, img, aperture, virtual=virtual)
        draw_principal_ray(obj, lens, img, aperture, virtual=virtual)
        img.draw()

    plt.plot([lens.FFL(), lens.BFL()], [0, 0], 'o', color='black', markersize=6)
    plt.axhline(0, color='black', linestyle='-.')

