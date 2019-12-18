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



