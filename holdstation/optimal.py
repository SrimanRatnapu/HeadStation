"""Near-optimal track, found by Newton's method on the whole trajectory.

The unknowns are the positions x_1..x_N. Each step's energy depends only on
x_{t+1} - x_t, so the Hessian is block tridiagonal and a full year at 5-minute
steps solves in a minute or two.

`hindsight` knows the future and must stay in range at every step, so it marks
roughly how much any smarter controller, RL included, could still save. It is a
benchmark, not a proven bound: power is convex in still air but slightly
non-convex when the propeller only has to resist wind.
"""
import numpy as np
from scipy.linalg import solveh_banded

from .sim import DT

_H = 1e-4  # finite-difference step, m/s


def _power_derivs(vessel, w, wind):
    """Power, gradient and positive-semidefinite Hessian with respect to w."""
    ex, ey = np.array([_H, 0.0]), np.array([0.0, _H])
    f = lambda dw: vessel.power(w + dw, wind)
    f0, xp, xm, yp, ym = f(0 * ex), f(ex), f(-ex), f(ey), f(-ey)
    grad = np.stack([xp - xm, yp - ym], -1) / (2 * _H)
    hxx = (xp - 2 * f0 + xm) / _H**2
    hyy = (yp - 2 * f0 + ym) / _H**2
    hxy = (f(ex + ey) - f(ex - ey) - f(ey - ex) + f(-ex - ey)) / (4 * _H**2)
    hess = np.stack([np.stack([hxx, hxy], -1), np.stack([hxy, hyy], -1)], -2)
    vals, vecs = np.linalg.eigh(hess)
    vals = np.maximum(vals, 1e-3)
    return f0, grad, np.einsum("tij,tj,tkj->tik", vecs, vals, vecs)


def _barrier(x, radius, mu):
    """Log barrier keeping |x| < radius."""
    s = radius**2 - (x**2).sum(-1)
    if np.any(s <= 0):
        return np.inf, None, None
    grad = 2 * mu * x / s[:, None]
    hess = (2 * mu / s)[:, None, None] * np.eye(2) + (
        4 * mu / s**2
    )[:, None, None] * x[:, :, None] * x[:, None, :]
    return -mu * np.log(s / radius**2).sum(), grad, hess


def _hinge(x, radius, weight):
    """Quadratic penalty outside the radius, for use when forecasts can be wrong."""
    r = np.maximum(np.sqrt((x**2).sum(-1)), 1e-9)
    over = np.maximum(r - radius, 0.0)
    unit = x / r[:, None]
    grad = 2 * weight * over[:, None] * unit
    outer = unit[:, :, None] * unit[:, None, :]
    on = (over > 0)[:, None, None]
    hess = 2 * weight * on * (outer + (over / r)[:, None, None] * (np.eye(2) - outer))
    return weight * (over**2).sum(), grad, hess


def _newton(x0, x, drift, wind, vessel, dt, keep_in, iters, tol):
    """Minimise sum(power) + keep_in(x) from start x0. Returns positions."""

    def cost(x):
        w = np.diff(np.vstack([x0, x]), axis=0) / dt - drift
        return vessel.power(w, wind).sum() + keep_in(x)[0]

    n = len(x)
    f = cost(x)
    for _ in range(iters):
        w = np.diff(np.vstack([x0, x]), axis=0) / dt - drift
        _, g, h = _power_derivs(vessel, w, wind)
        g, h = g / dt, h / dt**2
        _, kg, kh = keep_in(x)
        grad = g + kg
        grad[:-1] -= g[1:]
        diag = h + kh
        diag[:-1] += h[1:]
        band = np.zeros((4, 2 * n))  # upper banded storage, bandwidth 3
        band[3, 0::2], band[3, 1::2] = diag[:, 0, 0], diag[:, 1, 1]
        band[2, 1::2] = diag[:, 0, 1]
        off = -h[1:]  # couples x_t (rows) with x_{t+1} (columns)
        band[1, 2::2], band[1, 3::2] = off[:, 0, 0], off[:, 1, 1]
        band[0, 3::2] = off[:, 0, 1]
        band[2, 2::2] = off[:, 1, 0]
        step = -solveh_banded(band, grad.ravel()).reshape(n, 2)
        slope = (grad * step).sum()
        if -slope / 2 < tol * max(abs(f), 1.0):  # Newton decrement
            break
        size = 1.0
        while size > 1e-6:
            f_new = cost(x + size * step)
            if f_new <= f + 1e-4 * size * slope:
                break
            size *= 0.5
        else:
            break
        x, f = x + size * step, f_new
    return x


def hindsight(current, wind, radius, vessel, dt=DT):
    """Near-least-energy track that never leaves the circle, knowing the future.

    current and wind are (steps, 2). Returns positions (steps + 1, 2), power
    (steps,) in W, and the most the barrier can be adding to the mean power.
    """
    drift = current + vessel.leeway * wind
    x0, x = np.zeros(2), np.zeros_like(drift)
    mu = 10.0
    while mu > 2e-3:
        mu *= 0.2
        x = _newton(x0, x, drift, wind, vessel, dt,
                    lambda x: _barrier(x, radius, mu), 150, 1e-6)
    pos = np.vstack([x0, x])
    w = np.diff(pos, axis=0) / dt - drift
    return pos, vessel.power(w, wind), mu


def plan(x0, drift, wind, radius, vessel, dt, weight=1e-3, guess=None, iters=15):
    """Least-energy track over a forecast, with a soft edge. For MPC."""
    x = np.tile(x0, (len(drift), 1)).astype(float) if guess is None else guess
    x = _newton(x0, x, drift, wind, vessel, dt,
                lambda x: _hinge(x, radius, weight), iters, 1e-4)
    return np.vstack([x0, x])
