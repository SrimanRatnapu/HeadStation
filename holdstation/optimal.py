"""Near-optimal track, found by Newton's method on the whole trajectory.

The unknowns are the positions x_1..x_N. Each step's energy depends only on
x_{t+1} - x_t, so the Hessian is block tridiagonal and a full year at 5-minute
steps solves in a minute or two.

`hindsight` knows the future and must stay in range at every step, so it marks
roughly how much any smarter controller, RL included, could still save. It is a
benchmark, not a proven bound: power is convex in still air but slightly
non-convex when the propeller only has to resist wind.
"""
from dataclasses import replace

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


def _solve(g, h, kg, kh):
    """Newton step for per-step power terms (g, h) plus per-position terms (kg, kh)."""
    n = len(g)
    grad = g + kg
    grad[:-1] -= g[1:]
    diag = h + kh
    diag[:-1] += h[1:]
    off = -h[1:]  # couples x_t (rows) with x_{t+1} (columns)
    band = np.zeros((4, 2 * n))  # upper banded storage, bandwidth 3
    band[3, 0::2], band[3, 1::2] = diag[:, 0, 0], diag[:, 1, 1]
    band[2, 1::2], band[2, 2::2] = diag[:, 0, 1], off[:, 1, 0]
    band[1, 2::2], band[1, 3::2] = off[:, 0, 0], off[:, 1, 1]
    band[0, 3::2] = off[:, 0, 1]
    return -solveh_banded(band, grad.ravel()).reshape(n, 2), grad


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

    f = cost(x)
    for _ in range(iters):
        w = np.diff(np.vstack([x0, x]), axis=0) / dt - drift
        _, g, h = _power_derivs(vessel, w, wind)
        g, h = g / dt, h / dt**2
        _, kg, kh = keep_in(x)
        step, grad = _solve(g, h, kg, kh)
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


def hindsight(current, wind, radius, vessel, dt=DT, iters=300, tol=1e-4):
    """Near-least-energy track that never leaves the circle, knowing the future.

    Primal-dual interior-point method on |x_t|^2 <= R^2. current and wind are
    (steps, 2). Returns positions (steps + 1, 2), power (steps,) in W, and the
    relative change in energy over the last 10 iterations as a convergence check.
    """
    drift = current + vessel.leeway * wind
    # Power goes as thrust^1.5, and Newton cycles on that near zero thrust.
    # A 0.1 N floor cures it and shifts power by under 0.01 W.
    smooth = replace(vessel, thrust_floor=0.1)
    n = len(drift)
    velocity = lambda x: np.diff(np.vstack([np.zeros(2), x]), axis=0) / dt - drift
    slack = lambda x: 1.0 - (x**2).sum(-1) / radius**2
    x, lam = np.zeros_like(drift), np.ones(n)
    energy = []
    for _ in range(iters):
        s = slack(x)
        mu = 0.1 * (lam * s).mean()
        _, g, h = _power_derivs(smooth, velocity(x), wind)
        c = 2 * x / radius**2  # minus the gradient of the slack
        kh = (2 * lam / radius**2)[:, None, None] * np.eye(2) + (
            lam / s)[:, None, None] * c[:, :, None] * c[:, None, :]
        step, grad = _solve(g / dt, h / dt**2, (mu / s)[:, None] * c, kh)
        dlam = mu / s - lam + lam / s * (c * step).sum(-1)
        merit = lambda x: smooth.power(velocity(x), wind).sum() - mu * np.log(slack(x)).sum()
        f, slope, size = merit(x), (grad * step).sum(), 1.0
        while size > 1e-8 and slack(x + size * step).min() <= 0.01 * s.min():
            size *= 0.7
        while size > 1e-8 and merit(x + size * step) > f + 1e-4 * size * slope:
            size *= 0.5
        x = x + size * step
        shrink = np.where(dlam < 0, -0.99 * lam / np.minimum(dlam, -1e-300), 1.0).min()
        lam = lam + min(1.0, shrink) * dlam
        energy.append(vessel.power(velocity(x), wind).mean())
        change = abs(energy[-1] - energy[max(-11, -len(energy))]) / energy[-1]
        if len(energy) > 20 and change < tol and mu * n < 1e-3 * n * energy[-1]:
            break
    pos = np.vstack([np.zeros(2), x])
    return pos, vessel.power(velocity(x), wind), change


def plan(x0, drift, wind, radius, vessel, dt, weight=1e-3, guess=None, iters=15):
    """Least-energy track over a forecast, with a soft edge. For MPC."""
    x = np.tile(x0, (len(drift), 1)).astype(float) if guess is None else guess
    x = _newton(x0, x, drift, wind, vessel, dt,
                lambda x: _hinge(x, radius, weight), iters, 1e-4)
    return np.vstack([x0, x])
