"""Station-keeping controllers. Each returns w, velocity on top of free drift."""
from collections import deque

import numpy as np

from .optimal import plan
from .sim import DT


def _norm(a):
    return np.sqrt((a**2).sum(-1, keepdims=True))


class Drift:
    """Motor off."""

    def reset(self, n, radius, vessel):
        self.n = n

    def act(self, obs):
        return np.zeros((self.n, 2))


class HoldCentre:
    """Cancel the drift and steer back to the point above the node."""

    def __init__(self, return_time=3600.0):
        self.return_time = return_time

    def reset(self, n, radius, vessel):
        pass

    def act(self, obs):
        return -obs.drift - obs.pos / self.return_time


class SprintReturn:
    """Motor off until near the edge, then drive back to the centre."""

    def __init__(self, trigger=0.9, speed=0.5):
        self.trigger, self.speed = trigger, speed

    def reset(self, n, radius, vessel):
        self.radius = radius[:, None]
        self.returning = np.zeros((n, 1), bool)

    def act(self, obs):
        r = _norm(obs.pos)
        self.returning |= r > self.trigger * self.radius
        self.returning &= r > 0.1 * self.radius
        towards = -obs.pos / np.maximum(r, 1e-9)
        speed = np.minimum(self.speed, r / DT)
        return self.returning * (towards * speed - obs.drift)


class EdgeHold:
    """Drift freely inside, and near the edge cancel only the outward drift.

    In a steady current the boat parks at the downstream edge. When the tide
    turns, it gets carried back across the circle for free.
    """

    def __init__(self, edge=0.85, return_time=3600.0):
        self.edge, self.return_time = edge, return_time

    def reset(self, n, radius, vessel):
        self.radius = radius[:, None]

    def act(self, obs):
        r = _norm(obs.pos)
        out = obs.pos / np.maximum(r, 1e-9)
        outward = (obs.drift * out).sum(-1, keepdims=True)
        allowed = (self.edge * self.radius - r) / self.return_time
        return np.minimum(allowed - outward, 0.0) * out


class MPC:
    """Replan hourly over a drift forecast fitted to the boat's own history.

    The forecast is the recent mean drift plus the four main tidal
    constituents, least-squares fitted to the last `history` days, plus the
    latest residual fading out over a few hours. It never sees future data.
    """

    PERIODS_H = (12.4206, 12.0, 23.9345, 25.8193)  # M2, S2, K1, O1

    def __init__(self, horizon_h=36, history_days=10, edge=0.9, fade_h=8.0):
        self.horizon, self.history = horizon_h, history_days * 24
        self.edge, self.fade = edge, fade_h

    def reset(self, n, radius, vessel):
        self.radius, self.vessel = radius, vessel
        self.log = deque(maxlen=self.history)
        self.hour, self.acc = [], None
        self.w_plan = np.zeros((n, 2))
        self.guess = [None] * n

    def _basis(self, hours):
        cols = [np.ones_like(hours)]
        for p in self.PERIODS_H:
            cols += [np.cos(2 * np.pi * hours / p), np.sin(2 * np.pi * hours / p)]
        return np.stack(cols, -1)

    def _forecast(self, hour):
        y = np.array(self.log)  # (hours, n, 2)
        ahead = np.arange(self.horizon, dtype=float)
        if len(y) < 48:  # too short to separate tides from the mean
            return np.repeat(y[-1:], self.horizon, 0)
        past = np.arange(-len(y), 0, dtype=float)
        a = self._basis(past + hour)
        ridge = 0.02 * len(y) * np.eye(a.shape[1])
        ridge[0, 0] = 0.0
        coef = np.linalg.solve(a.T @ a + ridge, np.einsum("ti,tnk->ink", a, y).reshape(a.shape[1], -1))
        fit = lambda h: (self._basis(h) @ coef).reshape(len(h), *y.shape[1:])
        resid = y[-1] - fit(np.array([hour - 1.0]))[0]
        fade = np.exp(-(ahead + 1) / self.fade)[:, None, None]
        return fit(ahead + hour) + fade * resid

    def act(self, obs):
        per_hour = int(3600 / DT)
        self.hour.append(obs.drift)
        if obs.step % per_hour == 0:
            self.log.append(np.mean(self.hour, 0))
            self.hour = []
            drift = self._forecast(obs.step // per_hour)
            for i in range(len(obs.pos)):
                wind = np.repeat(obs.wind[i : i + 1], self.horizon, 0)
                x = plan(obs.pos[i], drift[:, i], wind, self.edge * self.radius[i],
                         self.vessel, 3600.0, guess=self.guess[i])
                self.guess[i] = np.vstack([x[2:], x[-1:]])
                self.w_plan[i] = (x[1] - x[0]) / 3600.0 - drift[0, i]
        # Between plans, react only if the boat is being pushed out of range.
        r = _norm(obs.pos)
        out = obs.pos / np.maximum(r, 1e-9)
        v_out = ((obs.drift + self.w_plan) * out).sum(-1, keepdims=True)
        allowed = (0.97 * self.radius[:, None] - r) / 1800.0
        return self.w_plan + np.minimum(allowed - v_out, 0.0) * out
