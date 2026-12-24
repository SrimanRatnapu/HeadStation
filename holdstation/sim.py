"""Station-keeping simulator, vectorised over independent scenarios.

A scenario is a time series of current and wind at one node. Positions are
metres east and north of the point directly above the node. The current is
taken as uniform across the watch circle (see README, "How far to trust the number").
"""
from dataclasses import dataclass

import numpy as np

from .vessel import Vessel

DT = 300.0  # control step, s
STEPS_PER_DAY = int(86400 / DT)


@dataclass
class Observation:
    """What the boat can know: nothing here looks ahead."""

    step: int
    pos: np.ndarray  # (n, 2) m, from GPS
    drift: np.ndarray  # (n, 2) m/s, mean free drift over the previous step
    wind: np.ndarray  # (n, 2) m/s, mean wind over the previous step


@dataclass
class Result:
    pos: np.ndarray  # (steps + 1, n, 2) m
    power: np.ndarray  # (steps, n) W, propulsion only
    radius: np.ndarray  # (n,) m

    @property
    def wh_per_day(self):
        return self.power.mean(0) * 24.0

    @property
    def in_range(self):
        """Fraction of steps that end inside the watch circle."""
        return (np.hypot(*np.moveaxis(self.pos[1:], -1, 0)) <= self.radius).mean(0)

    def daily_wh(self):
        days = len(self.power) // STEPS_PER_DAY
        p = self.power[: days * STEPS_PER_DAY]
        return p.reshape(days, STEPS_PER_DAY, -1).mean(1) * 24.0


def simulate(controller, current, wind, radius, vessel=Vessel()):
    """Run a controller. current and wind are (steps, n, 2); radius is (n,) m."""
    steps, n, _ = current.shape
    radius = np.broadcast_to(np.asarray(radius, float), (n,)).copy()
    drift = current + vessel.leeway * wind
    pos = np.zeros((steps + 1, n, 2))
    power = np.zeros((steps, n))
    controller.reset(n, radius, vessel)
    for t in range(steps):
        prev = max(t - 1, 0)
        obs = Observation(t, pos[t], drift[prev], wind[prev])
        w = vessel.limit(controller.act(obs))
        power[t] = vessel.power(w, wind[t])
        pos[t + 1] = pos[t] + (drift[t] + w) * DT
    return Result(pos, power, radius)
