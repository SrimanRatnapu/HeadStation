"""Vessel model: turns a motored velocity into electrical watts.

Everything is written relative to *free drift*. With the motor off, the hull
moves at

    d = current + leeway * wind

which is also what GPS reports with the motor off. The controller picks w, the
velocity added on top of that drift, so velocity over ground is d + w.

Holding the hull at water-relative velocity r = leeway * wind + w takes a
thrust equal to water drag minus the wind force. The wind force equals the
water drag at the free-drift velocity, so no separate air-drag area is needed.
Shaft power comes from actuator-disk (momentum) theory.

The model is quasi-steady: a small boat reaches terminal speed in seconds and
the control step is minutes.
"""
from dataclasses import dataclass

import numpy as np

RHO = 1025.0  # sea water, kg/m^3


@dataclass(frozen=True)
class Vessel:
    """Assumed small gateway hull. These are guesses, not any product's specs."""

    drag_area: float = 0.10  # water Cd*A, m^2
    leeway: float = 0.03  # free-drift speed as a fraction of 10 m wind speed
    disk_area: float = 0.10  # total propeller disk area, m^2
    efficiency: float = 0.55  # ideal-propeller power over battery power
    max_speed: float = 1.5  # limit on |w|, speed relative to free drift, m/s
    thrust_floor: float = 1e-3  # N, keeps the gradient finite at zero thrust

    def power(self, w, wind):
        """Electrical propulsion power in W. w and wind are (..., 2) in m/s."""
        w, wind = np.asarray(w, float), np.asarray(wind, float)
        drift = self.leeway * wind
        r = drift + w
        k = 0.5 * RHO * self.drag_area
        thrust = k * (_norm(r) * r - _norm(drift) * drift)
        t = np.sqrt((thrust**2).sum(-1) + self.thrust_floor**2)
        inflow = np.maximum((r * thrust).sum(-1) / t, 0.0)
        induced = inflow / 2 + np.sqrt(inflow**2 / 4 + t / (2 * RHO * self.disk_area))
        return t * induced / self.efficiency

    def limit(self, w):
        """Scale w down to the speed limit."""
        speed = _norm(w)
        return w * np.minimum(1.0, self.max_speed / np.maximum(speed, 1e-12))


def _norm(a):
    return np.sqrt((a**2).sum(-1, keepdims=True))
