"""Load the saved series onto the simulator's control-step grid."""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .sim import DT

DATA = Path(__file__).resolve().parent.parent / "data"


def _resample(t, x, grid, cubic):
    out = np.empty((len(grid), x.shape[1]))
    for i in range(x.shape[1]):
        ok = np.isfinite(x[:, i])
        if cubic:  # linear would clip the peaks of a 12.4 h tide sampled 3-hourly
            out[:, i] = CubicSpline(t[ok], x[ok, i])(grid)
        else:
            out[:, i] = np.interp(grid, t[ok], x[ok, i])
    return out


def load(name, points=None):
    """Return (current, wind, meta) with arrays of shape (steps, points, 2)."""
    cubic = not name.startswith("radar")  # a spline would overshoot in radar gaps
    f = np.load(DATA / f"{name}.npz")
    pts = slice(None) if points is None else points
    end = min(f["tc"][-1], f["tw"][-1])
    grid = np.arange(0.0, end, DT / 3600.0)
    grid = grid[grid >= max(f["tc"][0], f["tw"][0])]
    get = lambda a, b, t, c: np.stack([_resample(f[t], f[k][:, pts], grid, c) for k in (a, b)], -1)
    meta = {k: f[k][pts] for k in ("names", "lat", "lon") if k in f}
    meta["start"], meta["hours"] = str(f["start"]), grid
    return get("uc", "vc", "tc", cubic), get("uw", "vw", "tw", False), meta
