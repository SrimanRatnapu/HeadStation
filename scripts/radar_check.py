"""Compare measured radar currents with the ocean model at one spot off Oahu.

Prints the figures quoted in the README. Correlations use only hours when the
radar reported a value, not the gaps filled in for the simulation.
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from evaluate import MAIN_R, ROOT, make
from holdstation.data import load
from holdstation.sim import simulate

f = np.load(ROOT / "data/radar_2026.npz")
radar, wind, _ = load("radar_2026")
model, _, meta = load("model_at_radar")
measured = np.isfinite(f["uc"][:, 0])
hours = f["tc"][measured]
total = int(f["tc"][-1] - f["tc"][0]) + 1
print(f"Radar hours missing: {1 - measured.sum() / total:.1%} of {total}, longest gap {np.diff(hours).max():.0f} h")
for i, (name, key) in enumerate((("east-west", "uc"), ("north-south", "vc"))):
    m = np.interp(hours, meta["hours"], model[:, 0, i])
    print(f"Correlation {name}: {np.corrcoef(f[key][measured, 0], m)[0, 1]:.2f}")
for label, w in (("with wind", wind), ("without wind", wind * 0)):
    wh = [simulate(make("EdgeHold"), c, w[: len(c)], MAIN_R).wh_per_day[0] for c in (radar, model)]
    print(f"Hold the edge, {label}: radar {wh[0]:.0f}, model {wh[1]:.0f} Wh/day")
