"""Pick each simple controller's settings on 2018-2019 data only.

Rule: least energy among settings that stay at least 99% in range at every
radius. All controllers see the same places, dates and current scaling, and the
RL agent trains on the same scaling. Writes results/tuned.json.
"""
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one process per core already
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from holdstation import controllers as C
from holdstation.data import load
from holdstation.rl import CURRENT_SCALE
from holdstation.sim import STEPS_PER_DAY, simulate

ROOT = Path(__file__).resolve().parent.parent
RADII = (500, 1000, 2000, 4000)
GRIDS = {
    "HoldCentre": dict(return_time=[1800.0, 3600.0, 7200.0, 14400.0, 28800.0]),
    "SprintReturn": dict(trigger=[0.3, 0.5, 0.7, 0.8, 0.9], speed=[0.02, 0.05, 0.1, 0.2]),
    "EdgeHold": dict(edge=[0.6, 0.7, 0.8, 0.85, 0.9, 0.95], return_time=[1800.0, 3600.0, 7200.0, 14400.0]),
    "MPC": dict(edge=[0.7, 0.9], fade_h=[8.0, 24.0]),
}


def sample(n_points, days, seed=1):
    """Random points and start times from the training years, as one batch."""
    rng = np.random.default_rng(seed)
    total = np.load(ROOT / "data/train_2018_2019.npz")["uc"].shape[1]
    pts = np.sort(rng.choice(total, min(n_points, total), replace=False))
    cur, wind, _ = load("train_2018_2019", pts)
    n = days * STEPS_PER_DAY
    s = rng.integers(0, len(cur) - n, len(pts))
    pick = lambda a: np.stack([a[s[i] : s[i] + n, i] for i in range(len(pts))], 1)
    return pick(cur) * rng.uniform(*CURRENT_SCALE, (1, len(pts), 1)), pick(wind)


def score(job):
    name, kw, points, days = job
    cur, wind = sample(points, days)
    n = cur.shape[1]
    cur, wind = np.tile(cur, (1, len(RADII), 1)), np.tile(wind, (1, len(RADII), 1))
    r = simulate(getattr(C, name)(**kw), cur, wind, np.repeat(np.array(RADII, float), n))
    return name, kw, float(r.wh_per_day.mean()), float(r.in_range.reshape(len(RADII), n).mean(1).min())


if __name__ == "__main__":
    jobs = [(name, dict(zip(g, v)), 20, 30)
            for name, g in GRIDS.items() for v in itertools.product(*g.values())]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(score, jobs))
    tuned = {}
    for name in GRIDS:
        mine = [r for r in rows if r[0] == name]
        ok = [r for r in mine if r[3] >= 0.99]
        best = min(ok, key=lambda r: r[2]) if ok else max(mine, key=lambda r: r[3])
        tuned[name] = dict(params=best[1], train_wh_per_day=round(best[2], 1),
                           train_in_range_worst_radius=round(best[3], 4), met_target=bool(ok))
        print(name, tuned[name])
        for r in sorted(mine, key=lambda r: r[2])[:6]:
            print("   ", r[1], round(r[2], 1), round(r[3], 4))
    (ROOT / "results/tuned.json").write_text(json.dumps(tuned, indent=2))
