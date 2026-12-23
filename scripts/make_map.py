"""EdgeHold energy at every point of a 2026 grid around Hawaii.

Needs data/map_2026.npz (python scripts/fetch_data.py map). Writes results/map.npz.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from holdstation.controllers import EdgeHold
from holdstation.data import load
from holdstation.sim import simulate

ROOT = Path(__file__).resolve().parent.parent
RADIUS = 1000


def run(points):
    cur, wind, _ = load("map_2026", points)
    tuned = json.loads((ROOT / "results/tuned.json").read_text())["EdgeHold"]["params"]
    r = simulate(EdgeHold(**tuned), cur, wind, RADIUS)
    return r.wh_per_day, r.in_range


if __name__ == "__main__":
    f = np.load(ROOT / "data/map_2026.npz")
    n = len(f["lat"])
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(run, np.array_split(np.arange(n), 16)))
    wh, inr = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
    np.savez_compressed(ROOT / "results/map.npz", lat=f["lat"], lon=f["lon"], wh_per_day=wh, in_range=inr)
    print(n, "points; Wh/day percentiles 10/50/90:", np.percentile(wh, [10, 50, 90]).round(0))
