"""Energy against time in range, traced by limiting the boat's top speed.

A slower boat gives up on the worst days, drifts off, and motors back when the
current eases. Uses EdgeHold on all 2026 sites. Writes results/tradeoff.json.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from evaluate import MAIN_R, ROOT, make
from holdstation.data import load
from holdstation.sim import simulate
from holdstation.vessel import Vessel

SPEEDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5)


def run(speed):
    cur, wind, _ = load("sites_2026")
    r = simulate(make("EdgeHold"), cur, wind, MAIN_R, replace(Vessel(), max_speed=speed))
    return dict(speed=speed, wh_per_day=r.wh_per_day.tolist(), in_range=r.in_range.tolist(),
                worst_3_days=[float(max(sum(d[i:i + 3]) for i in range(len(d) - 2))) for d in r.daily_wh().T])


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, SPEEDS))
    (ROOT / "results/tradeoff.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["speed"], [f"{w:.0f} Wh {i:.1%} 3d {b:.0f}" for w, i, b in zip(r["wh_per_day"], r["in_range"], r["worst_3_days"])])
