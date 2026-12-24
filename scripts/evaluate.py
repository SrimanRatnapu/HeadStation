"""Run every controller on the 2026 and 2020 test data.

Tuning and training used 2018-2019 only.

    python scripts/evaluate.py        # writes results/results.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one process per core already
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from holdstation import controllers as C
from holdstation.data import load
from holdstation.optimal import hindsight
from holdstation.sim import DT, Result, simulate
from holdstation.vessel import Vessel

ROOT = Path(__file__).resolve().parent.parent
RADII = (500, 1000, 2000, 4000)
SEEDS = (0, 1, 2)
TUNED = json.loads((ROOT / "results/tuned.json").read_text())
MAIN_R = 1000


def make(name):
    if name == "GentleSprint":  # slower than the tuned sprint, to show how much speed matters
        return C.SprintReturn(trigger=0.5, speed=0.05)
    if name.startswith("RL"):
        import torch
        from holdstation.rl import Agent, RLHold
        torch.set_num_threads(1)
        agent = Agent()
        agent.load_state_dict(torch.load(ROOT / f"results/rl_seed{name[-1]}.pt"))
        return RLHold(agent, make("EdgeHold"))
    return getattr(C, name)(**TUNED.get(name, {}).get("params", {}))


def summary(r):
    daily = r.daily_wh()[:, 0]
    three = np.convolve(daily, np.ones(3), "valid")
    return dict(wh_per_day=float(r.wh_per_day[0]), in_range=float(r.in_range[0]),
                day_p95=float(np.percentile(daily, 95)), day_max=float(daily.max()),
                worst_3_days=float(three.max()))


def job(args):
    tag, dataset, point, radius, name, vessel = args
    cur, wind, _ = load(dataset, [point])
    if name == "Hindsight":
        pos, power, settled = hindsight(cur[:, 0], wind[:, 0], radius, vessel)
        r = Result(pos[:, None], power[:, None], np.array([float(radius)]))
        w = np.diff(pos, axis=0) / DT - cur[:, 0] - vessel.leeway * wind[:, 0]
        # The benchmark ignores the speed limit; record how often that matters.
        extra = dict(settled=settled,
                     over_speed=float((np.hypot(*w.T) > vessel.max_speed).mean()))
    else:
        r, extra = simulate(make(name), cur, wind, radius, vessel), {}
    return dict(tag=tag, dataset=dataset, point=point, radius=radius, controller=name,
                **summary(r), **extra)


if __name__ == "__main__":
    names = ["Drift", "HoldCentre", "SprintReturn", "EdgeHold", "MPC", "Hindsight"]
    names += [f"RL{s}" for s in SEEDS]
    v = Vessel()
    jobs = [("main", "sites_2026", p, r, n, v) for p in range(4) for r in RADII for n in names]
    jobs += [("2020", "sites_2020", p, MAIN_R, n, v) for p in range(4) for n in names]
    jobs += [("gentle sprint", "sites_2026", p, MAIN_R, "GentleSprint", v) for p in range(4)]
    # How much the answer moves if the hull guesses are wrong. Controllers keep
    # their settings, except that MPC plans with the true hull.
    for label, change in {
        "drag x0.5": dict(drag_area=v.drag_area / 2), "drag x2": dict(drag_area=v.drag_area * 2),
        "leeway 1.5%": dict(leeway=0.015), "leeway 5%": dict(leeway=0.05),
        "efficiency 0.4": dict(efficiency=0.4), "efficiency 0.7": dict(efficiency=0.7),
    }.items():
        jobs += [(label, "sites_2026", 0, MAIN_R, n, replace(v, **change)) for n in ("EdgeHold", "MPC")]
    # Measured radar currents against the model, same place and dates.
    jobs += [(t, t, p, MAIN_R, n, v) for t, p in (("radar_2026", 0), ("model_at_radar", 0))
             for n in names]
    jobs.sort(key=lambda j: j[4] not in ("MPC", "Hindsight"))  # slow ones first
    sites = np.load(ROOT / "data/sites_2026.npz")["names"].tolist()
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(job, jobs):
            rows.append(row)
            print(len(rows), "/", len(jobs), row["tag"], row["point"], row["radius"], row["controller"],
                  f"{row['wh_per_day']:.1f} Wh/day {row['in_range']:.2%}", flush=True)
            # Save as we go so an interrupted run keeps its results.
            (ROOT / "results/results.json").write_text(json.dumps(dict(sites=sites, rows=rows), indent=1))
