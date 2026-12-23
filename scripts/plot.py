"""Draw the README figures from results/. Run after evaluate.py, tradeoff.py and make_map.py."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import MAIN_R, make
from holdstation.data import load
from holdstation.sim import STEPS_PER_DAY, simulate

INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE = "#257de0", "#f47230"
LABELS = {
    "HoldCentre": "Hold the centre", "SprintReturn": "Drift, then sprint back",
    "EdgeHold": "Hold the edge", "MPC": "Forecast and plan (MPC)",
    "RL": "RL agent (3 seeds)", "Hindsight": "Benchmark: knows the future",
}
plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 200,
})


def main_rows(results, site=0):
    """One site at the main radius: {controller: (Wh/day, in range)}, seeds averaged."""
    out = {}
    for key in LABELS:
        rows = [r for r in results["rows"] if r["tag"] == "main" and r["radius"] == MAIN_R and r["point"] == site
                and r["controller"].startswith(key)]
        by = {}
        for r in rows:
            by.setdefault(r["controller"], []).append((r["wh_per_day"], r["in_range"]))
        means = np.array([np.mean(v, 0) for v in by.values()])
        out[key] = tuple(means.mean(0))
    return out


def headline(results):
    rows = main_rows(results)
    order = sorted(rows, key=lambda k: -rows[k][0])
    fig, ax = plt.subplots(figsize=(8.6, 3.9), layout="constrained")
    for y, k in enumerate(order[::-1]):
        wh = rows[k][0]
        color = ORANGE if k == "Hindsight" else BLUE
        ax.plot([0, wh], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(wh, y, "o", color=color, ms=9)
        ax.annotate(f"{wh:.0f}", (wh, y), (10, 0), textcoords="offset points", va="center", weight="bold")
    ax.set_yticks(range(len(order)), [LABELS[k] for k in order[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(r[0] for r in rows.values()) * 1.12)
    ax.set_xlabel(f"Propulsion energy, Wh per day at Station ALOHA, 2026, {MAIN_R / 1000:g} km watch circle")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "results/energy_by_controller.png")


def tradeoff():
    """Energy against time in range as the boat's top speed varies."""
    rows = json.loads((ROOT / "results/tradeoff.json").read_text())
    names = np.load(ROOT / "data/sites_2026.npz")["names"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    for i, (name, color) in enumerate(zip(names, (BLUE, ORANGE, "#00b894", "#f2a600"))):
        x = np.array([r["in_range"][i] for r in rows]) * 100
        y = np.array([r["wh_per_day"][i] for r in rows])
        ax.plot(x, y, "-o", color=color, lw=2, ms=6, mec="white", mew=1, label=name, clip_on=False)
        ax.annotate(f"{name}, {y[-1]:.0f}", (x[-1], y[-1]),
                    (9, {"ALOHA": 6, "South Oahu": -7}.get(str(name), 0)),
                    textcoords="offset points", va="center", weight="bold")
    ax.set_xlim(0, 100); ax.set_ylim(0)
    ax.set_xlabel(f"Time within {MAIN_R / 1000:g} km of the node, % (each dot is a boat top speed)")
    ax.set_ylabel("Propulsion energy, Wh per day")
    ax.yaxis.label.set_color(SOFT)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(ROOT / "results/energy_vs_time_in_range.png")


def year():
    cur, wind, meta = load("sites_2026", [0])
    r = simulate(make("EdgeHold"), cur, wind, MAIN_R)
    d = r.daily_wh()[:, 0]
    days = np.datetime64(meta["start"][:10]) + np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8.6, 3.2), layout="constrained")
    ax.bar(days, d, width=1.0, color=BLUE, lw=0)
    p95 = np.percentile(d, 95)
    for v, name in ((d.mean(), "mean"), (p95, "95th percentile")):
        ax.axhline(v, color=INK, lw=1)
        ax.text(1.005, v, f"{name}\n{v:.0f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.set_ylabel("Wh per day")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(days[0], days[-1])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "results/aloha_daily_energy.png")


def hawaii(results):
    m = np.load(ROOT / "results/map.npz")
    s = np.load(ROOT / "data/sites_2026.npz")
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
    sc = ax.scatter(m["lon"], m["lat"], c=m["wh_per_day"], cmap=ramp, s=230, marker="s", vmin=0,
                    vmax=np.percentile(m["wh_per_day"], 98), lw=0)
    for name, la, lo in zip(s["names"], s["lat"], s["lon"]):
        ax.plot(lo, la, "o", mfc="none", mec=ORANGE, mew=2, ms=12)
        ax.annotate(name, (lo, la), (10, 9), textcoords="offset points", weight="bold", fontsize=10,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax.set_aspect(1 / np.cos(np.radians(20.5)))
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    fig.colorbar(sc, label="Wh per day to hold station, 2026", shrink=0.8, extend="max").outline.set_visible(False)
    fig.savefig(ROOT / "results/hawaii_map.png")


if __name__ == "__main__":
    results = json.loads((ROOT / "results/results.json").read_text())
    headline(results)
    tradeoff()
    year()
    hawaii(results)
