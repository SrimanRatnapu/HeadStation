"""Train the PPO agent on 2018-2019 data. One process per seed.

    python scripts/train_rl.py [iterations]

Writes results/rl_seed{0,1,2}.pt and results/rl_training.json.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one process per core already
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

from holdstation.controllers import EdgeHold
from holdstation.data import load
from holdstation.rl import train

ROOT = Path(__file__).resolve().parent.parent


def run(args):
    seed, iters = args
    cur, wind, _ = load("train_2018_2019")
    base = EdgeHold(**json.loads((ROOT / "results/tuned.json").read_text())["EdgeHold"]["params"])
    agent, history = train(cur.astype("f4"), wind.astype("f4"), base, seed=seed, iters=iters,
                           log=lambda s: print(s, flush=True))
    torch.save(agent.state_dict(), ROOT / f"results/rl_seed{seed}.pt")
    return history


if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    with ProcessPoolExecutor(3) as pool:
        hist = list(pool.map(run, [(s, iters) for s in range(3)]))
    (ROOT / "results/rl_training.json").write_text(json.dumps(hist))
