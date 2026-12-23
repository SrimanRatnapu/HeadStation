"""PPO agent that adjusts EdgeHold.

Every 30 minutes the policy picks a velocity correction that is added to
EdgeHold's output. The correction starts at zero, so training starts from the
simple controller and any gap between the two is what learning added. Like the
other controllers, the policy sees only position, recent drift and wind.
"""
import numpy as np
import torch
from torch import nn

from .controllers import EdgeHold
from .sim import DT, STEPS_PER_DAY, Observation
from .vessel import Vessel

HOLD = int(1800 / DT)  # simulator steps per policy action
LAGS_H = (1, 3, 6, 9, 12, 18, 24)
N_OBS = 2 + 1 + 1 + 2 + 2 + 2 + 2 * len(LAGS_H) + 2
CURRENT_SCALE = (0.7, 2.0)  # training currents are multiplied by a random factor
RESIDUAL = 0.4  # largest correction per axis, m/s
_PER_HOUR = int(3600 / DT)
_BUF = max(LAGS_H) * _PER_HOUR + 1


class Memory:
    """Rolling drift history and the policy's input features."""

    def __init__(self, n):
        self.buf, self.at = np.zeros((_BUF, n, 2), np.float32), 0
        self.sum = np.zeros((n, 2))
        self.count = np.zeros((n, 1), int)

    def reset(self, idx, drift):
        """Fill history with the first measured drift, so nothing is invented."""
        self.buf[:, idx] = drift[idx]
        self.sum[idx], self.count[idx] = drift[idx], 1

    def push(self, drift):
        self.at = (self.at - 1) % _BUF  # ring buffer, newest first
        self.buf[self.at] = drift
        # Running mean over at most ~3 days separates mean flow from tides.
        self.count = np.minimum(self.count + 1, 72 * _PER_HOUR)
        self.sum += (drift - self.sum) / self.count

    def features(self, obs, radius, base):
        r = np.hypot(obs.pos[:, 0], obs.pos[:, 1])
        lags = [self.buf[(self.at + h * _PER_HOUR) % _BUF] / 0.3 for h in LAGS_H]
        x = np.concatenate([
            np.clip(obs.pos / radius[:, None], -2, 2),
            np.clip(r / radius, 0, 2)[:, None],
            np.log(radius / 1000.0)[:, None],
            obs.drift / 0.3, obs.wind / 10.0, base / 0.3, *lags, self.sum / 0.3,
        ], 1)
        return torch.as_tensor(np.clip(x, -5, 5), dtype=torch.float32)


def mlp(out):
    return nn.Sequential(nn.Linear(N_OBS, 96), nn.Tanh(), nn.Linear(96, 96),
                         nn.Tanh(), nn.Linear(96, out))


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi, self.v = mlp(2), mlp(1)
        nn.init.zeros_(self.pi[-1].weight)
        nn.init.zeros_(self.pi[-1].bias)
        self.log_std = nn.Parameter(torch.full((2,), -3.0))

    def dist(self, x):
        return torch.distributions.Normal(self.pi(x), self.log_std.exp())


def correction(a):
    return RESIDUAL * np.tanh(a)


class RLHold:
    """Controller wrapper for a trained agent, for use with sim.simulate."""

    def __init__(self, agent, base=None):
        self.agent, self.base = agent, base or EdgeHold()

    def reset(self, n, radius, vessel):
        self.radius = radius
        self.base.reset(n, radius, vessel)
        self.memory = Memory(n)

    def act(self, obs):
        if obs.step == 0:
            self.memory.reset(slice(None), obs.drift)
        else:
            self.memory.push(obs.drift)
        base = self.base.act(obs)
        if obs.step % HOLD == 0:
            x = self.memory.features(obs, self.radius, base)
            with torch.no_grad():
                self.extra = correction(self.agent.pi(x).numpy())
        return base + self.extra


class Env:
    """Endless training environment over random sites, start times and radii."""

    EPISODE = 14 * STEPS_PER_DAY  # simulator steps
    OUT_COST = 200.0  # W-equivalent charged while out of range

    def __init__(self, current, wind, n, rng, base, vessel=Vessel(), scale=(1.0, 1.0)):
        self.c, self.w, self.n, self.rng = current, wind, n, rng
        self.vessel, self.base = vessel, base
        self.radius, self.gain, self.scale = np.ones(n), np.ones((n, 1)), scale
        self.base.reset(n, self.radius, vessel)
        self.pos = np.zeros((n, 2))
        self.site, self.t, self.left = (np.zeros(n, int) for _ in range(3))
        self.memory = Memory(n)
        self._restart(np.arange(n))
        self.left = rng.integers(HOLD, self.EPISODE, n)
        self._observe(push=False)

    def _restart(self, idx):
        k = len(idx)
        self.site[idx] = self.rng.integers(self.c.shape[1], size=k)
        self.t[idx] = self.rng.integers(1, len(self.c) - self.EPISODE - HOLD, k)
        # Scaling the currents teaches the agent stronger and weaker years.
        self.gain[idx] = self.rng.uniform(*self.scale, (k, 1))
        self.radius[idx] = 500.0 * 8 ** self.rng.random(k)
        self.base.radius = self.radius[:, None]
        # Start anywhere in the circle so the edge is well sampled.
        ang, frac = 2 * np.pi * self.rng.random(k), np.sqrt(self.rng.random(k))
        self.pos[idx] = (frac * self.radius[idx])[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        self.left[idx] = self.EPISODE
        self.memory.reset(idx, self._drift(self.t - 1))

    def _drift(self, t):
        return self.gain * self.c[t, self.site] + self.vessel.leeway * self.w[t, self.site]

    def _observe(self, push=True):
        """Refresh the observation. Pass push=False if no time has passed."""
        t = self.t - 1
        self.obs = Observation(0, self.pos, self._drift(t), self.w[t, self.site])
        if push:
            self.memory.push(self.obs.drift)
        self.base_w = self.base.act(self.obs)
        self.x = self.memory.features(self.obs, self.radius, self.base_w)

    def step(self, a):
        extra, reward = correction(a), np.zeros(self.n)
        for k in range(HOLD):
            w = self.vessel.limit(self.base_w + extra)
            wind = self.w[self.t, self.site]
            p = self.vessel.power(w, wind)
            self.pos = self.pos + (self._drift(self.t) + w) * DT
            r = np.hypot(self.pos[:, 0], self.pos[:, 1]) / self.radius
            out = (r > 1) * (1 + np.clip(r - 1, 0, 1))
            reward -= (p + self.OUT_COST * out) / HOLD
            self.t += 1
            self._observe()
        self.left -= HOLD
        final_x = self.x
        done = self.left < HOLD
        if done.any():
            self._restart(np.flatnonzero(done))
            self._observe(push=False)
        return reward / 20.0, done, final_x


def train(current, wind, base, seed=0, iters=300, n=768, horizon=48, gamma=0.995,
          lam=0.95, log=print):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = Env(current, wind, n, np.random.default_rng(seed), base, scale=CURRENT_SCALE)
    agent = Agent()
    opt = torch.optim.Adam(agent.parameters(), lr=3e-4)
    history = []
    for it in range(iters):
        for g in opt.param_groups:
            g["lr"] = 3e-4 * (1 - it / iters) + 1e-5
        xs, acts, logps, rews, dones, vals, nexts = ([] for _ in range(7))
        with torch.no_grad():
            for _ in range(horizon):
                x = env.x
                d = agent.dist(x)
                a = d.sample()
                r, done, final_x = env.step(a.numpy())
                xs.append(x); acts.append(a); logps.append(d.log_prob(a).sum(-1))
                vals.append(agent.v(x)[:, 0]); nexts.append(agent.v(final_x)[:, 0])
                rews.append(torch.as_tensor(r, dtype=torch.float32))
                dones.append(torch.as_tensor(done))
            adv, last = [None] * horizon, torch.zeros(n)
            for t in reversed(range(horizon)):
                # Episodes end by time limit only, so always bootstrap.
                delta = rews[t] + gamma * nexts[t] - vals[t]
                last = delta + gamma * lam * (~dones[t]) * last
                adv[t] = last
        X, A, L, G = (torch.cat(z) for z in (xs, acts, logps, adv))
        R = G + torch.cat(vals)
        G = (G - G.mean()) / (G.std() + 1e-8)
        for _ in range(4):
            for b in torch.randperm(len(X)).split(4096):
                d = agent.dist(X[b])
                ratio = (d.log_prob(A[b]).sum(-1) - L[b]).exp()
                pg = -torch.min(ratio * G[b], ratio.clamp(0.8, 1.2) * G[b]).mean()
                vf = (agent.v(X[b])[:, 0] - R[b]).pow(2).mean()
                loss = pg + 0.5 * vf
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
        history.append(float(torch.stack(rews).mean()) * 20)
        if it % 20 == 0 or it == iters - 1:
            log(f"seed {seed} iter {it} reward {history[-1]:.2f} W-eq std {agent.log_std.exp().mean():.3f}")
    return agent, history
