import numpy as np
import pytest

from holdstation.controllers import MPC, Drift, EdgeHold, HoldCentre, SprintReturn
from holdstation.optimal import hindsight
from holdstation.sim import DT, STEPS_PER_DAY, simulate
from holdstation.vessel import RHO, Vessel

V = Vessel()


def tide(days, mean=(0.1, 0.0), amp=0.2, n=1):
    t = np.arange(int(days * STEPS_PER_DAY)) * DT
    c = np.stack([mean[0] + amp * np.cos(2 * np.pi * t / 44714),
                  mean[1] + amp * np.sin(2 * np.pi * t / 44714)], -1)
    return np.repeat(c[:, None], n, 1), np.zeros((len(t), n, 2))


def test_power_matches_hand_calculation():
    # 1 m/s in still air: thrust = 0.5*rho*0.1 = 51.25 N, disk term T/(2 rho A) = 0.25
    expected = 51.25 * (0.5 + np.sqrt(0.25 + 0.25)) / 0.55
    assert V.power([1.0, 0.0], [0.0, 0.0]) == pytest.approx(expected, rel=1e-6)


def test_motor_off_costs_nothing_in_any_wind():
    assert V.power([0.0, 0.0], [12.0, -5.0]) < 1e-3


def test_holding_against_wind_takes_the_wind_force():
    # With the hull still in the water, thrust equals the wind force.
    lee = V.leeway * 8.0
    thrust = 0.5 * RHO * V.drag_area * lee**2
    expected = thrust * np.sqrt(thrust / (2 * RHO * V.disk_area)) / V.efficiency
    assert V.power([-lee, 0], [8.0, 0]) == pytest.approx(expected, rel=1e-3)


def test_drift_moves_with_current_and_leeway():
    current = np.full((12, 1, 2), 0.1)
    wind = np.zeros((12, 1, 2)); wind[..., 0] = 10.0
    r = simulate(Drift(), current, wind, 1000.0)
    assert r.pos[-1, 0] == pytest.approx([(0.1 + 0.3) * 3600, 0.1 * 3600])


@pytest.mark.parametrize("ctrl", [HoldCentre(), SprintReturn(0.8), EdgeHold(), MPC()])
def test_controllers_stay_in_range(ctrl):
    current, wind = tide(6)
    r = simulate(ctrl, current, wind, 1000.0)
    assert r.in_range[0] > 0.99


@pytest.mark.parametrize("ctrl", [HoldCentre(), EdgeHold(), MPC()])
@pytest.mark.parametrize("radius", [500.0, 2000.0])
def test_nothing_beats_hindsight(ctrl, radius):
    current, wind = tide(6)
    wind[..., 0] = 7.0
    r = simulate(ctrl, current, wind, radius)
    pos, power, _ = hindsight(current[:, 0], wind[:, 0], radius, V)
    assert np.hypot(*pos.T).max() <= radius
    if r.in_range[0] == 1.0:
        assert power.mean() <= r.power.mean() * 1.001


def test_hindsight_steady_current_has_known_answer():
    # Over a long run in a steady current the best plan is to motor at a
    # constant speed, slowed only by spreading 1 radius of drift over the run.
    n = 20 * STEPS_PER_DAY
    c = np.tile([0.3, 0.0], (n, 1))
    _, power, settled = hindsight(c, np.zeros_like(c), 1000.0, V)
    w = 0.3 - 1000.0 / (n * DT)
    assert power.mean() == pytest.approx(V.power([-w, 0], [0, 0]), rel=0.01)
    assert settled


def test_wide_circle_rides_a_pure_tide_for_free():
    current, wind = tide(6, mean=(0, 0))
    _, power, _ = hindsight(current[:, 0], wind[:, 0], 5000.0, V)
    assert power.mean() < 0.05


def test_controllers_do_not_see_the_future():
    # Changing currents after step k must not change any action up to step k.
    a, wind = tide(5)
    b = a.copy(); b[800:] += 0.5
    for ctrl in (HoldCentre(), SprintReturn(), EdgeHold(), MPC()):
        ra, rb = simulate(ctrl, a, wind, 800.0), simulate(ctrl, b, wind, 800.0)
        np.testing.assert_allclose(ra.pos[:801], rb.pos[:801])


def test_rl_memory_and_env_run():
    torch = pytest.importorskip("torch")
    from holdstation.rl import Agent, Env, RLHold

    current, wind = tide(40, n=3)
    env = Env(current, wind, 16, np.random.default_rng(0), EdgeHold())
    for _ in range(50):
        r, _, _ = env.step(np.zeros((16, 2)))
        assert np.isfinite(r).all()
    # An untrained agent adds nothing, so it must match EdgeHold exactly.
    a = simulate(RLHold(Agent()), current[:600], wind[:600], 700.0)
    b = simulate(EdgeHold(), current[:600], wind[:600], 700.0)
    np.testing.assert_allclose(a.pos, b.pos)


def test_rl_agent_does_not_see_the_future():
    torch = pytest.importorskip("torch")
    from holdstation.rl import Agent, RLHold

    torch.manual_seed(0)
    agent = Agent()
    torch.nn.init.normal_(agent.pi[-1].weight, std=0.1)
    a, wind = tide(5)
    b = a.copy(); b[800:] += 0.5
    ra, rb = (simulate(RLHold(agent), c, wind, 800.0) for c in (a, b))
    np.testing.assert_allclose(ra.pos[:801], rb.pos[:801])


def test_training_env_matches_the_test_time_wrapper():
    """Same site, start and policy must give the same track in both code paths."""
    torch = pytest.importorskip("torch")
    from holdstation import rl

    torch.manual_seed(1)
    agent = rl.Agent()
    torch.nn.init.normal_(agent.pi[-1].weight, std=0.1)
    current, wind = tide(40, n=1)
    current += np.random.default_rng(0).normal(0, 0.02, current.shape)
    wind[..., 0] = 5.0
    env = rl.Env(current, wind, 4, np.random.default_rng(0), EdgeHold())
    env._restart(np.arange(4))
    env.pos[:] = 0.0
    # The simulator has no sample before its first step and repeats that one.
    # Do the same here so both paths start from identical history.
    t0, steps, track = env.t[0], 60 * rl.HOLD, []
    current[t0 - 1], wind[t0 - 1] = current[t0], wind[t0]
    env.memory.reset(np.arange(4), env._drift(env.t - 1))
    env._observe(push=False)
    env.left[1:] = rl.HOLD * np.array([5, 9, 20])  # neighbours restart mid-run
    c, w = current[t0 : t0 + steps], wind[t0 : t0 + steps]
    radius = env.radius[0]
    for _ in range(60):
        with torch.no_grad():
            env.step(agent.pi(env.x).numpy())
        track.append(env.pos[0].copy())
    r = simulate(rl.RLHold(agent), c, w, radius)
    np.testing.assert_allclose(np.array(track), r.pos[rl.HOLD :: rl.HOLD, 0], atol=0.5)


def test_hindsight_agrees_with_a_direct_solve():
    """Starting from coarse grids must not change the answer, only the time."""
    rng = np.random.default_rng(3)
    t = np.arange(3 * STEPS_PER_DAY) * DT / 3600
    tide = 0.3 * np.stack([np.cos(2 * np.pi * t / 12.42), np.sin(2 * np.pi * t / 12.42)], 1)
    slow = np.interp(t, np.arange(0, 80, 8), rng.normal(0, 0.2, 10))[:, None]
    current, wind = tide + slow, np.zeros((len(t), 2))
    _, quick, a = hindsight(current, wind, 4000.0, V)
    _, direct, b = hindsight(current, wind, 4000.0, V, coarsen=(), iters=4000, tol=1e-7)
    assert a and b
    assert quick.mean() == pytest.approx(direct.mean(), rel=0.005)
