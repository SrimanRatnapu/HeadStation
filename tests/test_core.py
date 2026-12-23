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
    _, power, gap = hindsight(c, np.zeros_like(c), 1000.0, V)
    w = 0.3 - 1000.0 / (n * DT)
    assert power.mean() == pytest.approx(V.power([-w, 0], [0, 0]), rel=0.01)
    assert gap < 0.01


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
