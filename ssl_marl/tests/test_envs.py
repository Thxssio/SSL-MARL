import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from ssl_marl import make_env
from ssl_marl.sim import B_X, B_Y, R_X, R_Y


@pytest.mark.parametrize("task", ["go_to_ball", "kick_to_goal"])
def test_parallel_api(task):
    env = make_env(task, seed=0)
    parallel_api_test(env, num_cycles=200)


@pytest.mark.parametrize("task", ["go_to_ball", "kick_to_goal"])
def test_multi_robot_layout(task):
    env = make_env(task, n_blue=3, n_yellow=2, seed=1)
    obs, _ = env.reset(seed=1)
    assert set(obs) == {"blue_0", "blue_1", "blue_2"}
    for a, o in obs.items():
        assert o.shape == env.observation_space(a).shape
        assert np.all(np.isfinite(o))


def test_reset_is_deterministic():
    env = make_env("go_to_ball")
    o1, _ = env.reset(seed=42)
    o2, _ = env.reset(seed=42)
    np.testing.assert_allclose(o1["blue_0"], o2["blue_0"], atol=1e-4)


def test_go_to_ball_scripted_success():
    """A simple proportional controller must reach the ball -> success and positive return."""
    env = make_env("go_to_ball", seed=3)
    obs, _ = env.reset(seed=3)
    total, info = 0.0, {}
    while env.agents:
        o = obs["blue_0"]
        bf, bl = o[7] * env.hl, o[8] * env.hl
        ang = np.arctan2(bl, bf)
        d = np.hypot(bf, bl)
        a = np.array([np.clip(bf, -1, 1), np.clip(bl, -1, 1) * 0.5, np.clip(2 * ang / env.max_w * 3, -1, 1), 0.0])
        if d < 0.5:
            a[:2] *= 0.3
        obs, r, term, trunc, info = env.step({"blue_0": a})
        total += r["blue_0"]
    assert info["blue_0"]["success"], info
    assert total > 10


def test_kick_scores_from_scripted_setup():
    """Robot just behind the ball facing the goal: kick -> goal event and positive return."""
    env = make_env("kick_to_goal", seed=0)
    env.reset(seed=0)
    env.place_ball(3.0, 0.0)
    env.place_robot(True, 0, 3.0 - 0.105, 0.0, 0.0)
    env.sim.step(0.005)
    env._read_state()
    env._on_reset()
    total, info = 0.0, {}
    while env.agents:
        _, r, _, _, info = env.step({"blue_0": np.array([0.2, 0.0, 0.0, 1.0])})
        total += r["blue_0"]
    assert info["blue_0"]["event"] == "goal_blue", info
    assert total > 10


def test_yellow_view_is_mirrored():
    env = make_env("go_to_ball", n_blue=1, n_yellow=1, control_yellow=True, seed=0)
    env.reset(seed=0)
    own_b, _, ball_b = env.team_state(True)
    own_y, opp_y, ball_y = env.team_state(False)
    assert np.isclose(ball_b[B_X], -ball_y[B_X]) and np.isclose(ball_b[B_Y], -ball_y[B_Y])
    assert np.isclose(own_b[0, R_X], -opp_y[0, R_X]) and np.isclose(own_b[0, R_Y], -opp_y[0, R_Y])


def test_perception_off_is_ground_truth():
    from ssl_marl import make_env
    a = make_env("kick_to_goal", seed=0)
    b = make_env("kick_to_goal", seed=0, perception="none")
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    assert np.allclose(oa["blue_0"], ob["blue_0"])


def test_perception_delay_lags_true_state():
    from ssl_marl import make_env
    from ssl_marl.sim import R_X
    e = make_env("go_to_ball", seed=0, perception={"delay_ms": 40})
    e.reset(seed=1)
    e.place_robot(True, 0, -2.0, 0.0, 0.0)
    e.place_ball(3.0, 2.5)
    e.sim.step(0.005)
    e._read_state()
    e._reset_perception()
    for _ in range(30):
        e.step({"blue_0": np.array([0.8, 0, 0, 0], np.float32)})
    true_x, seen_x = e._blue[0][R_X], e._seen[0][0][R_X]
    lag = true_x - seen_x
    assert 0.05 < lag < 0.12  # ~2 m/s * 40 ms = 8 cm


def test_action_history_appended_at_end():
    from ssl_marl import make_env
    e = make_env("kick_to_goal", seed=0, action_history=3)
    base = make_env("kick_to_goal", seed=0)
    assert e.observation_space("blue_0").shape[0] == base.observation_space("blue_0").shape[0] + 2 * 4
    e.reset(seed=0)
    acts = [np.full(4, v, np.float32) for v in (0.1, 0.2, 0.3)]
    for a in acts:
        obs, *_ = e.step({"blue_0": a})
    o = obs["blue_0"]
    assert np.allclose(o[19:23], 0.3)          # latest action, usual slot
    assert np.allclose(o[-8:-4], 0.2)          # a_{t-2}
    assert np.allclose(o[-4:], 0.1)            # a_{t-3}


def test_widen_inputs_keeps_outputs():
    import torch
    from ssl_marl.training.ppo import ActorCritic, widen_inputs
    torch.manual_seed(0)
    m = ActorCritic(23, 4)
    m.norm.update(torch.randn(500, 23) * 3 + 1)
    w = widen_inputs(m, 31)
    x = torch.randn(16, 23)
    xw = torch.cat([x, torch.randn(16, 8)], 1)   # whatever the new inputs are
    assert torch.allclose(m(x), w(xw), atol=1e-6)
    assert torch.allclose(m.value(x), w.value(xw), atol=1e-6)


def _kick_ball_speed(env, a3):
    """Robot drives slowly (0.5 m/s) into a ball 0.3 m ahead while kicking with value a3."""
    from ssl_marl.sim import B_VX, B_VY
    env.reset(seed=0)
    env.place_robot(True, 0, 0.0, 0.0, 0.0)
    env.place_ball(0.3, 0.0)
    env.sim.step(0.005)
    for _ in range(20):
        env.step({"blue_0": np.zeros(4, np.float32)})
    best = 0.0
    for _ in range(80):
        env.step({"blue_0": np.array([0.2, 0, 0, a3], np.float32)})
        best = max(best, float(np.hypot(env._ball[B_VX], env._ball[B_VY])))
    return best


def test_variable_kick_changes_ball_speed():
    from ssl_marl import make_env
    e = make_env("go_to_ball", seed=0, kick_mode="variable", max_steps=1000, min_spawn_dist=0.5)
    e._compute_rewards = lambda: ({"blue_0": 0.0}, False, {"blue_0": {}})  # keep the episode alive
    weak, strong = _kick_ball_speed(e, 0.1), _kick_ball_speed(e, 1.0)
    # commanded 1.55 and 6.5 m/s, plus the robot's own ~0.5 m/s
    assert 1.5 < weak < 2.7 and 6.0 < strong < 7.5, (weak, strong)


def test_speed_limit_is_sampled_and_observed():
    from ssl_marl import make_env
    e = make_env("go_to_ball", seed=0, max_v_range=(1.0, 2.0), observe_max_v=True)
    base = make_env("go_to_ball", seed=0)
    assert e.observation_space("blue_0").shape[0] == base.observation_space("blue_0").shape[0] + 1
    seen = set()
    for s in range(5):
        o, _ = e.reset(seed=s)
        assert 1.0 <= e.max_v <= 2.0
        assert np.isclose(o["blue_0"][-1], e.max_v / e.v_norm)
        seen.add(round(e.max_v, 3))
    assert len(seen) > 1


def test_dynamics_randomization_changes_robot():
    from ssl_marl import make_env
    from ssl_marl.sim import R_VX, R_VY

    def time_to(speed, spec):
        e = make_env("go_to_ball", seed=0, max_steps=1000, dynamics=spec)
        e._compute_rewards = lambda: ({"blue_0": 0.0}, False, {"blue_0": {}})
        e.reset(seed=0)
        e.place_robot(True, 0, -3.5, 0.0, 0.0)
        e.sim.step(0.005)
        for i in range(75):
            e.step({"blue_0": np.array([1, 0, 0, 0], np.float32)})
            if np.hypot(e._blue[0][R_VX], e._blue[0][R_VY]) > speed:
                return i
        return 999

    assert time_to(1.25, {"a_speedup_f": (0.5, 0.5)}) > time_to(1.25, None) + 5
