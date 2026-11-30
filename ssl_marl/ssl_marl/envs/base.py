"""Base PettingZoo ParallelEnv on top of the ER-Force simulator (SSL Division B by default).

Conventions
-----------
* Every controlled team sees the world in its own *team frame*: it always attacks
  towards +x. (blue attacks +x in the world frame, yellow attacks -x and gets a mirrored view.)
* Agents are named ``blue_<id>`` / ``yellow_<id>``.
* Action per agent (Box[-1, 1]):
      [forward, left, angular, kick]            (+ [dribbler] if ``use_dribbler``)
  forward/left are scaled by ``max_v`` (m/s) and clipped to a norm of ``max_v``,
  angular by ``max_w`` (rad/s); kick > 0 fires the kicker
  (it only actually kicks when the ball is at the dribbler and the cap is charged):
      kick_mode="fixed"    -> always ``kick_speed`` m/s
      kick_mode="variable" -> kick in (0, 1] maps linearly to ``kick_range`` m/s
  ``kick_speed_noise`` (relative std) perturbs the speed the kicker really delivers.
* Speed limit: ``max_v_range`` draws a new limit per episode (e.g. 1.5 m/s as in STOP);
  with ``observe_max_v`` the policy gets it as an input, so one network serves all limits.
  Velocities in the observation are always normalised by the constructor's ``max_v``.
* Observation per agent: egocentric features, see ``_observe``. The layout only depends on
  (team sizes, action dim), so policies can be transferred between tasks with equal layout.
* Team-level events (goal, ball out, timeout) end the episode for all agents.

Subclasses implement ``_reset_scene`` and ``_compute_rewards``.
"""
from __future__ import annotations

import functools
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from ..geometry import to_local, wrap_angle
from ..perception import Perception
from ..sim import (B_VX, B_VY, B_X, B_Y, B_Z, R_IR, R_TH, R_VX, R_VY, R_W, R_X, R_Y,
                   SimCore)


class SSLBaseEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "ssl_base_v0", "render_fps": 50}

    def __init__(
        self,
        n_blue: int = 1,
        n_yellow: int = 0,
        control_yellow: bool = False,
        control_dt: float = 0.02,
        max_steps: int = 400,
        geometry: str = "2023B",
        realism: str = "None",
        max_v: float = 2.5,
        max_w: float = 6.0,
        kick_speed: float = 5.0,
        use_dribbler: bool = False,
        dribbler_rpm: float = 1000.0,
        render_mode: str | None = None,
        seed: int | None = None,
        perception=None,
        action_history: int = 1,
        kick_mode: str = "fixed",
        kick_range: tuple[float, float] = (1.0, 6.5),
        kick_speed_noise: float = 0.0,
        max_v_range: tuple[float, float] | None = None,
        observe_max_v: bool = False,
        dynamics=None,
    ):
        self.n_blue, self.n_yellow = n_blue, n_yellow
        self.control_yellow = control_yellow
        self.control_dt = control_dt
        self.max_steps = max_steps
        self.max_v, self.max_w = max_v, max_w
        self.v_norm = max_v                 # fixed normaliser for observed velocities
        self.max_v_range = tuple(max_v_range) if max_v_range else None
        self.observe_max_v = observe_max_v
        self.kick_speed = kick_speed
        if kick_mode not in ("fixed", "variable"):
            raise ValueError("kick_mode must be 'fixed' or 'variable'")
        self.kick_mode = kick_mode
        self.kick_range = tuple(kick_range)
        self.kick_speed_noise = kick_speed_noise
        self.use_dribbler = use_dribbler
        self.dribbler_rpm = dribbler_rpm
        self.render_mode = render_mode

        self.sim = SimCore(geometry, realism, n_blue, n_yellow, 0 if seed is None else seed, False)
        f = self.sim.field()
        self.field = f
        self.hl, self.hw = f["length"] / 2, f["width"] / 2  # half length / half width
        self.goal_hw = f["goal_width"] / 2
        self.robot_r, self.ball_r = f["robot_radius"], f["ball_radius"]

        self.possible_agents = [f"blue_{i}" for i in range(n_blue)]
        if control_yellow:
            self.possible_agents += [f"yellow_{i}" for i in range(n_yellow)]
        self.agents: list[str] = []
        self.act_dim = 5 if use_dribbler else 4
        # how many past actions the policy sees: the latest sits in its usual slot, older
        # ones are appended at the END of the observation (old checkpoints stay compatible)
        if action_history < 1:
            raise ValueError("action_history must be >= 1")
        self.action_history = action_history
        self._obs_dim = {a: self._obs_size(a) for a in self.possible_agents}

        self._rng = np.random.default_rng(seed)
        self._renderer = None
        self._t = 0
        self._last_action = {a: np.zeros(self.act_dim, np.float32) for a in self.possible_agents}
        self._older_actions = {a: np.zeros((action_history - 1, self.act_dim), np.float32)
                               for a in self.possible_agents}
        self._blue = np.zeros((n_blue, 10), np.float32)
        self._yellow = np.zeros((n_yellow, 10), np.float32)
        self._ball = np.zeros(6, np.float32)
        # robot model drawn per episode (None = default ER-Force robot, never rebuilt)
        self._dynamics = None
        if dynamics is not None:
            from ..dynamics import DynamicsRandomizer
            self._dynamics = DynamicsRandomizer(dynamics, SimCore.default_specs())
            if not self._dynamics.enabled:
                self._dynamics = None
        # what the policy sees (vision + tracker model); rewards always use the true state
        self._perception = Perception(perception, control_dt)
        self._seen = (self._blue, self._yellow, self._ball)

    # ------------------------------------------------------------------ spaces
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Box(-np.inf, np.inf, shape=(self._obs_dim[agent],), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Box(-1.0, 1.0, shape=(self.act_dim,), dtype=np.float32)

    def _obs_size(self, agent: str) -> int:
        blue = agent.startswith("blue")
        n_team = self.n_blue if blue else self.n_yellow
        n_opp = self.n_yellow if blue else self.n_blue
        return (4 + 3 + 8 + 4 + self.act_dim + 4 * (n_team - 1) + 4 * n_opp
                + (self.action_history - 1) * self.act_dim
                + (1 if self.observe_max_v else 0))

    # -------------------------------------------------------------- PettingZoo
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.sim.seed(int(seed) & 0xFFFFFFFF)
        self.agents = list(self.possible_agents)
        self._t = 0
        if self.max_v_range is not None:
            self.max_v = float(self._rng.uniform(*self.max_v_range))
        if self._dynamics is not None:  # rebuild the robots with a new model, before the scene
            if self.n_blue:
                self.sim.set_team_specs(True, self._dynamics.sample(self._rng))
            if self.n_yellow:
                self.sim.set_team_specs(False, self._dynamics.sample(self._rng))
        for a in self.possible_agents:
            self._last_action[a][:] = 0
            self._older_actions[a][:] = 0
        # stop everything that may still be moving from the previous episode
        self._send_zero_commands()
        self._reset_scene(self._rng, options or {})
        self.sim.step(0.005)  # teleports are applied during the next tick
        self._read_state()
        self._prev_blue, self._prev_yellow, self._prev_ball = self._blue, self._yellow, self._ball
        self._reset_perception()
        self._on_reset()
        obs = {a: self._observe(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        if self.render_mode == "human":
            self.render()
        return obs, infos

    def step(self, actions: dict[str, np.ndarray]):
        if not self.agents:
            raise RuntimeError("step() called on a finished episode, call reset()")
        blue_cmd = np.zeros((self.n_blue, 6), np.float32)
        yellow_cmd = np.zeros((self.n_yellow, 6), np.float32)
        scripted = self._scripted_commands()
        if scripted is not None:
            blue_s, yellow_s = scripted
            if blue_s is not None:
                blue_cmd[:] = blue_s
            if yellow_s is not None:
                yellow_cmd[:] = yellow_s
        for agent, act in actions.items():
            team, idx = agent.split("_")
            a = np.clip(np.asarray(act, np.float32), -1.0, 1.0)
            if self.action_history > 1:  # shift: [a_{t-1}, a_{t-2}, ...] <- previous latest
                self._older_actions[agent] = np.roll(self._older_actions[agent], 1, axis=0)
                self._older_actions[agent][0] = self._last_action[agent]
            self._last_action[agent] = a
            (blue_cmd if team == "blue" else yellow_cmd)[int(idx)] = self._action_to_command(a)
        if self.n_blue:
            self.sim.set_commands(True, blue_cmd)
        if self.n_yellow:
            self.sim.set_commands(False, yellow_cmd)

        self._prev_blue, self._prev_yellow, self._prev_ball = self._blue, self._yellow, self._ball
        self.sim.step(self.control_dt)
        self._read_state()
        self._seen = self._perception.update(self._blue, self._yellow, self._ball)
        self._t += 1

        rewards, terminated, infos = self._compute_rewards()
        truncated = (not terminated) and self._t >= self.max_steps
        obs = {a: self._observe(a) for a in self.agents}
        terms = {a: terminated for a in self.agents}
        truncs = {a: truncated for a in self.agents}
        rewards = {a: float(rewards.get(a, 0.0)) for a in self.agents}
        infos = {a: infos.get(a, {}) for a in self.agents}
        if terminated or truncated:
            self.agents = []
        if self.render_mode == "human":
            self.render()
        return obs, rewards, terms, truncs, infos

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..render import FieldRenderer
            self._renderer = FieldRenderer(self.field, human=self.render_mode == "human",
                                           fps=self.metadata["render_fps"])
        return self._renderer.draw(self._blue, self._yellow, self._ball, self._render_overlay())

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------ subclass API
    def _reset_scene(self, rng: np.random.Generator, options: dict) -> None:
        """Teleport robots and ball (world frame). Must place every robot."""
        raise NotImplementedError

    def _on_reset(self) -> None:
        """Called after the scene was applied and the state read (init potentials here)."""

    def _compute_rewards(self) -> tuple[dict[str, float], bool, dict[str, dict]]:
        """Returns (rewards per agent, team-level termination, infos per agent)."""
        raise NotImplementedError

    def _scripted_commands(self):
        """Optional commands for uncontrolled robots: (blue (n,6) | None, yellow (n,6) | None)."""
        return None

    def _render_overlay(self) -> dict[str, Any]:
        return {}

    # ---------------------------------------------------------------- helpers
    def _action_to_command(self, a: np.ndarray) -> np.ndarray:
        v = a[:2] * self.max_v
        n = float(np.hypot(v[0], v[1]))
        if n > self.max_v:
            v *= self.max_v / n
        kick = 0.0
        if a[3] > 0:
            if self.kick_mode == "fixed":
                kick = self.kick_speed
            else:
                lo, hi = self.kick_range
                kick = lo + float(a[3]) * (hi - lo)
            if self.kick_speed_noise > 0:
                kick *= 1.0 + self._rng.normal(0.0, self.kick_speed_noise)
            kick = float(np.clip(kick, 0.3, 6.5))   # SSL rule: ball speed <= 6.5 m/s
        drib = self.dribbler_rpm if (self.use_dribbler and a[4] > 0) else 0.0
        return np.array([v[0], v[1], a[2] * self.max_w, kick, 0.0, drib], np.float32)

    def _send_zero_commands(self):
        if self.n_blue:
            self.sim.set_commands(True, np.zeros((self.n_blue, 6), np.float32))
        if self.n_yellow:
            self.sim.set_commands(False, np.zeros((self.n_yellow, 6), np.float32))

    def _read_state(self):
        self._blue = self.sim.robots(True)
        self._yellow = self.sim.robots(False)
        self._ball = self.sim.ball()

    def place_robot(self, blue: bool, idx: int, x: float, y: float, theta: float, present: bool = True):
        self.sim.teleport_robot(blue, idx, float(x), float(y), float(theta), 0.0, 0.0, present)

    def park_robot(self, blue: bool, idx: int):
        """Move an unused robot off the field (next to the touch line, outside play)."""
        side = 1.0 if blue else -1.0
        self.place_robot(blue, idx, side * (0.4 + 0.25 * idx), -(self.hw + self.field["boundary_width"] * 0.5), 0.0)

    def place_ball(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0):
        self.sim.teleport_ball(float(x), float(y), 0.0, float(vx), float(vy), 0.0)

    def random_ball_velocity(self, rng, pos, speed_range, margin=0.3, keep_inside=True):
        """Random rolling velocity for a ball at `pos` that (roughly) stops inside the field.

        Direction is uniform; the speed is drawn from `speed_range` and capped so the
        estimated rolling distance (~0.7 * v^2 m in the ER-Force sim: a short sliding phase
        then ~0.35 m/s^2 rolling friction) fits before the field lines (minus `margin`).
        With keep_inside=False the speed is not capped (the ball may leave the field).
        """
        lo, hi = speed_range
        if hi <= 0:
            return np.zeros(2)
        ang = rng.uniform(-np.pi, np.pi)
        d = np.array([np.cos(ang), np.sin(ang)])
        lims = []  # distance along d to the shrunk field box
        for k, half in ((0, self.hl - margin), (1, self.hw - margin)):
            if abs(d[k]) > 1e-6:
                lims.append(((half if d[k] > 0 else -half) - pos[k]) / d[k])
        room = max(0.0, min(lims))
        v = rng.uniform(lo, hi)
        if keep_inside:
            v = min(v, np.sqrt(room / 0.7))
        return d * v

    def random_point(self, rng, margin=0.3, x_range=None, y_range=None):
        xr = x_range or (-self.hl + margin, self.hl - margin)
        yr = y_range or (-self.hw + margin, self.hw - margin)
        return np.array([rng.uniform(*xr), rng.uniform(*yr)])

    # team frame: blue unchanged, yellow mirrored (rotated by pi) so everyone attacks +x
    def _reset_perception(self):
        """Restart the vision/tracker model from the current true state (after reset/teleport)."""
        self._seen = self._perception.reset(self._rng, self._blue, self._yellow, self._ball)

    def team_state(self, blue: bool, seen: bool = False):
        """State in the team frame. seen=True returns the perceived state (what the policy observes)."""
        b, y, ball = self._seen if seen else (self._blue, self._yellow, self._ball)
        own = (b if blue else y).copy()
        opp = (y if blue else b).copy()
        ball = ball.copy()
        if not blue:
            for arr in (own, opp):
                arr[:, [R_X, R_Y, R_VX, R_VY]] *= -1
                arr[:, R_TH] = wrap_angle(arr[:, R_TH] + np.pi)
            ball[[B_X, B_Y, B_VX, B_VY]] *= -1
        return own, opp, ball

    def ball_at_dribbler(self, robot: np.ndarray, ball: np.ndarray) -> bool:
        """Geometric check: ball touching the dribbler (front) of the robot."""
        f, l = to_local(ball[B_X] - robot[R_X], ball[B_Y] - robot[R_Y], robot[R_TH])
        return bool(0.05 < f < self.robot_r + self.ball_r + 0.03 and abs(l) < 0.04 and ball[B_Z] < 0.05)

    def has_ball(self, robot: np.ndarray, ball: np.ndarray) -> bool:
        return self.ball_at_dribbler(robot, ball) or robot[R_IR] > 0.5

    def ball_event(self) -> str | None:
        """World-frame ball events: 'goal_blue' (ball in +x goal, blue scored),
        'goal_yellow' (ball in -x goal), 'out' (left the field elsewhere) or None."""
        x, y = self._ball[B_X], self._ball[B_Y]
        if abs(x) > self.hl + self.ball_r:
            if abs(y) < self.goal_hw:
                return "goal_blue" if x > 0 else "goal_yellow"
            return "out"
        if abs(y) > self.hw + self.ball_r:
            return "out"
        return None

    # ------------------------------------------------------------- observation
    def _observe(self, agent: str) -> np.ndarray:
        team, idx = agent.split("_")
        idx = int(idx)
        own, opp, ball = self.team_state(team == "blue", seen=True)
        r = own[idx]
        th = r[R_TH]
        hl, mv, mw = self.hl, self.v_norm, self.max_w
        o = []
        o += [r[R_X] / hl, r[R_Y] / self.hw, np.sin(th), np.cos(th)]
        vf, vl = to_local(r[R_VX], r[R_VY], th)
        o += [vf / mv, vl / mv, r[R_W] / mw]
        bf, bl = to_local(ball[B_X] - r[R_X], ball[B_Y] - r[R_Y], th)
        bvf, bvl = to_local(ball[B_VX], ball[B_VY], th)
        d = np.hypot(bf, bl)
        ang = np.arctan2(bl, bf)
        o += [bf / hl, bl / hl, bvf / 5.0, bvl / 5.0, d / hl, np.sin(ang), np.cos(ang),
              1.0 if self.has_ball(r, ball) else 0.0]
        gf, gl = to_local(self.hl - r[R_X], 0.0 - r[R_Y], th)
        of, ol = to_local(-self.hl - r[R_X], 0.0 - r[R_Y], th)
        o += [gf / hl, gl / hl, of / hl, ol / hl]
        o += list(self._last_action[agent])
        for j in range(len(own)):
            if j == idx:
                continue
            o += self._rel_features(r, own[j])
        for j in range(len(opp)):
            o += self._rel_features(r, opp[j])
        o += list(self._older_actions[agent].ravel())
        if self.observe_max_v:
            o.append(self.max_v / self.v_norm)
        return np.asarray(o, np.float32)

    def _rel_features(self, me, other):
        th = me[R_TH]
        pf, pl = to_local(other[R_X] - me[R_X], other[R_Y] - me[R_Y], th)
        vf, vl = to_local(other[R_VX] - me[R_VX], other[R_VY] - me[R_VY], th)
        return [pf / self.hl, pl / self.hl, vf / self.v_norm, vl / self.v_norm]
