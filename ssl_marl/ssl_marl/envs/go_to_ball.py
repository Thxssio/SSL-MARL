"""Task 1 - go to the ball.

One blue robot (Div B field) must drive to the ball and get it on its dribbler.
Success = ball at the dribbler (geometric check or IR sensor) -> +success_bonus, episode ends.

Moving ball (``ball_speed_range``): the ball starts rolling in a random direction, so the
robot has to intercept it. If the ball leaves the field first the episode ends as a failure
(-``out_penalty``). The default (0, 0) is the original static-ball task.

Reward (dense, potential based, so it does not change the optimal policy):
    + w_dist  * (d_prev - d)                 approach the ball
    + w_face  * (cos_err - cos_err_prev)     turn the dribbler towards the ball
    - w_energy * |a|^2                       smooth / economic commands
    + success_bonus on success
"""
from __future__ import annotations

import numpy as np

from ..geometry import to_local
from ..sim import B_X, B_Y, R_TH, R_X, R_Y
from .base import SSLBaseEnv


class GoToBallEnv(SSLBaseEnv):
    metadata = {**SSLBaseEnv.metadata, "name": "ssl_go_to_ball_v0"}

    def __init__(self, n_blue: int = 1, n_yellow: int = 0, max_steps: int = 400,
                 w_dist: float = 10.0, w_face: float = 1.0, w_energy: float = 0.002,
                 success_bonus: float = 10.0, min_spawn_dist: float = 0.5,
                 ball_speed_range: tuple[float, float] = (0.0, 0.0), ball_keep_inside: bool = True,
                 out_penalty: float = 2.0, **kw):
        super().__init__(n_blue=n_blue, n_yellow=n_yellow, max_steps=max_steps, **kw)
        self.w_dist, self.w_face, self.w_energy = w_dist, w_face, w_energy
        self.success_bonus = success_bonus
        self.min_spawn_dist = min_spawn_dist
        self.ball_speed_range = tuple(ball_speed_range)
        self.ball_keep_inside = ball_keep_inside
        self.out_penalty = out_penalty

    # ------------------------------------------------------------------ scene
    def _reset_scene(self, rng, options):
        ball = self.random_point(rng, margin=0.3)
        bv = self.random_ball_velocity(rng, ball, options.get("ball_speed_range", self.ball_speed_range),
                                       keep_inside=self.ball_keep_inside)
        self.place_ball(ball[0], ball[1], bv[0], bv[1])
        taken = [ball]
        for i in range(self.n_blue):
            p = self._free_point(rng, taken)
            taken.append(p)
            self.place_robot(True, i, p[0], p[1], rng.uniform(-np.pi, np.pi))
        for i in range(self.n_yellow):  # static obstacles, if any
            p = self._free_point(rng, taken)
            taken.append(p)
            self.place_robot(False, i, p[0], p[1], rng.uniform(-np.pi, np.pi))

    def _free_point(self, rng, taken, tries=100):
        for _ in range(tries):
            p = self.random_point(rng, margin=0.3)
            if all(np.hypot(*(p - q)) > self.min_spawn_dist for q in taken):
                return p
        return p

    # ----------------------------------------------------------------- reward
    def _ball_metrics(self, robot, ball):
        f, l = to_local(ball[B_X] - robot[R_X], ball[B_Y] - robot[R_Y], robot[R_TH])
        d = float(np.hypot(f, l))
        return d, float(f / max(d, 1e-6))  # distance, cos(angle between heading and ball)

    def _on_reset(self):
        self._prev_metrics = {
            i: self._ball_metrics(self._blue[i], self._ball) for i in range(self.n_blue)
        }

    def _compute_rewards(self):
        rewards, infos = {}, {}
        success = False
        for i in range(self.n_blue):
            agent = f"blue_{i}"
            r = self._blue[i]
            d, c = self._ball_metrics(r, self._ball)
            d0, c0 = self._prev_metrics[i]
            self._prev_metrics[i] = (d, c)
            a = self._last_action[agent]
            rew = self.w_dist * (d0 - d) + self.w_face * (c - c0) - self.w_energy * float(a @ a)
            got = self.has_ball(r, self._ball)
            if got:
                rew += self.success_bonus
                success = True
            rewards[agent] = rew
            infos[agent] = {"dist_ball": d}
        event = None if success else self.ball_event()
        if event is not None:  # ball left the field (or rolled into a goal) before we got it
            for agent in rewards:
                rewards[agent] -= self.out_penalty
        for agent in rewards:
            infos[agent]["success"] = success
            infos[agent]["event"] = event or ("got_ball" if success else "")
        return rewards, success or event is not None, infos

    def _render_overlay(self):
        return {"text": f"t={self._t * self.control_dt:4.2f}s"}
