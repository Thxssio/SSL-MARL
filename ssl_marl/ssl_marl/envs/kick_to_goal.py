"""Task 2 - go to the ball and kick it into the opponent goal (+x).

One blue robot, empty field (optionally a static yellow keeper later).
Episode ends on: goal (+goal_bonus), own goal (-goal_bonus), ball out (-out_penalty), timeout.

Reward (potential based shaping + sparse events):
    + w_robot_ball * (d_rb_prev - d_rb)        approach the ball (only until the first kick)
    + w_face       * (cos_prev - cos)          dribbler towards the ball (until the first kick)
    + w_ball_goal  * (d_bg_prev - d_bg)        ball progress towards the goal
    + shot_bonus   once, for the first kick whose ball direction hits the goal mouth
    - w_energy * |a|^2
    +/- goal_bonus, - out_penalty

Curriculum: ``ball_x_range`` / ``robot_dist_range`` control how hard the start is.
(e.g. start with the ball close to the goal and the robot close to the ball).
"""
from __future__ import annotations

import numpy as np

from ..geometry import to_local
from ..sim import B_VX, B_VY, B_X, B_Y, R_TH, R_X, R_Y
from .base import SSLBaseEnv


class KickToGoalEnv(SSLBaseEnv):
    metadata = {**SSLBaseEnv.metadata, "name": "ssl_kick_to_goal_v0"}

    def __init__(self, n_blue: int = 1, n_yellow: int = 0, max_steps: int = 500,
                 w_robot_ball: float = 10.0, w_face: float = 1.0, w_ball_goal: float = 10.0,
                 w_energy: float = 0.002, shot_bonus: float = 2.0, goal_bonus: float = 10.0,
                 out_penalty: float = 2.0,
                 ball_x_range: tuple[float, float] | None = None,
                 robot_dist_range: tuple[float, float] = (0.5, 3.0), **kw):
        super().__init__(n_blue=n_blue, n_yellow=n_yellow, max_steps=max_steps, **kw)
        self.w_robot_ball, self.w_face, self.w_ball_goal = w_robot_ball, w_face, w_ball_goal
        self.w_energy = w_energy
        self.shot_bonus, self.goal_bonus, self.out_penalty = shot_bonus, goal_bonus, out_penalty
        self.ball_x_range = ball_x_range
        self.robot_dist_range = robot_dist_range

    # ------------------------------------------------------------------ scene
    def _reset_scene(self, rng, options):
        xr = options.get("ball_x_range", self.ball_x_range) or (-self.hl + 0.5, self.hl - 0.5)
        dr = options.get("robot_dist_range", self.robot_dist_range)
        ball = self.random_point(rng, margin=0.5, x_range=xr)
        self.place_ball(*ball)
        taken = [ball]
        for i in range(self.n_blue):
            p = None
            for _ in range(100):
                ang = rng.uniform(-np.pi, np.pi)
                dist = rng.uniform(*dr)
                p = ball + dist * np.array([np.cos(ang), np.sin(ang)])
                inside = abs(p[0]) < self.hl - 0.2 and abs(p[1]) < self.hw - 0.2
                if inside and all(np.hypot(*(p - q)) > 0.4 for q in taken):
                    break
            p = np.clip(p, [-self.hl + 0.2, -self.hw + 0.2], [self.hl - 0.2, self.hw - 0.2])
            taken.append(p)
            self.place_robot(True, i, p[0], p[1], rng.uniform(-np.pi, np.pi))
        for i in range(self.n_yellow):
            self.park_robot(False, i)

    # ----------------------------------------------------------------- reward
    def _goal_dist(self, ball):
        # distance to the goal mouth segment (x = hl, |y| <= goal_hw)
        dy = max(0.0, abs(float(ball[B_Y])) - self.goal_hw)
        return float(np.hypot(self.hl - ball[B_X], dy))

    def _robot_metrics(self, robot, ball):
        f, l = to_local(ball[B_X] - robot[R_X], ball[B_Y] - robot[R_Y], robot[R_TH])
        d = float(np.hypot(f, l))
        return d, float(f / max(d, 1e-6))

    def _shot_on_target(self, ball) -> bool:
        vx, vy = float(ball[B_VX]), float(ball[B_VY])
        if vx <= 0.5:
            return False
        y_at_goal = ball[B_Y] + vy * (self.hl - ball[B_X]) / vx
        return abs(y_at_goal) < self.goal_hw

    def _on_reset(self):
        self._prev_rb = {i: self._robot_metrics(self._blue[i], self._ball) for i in range(self.n_blue)}
        self._prev_bg = self._goal_dist(self._ball)
        self._kicked = False
        self._shot_rewarded = False

    def _compute_rewards(self):
        ball, prev_ball = self._ball, self._prev_ball
        speed = float(np.hypot(ball[B_VX], ball[B_VY]))
        prev_speed = float(np.hypot(prev_ball[B_VX], prev_ball[B_VY]))

        # who kicked? a sudden speed increase while a robot had the ball
        kicker = None
        if speed - prev_speed > 1.0:
            for i in range(self.n_blue):
                if self.has_ball(self._prev_blue[i], prev_ball) or self.has_ball(self._blue[i], prev_ball):
                    kicker = i
                    break
            self._kicked = True

        bg = self._goal_dist(ball)
        ball_progress = self._prev_bg - bg
        self._prev_bg = bg

        event = self.ball_event()
        team = 0.0
        if event == "goal_blue":
            team += self.goal_bonus
        elif event == "goal_yellow":
            team -= self.goal_bonus
        elif event == "out":
            team -= self.out_penalty
        shot = False
        if kicker is not None and not self._shot_rewarded and self._shot_on_target(ball):
            self._shot_rewarded = True
            shot = True

        rewards, infos = {}, {}
        for i in range(self.n_blue):
            agent = f"blue_{i}"
            r = self._blue[i]
            d, c = self._robot_metrics(r, ball)
            d0, c0 = self._prev_rb[i]
            self._prev_rb[i] = (d, c)
            a = self._last_action[agent]
            rew = self.w_ball_goal * ball_progress + team - self.w_energy * float(a @ a)
            if not self._kicked:
                rew += self.w_robot_ball * (d0 - d) + self.w_face * (c - c0)
            if shot and kicker == i:
                rew += self.shot_bonus
            rewards[agent] = rew
            infos[agent] = {"success": event == "goal_blue", "event": event or "",
                            "kicked": self._kicked, "shot_on_target": self._shot_rewarded}
        return rewards, event is not None, infos

    def _render_overlay(self):
        return {"text": f"t={self._t * self.control_dt:4.2f}s kicked={self._kicked}"}
