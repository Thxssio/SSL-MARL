"""What the policy *sees*: a cheap model of SSL-Vision + tracker on top of the true sim state.

Training reads the ground truth straight from the physics (fast, no network). On the real
stack (simulator-cli with vision, or the real field) the policy instead gets delayed,
noisy detections, the ball disappears behind robots and velocities come from a tracker.
This module reproduces those effects in numpy, so a policy can be evaluated / trained
against them without leaving the fast loop.

Only the observation is affected; rewards and episode events keep using the true state.

Defaults of the "realistic" preset follow ER-Force's config/simulator-realism/Realistic.txt:
    vision_delay 35 ms + vision_processing_time 10 ms     -> delay_ms 45
    stddev_robot_p 1.3 mm, stddev_robot_phi 0.01 rad, stddev_ball_p 1.4 mm
    missing_ball_detections 5 %, missing_robot_detections 2 %
    robot_response_loss 10 %  (the IR "ball at dribbler" bit comes in the radio response)
    enable_invisible_ball     -> approximated: ball near a robot is hidden with p_occlusion
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .geometry import wrap_angle
from .sim import B_VX, B_VY, B_X, B_Y, R_IR, R_TH, R_VX, R_VY, R_W, R_X, R_Y


def _rng_range(rng, v):
    """v is a number or a (lo, hi) range sampled once per episode."""
    if isinstance(v, (tuple, list)):
        return float(rng.uniform(v[0], v[1]))
    return float(v)


@dataclass
class PerceptionConfig:
    delay_ms: float | tuple[float, float] = 0.0
    robot_pos_std: float = 0.0          # m
    robot_angle_std: float = 0.0        # rad
    ball_pos_std: float = 0.0           # m
    p_missing_ball: float = 0.0
    p_missing_robot: float = 0.0
    occlusion_dist: float = 0.0         # m, ball closer than this to a robot centre may be hidden
    p_occlusion: float = 0.0
    p_ir_loss: float = 0.0              # radio response lost -> IR bit keeps its previous value
    vel_smoothing: float = 0.5          # EMA factor of the finite-difference tracker (1 = no smoothing)

    @property
    def is_identity(self) -> bool:
        d = self.delay_ms
        return (d == 0 or d == (0, 0)) and not any(
            (self.robot_pos_std, self.robot_angle_std, self.ball_pos_std, self.p_missing_ball,
             self.p_missing_robot, self.p_occlusion, self.p_ir_loss))


PRESETS = {
    "none": {},
    "realistic": dict(delay_ms=45.0, robot_pos_std=0.0013, robot_angle_std=0.01, ball_pos_std=0.0014,
                      p_missing_ball=0.05, p_missing_robot=0.02, occlusion_dist=0.13, p_occlusion=0.7,
                      p_ir_loss=0.10),
    # domain randomisation around the realistic values (for training)
    "randomized": dict(delay_ms=(0.0, 70.0), robot_pos_std=0.003, robot_angle_std=0.02, ball_pos_std=0.003,
                       p_missing_ball=0.08, p_missing_robot=0.03, occlusion_dist=0.13, p_occlusion=0.7,
                       p_ir_loss=0.15),
}


def make_config(spec) -> PerceptionConfig:
    """spec: None | preset name | dict (optionally with "preset" plus overrides)."""
    if spec is None:
        return PerceptionConfig()
    if isinstance(spec, str):
        return PerceptionConfig(**PRESETS[spec])
    spec = dict(spec)
    base = PRESETS[spec.pop("preset")] if "preset" in spec else {}
    return PerceptionConfig(**{**base, **spec})


@dataclass
class _Track:
    pos: np.ndarray            # last estimated (x, y[, th])
    vel: np.ndarray
    seen: bool = False
    extra: dict = field(default_factory=dict)


class Perception:
    """Turns the true state stream into what a vision + tracker pipeline would report."""

    def __init__(self, spec, dt: float):
        self.cfg = make_config(spec)
        self.dt = dt
        self.identity = self.cfg.is_identity

    # ------------------------------------------------------------------ public
    def reset(self, rng: np.random.Generator, blue, yellow, ball):
        self.rng = rng
        self.delay_steps = _rng_range(rng, self.cfg.delay_ms) / 1000.0 / self.dt
        n_hist = int(np.ceil(self.delay_steps)) + 2
        self.hist = deque(maxlen=n_hist)
        for _ in range(n_hist):  # the scene was static before the episode started
            self.hist.append((blue.copy(), yellow.copy(), ball.copy()))
        self.tracks = None
        return self._perceive()

    def update(self, blue, yellow, ball):
        self.hist.append((blue.copy(), yellow.copy(), ball.copy()))
        return self._perceive()

    # ---------------------------------------------------------------- internals
    def _delayed(self):
        """True state `delay_steps` steps ago, linearly interpolated between frames."""
        k = self.delay_steps
        i0 = int(np.floor(k))
        frac = k - i0
        a = self.hist[-1 - i0]
        if frac < 1e-6:
            return tuple(x.copy() for x in a)
        b = self.hist[-2 - i0]
        out = []
        for xa, xb in zip(a, b):
            x = (1 - frac) * xa + frac * xb
            if x.ndim == 2:  # robots: interpolate angles properly
                x[:, R_TH] = xa[:, R_TH] - frac * wrap_angle(xa[:, R_TH] - xb[:, R_TH])
            out.append(x.astype(np.float32))
        return tuple(out)

    def _perceive(self):
        if self.identity:
            self.ball_detected = True
            b, y, ball = self.hist[-1]
            return b.copy(), y.copy(), ball.copy()
        c, rng = self.cfg, self.rng
        blue, yellow, ball = self._delayed()
        robots_all = np.concatenate([blue, yellow]) if len(yellow) else blue

        # ---- detections (None = not detected this frame)
        det_r = []
        for r in robots_all:
            if rng.random() < c.p_missing_robot:
                det_r.append(None)
            else:
                det_r.append(np.array([r[R_X] + rng.normal(0, c.robot_pos_std),
                                       r[R_Y] + rng.normal(0, c.robot_pos_std),
                                       wrap_angle(r[R_TH] + rng.normal(0, c.robot_angle_std))]))
        hidden = rng.random() < c.p_missing_ball
        if not hidden and c.occlusion_dist > 0 and len(robots_all):
            d = np.hypot(robots_all[:, R_X] - ball[B_X], robots_all[:, R_Y] - ball[B_Y]).min()
            hidden = d < c.occlusion_dist and rng.random() < c.p_occlusion
        self.ball_detected = not hidden
        det_b = None if hidden else np.array([ball[B_X] + rng.normal(0, c.ball_pos_std),
                                              ball[B_Y] + rng.normal(0, c.ball_pos_std)])

        # ---- tracker: finite differences + EMA, constant-velocity prediction when missing
        if self.tracks is None:
            self.tracks = {
                "robots": [_Track(np.array([r[R_X], r[R_Y], r[R_TH]]), np.zeros(3), True) for r in robots_all],
                "ball": _Track(np.array([ball[B_X], ball[B_Y]]), np.zeros(2), True),
                "ir": robots_all[:, R_IR].copy(),
            }
        a = c.vel_smoothing
        for tr, det in zip(self.tracks["robots"], det_r):
            pred = tr.pos + tr.vel * self.dt
            if det is None:
                tr.pos = pred
                tr.pos[2] = wrap_angle(tr.pos[2])
                continue
            v = (det - tr.pos) / self.dt
            v[2] = wrap_angle(det[2] - tr.pos[2]) / self.dt
            tr.vel = a * v + (1 - a) * tr.vel
            tr.pos = det
        tb = self.tracks["ball"]
        if det_b is None:
            tb.pos = tb.pos + tb.vel * self.dt
        else:
            tb.vel = a * (det_b - tb.pos) / self.dt + (1 - a) * tb.vel
            tb.pos = det_b

        # IR bit travels in the (lossy) radio response, it is not delayed by vision
        true_ir = np.concatenate([self.hist[-1][0][:, R_IR], self.hist[-1][1][:, R_IR]])
        keep = rng.random(len(true_ir)) < c.p_ir_loss
        self.tracks["ir"] = np.where(keep, self.tracks["ir"], true_ir)

        # ---- write the estimates back in the simulator's array layout
        out_r = robots_all.copy()
        for i, tr in enumerate(self.tracks["robots"]):
            out_r[i, [R_X, R_Y, R_TH]] = tr.pos
            out_r[i, [R_VX, R_VY, R_W]] = tr.vel
        out_r[:, R_IR] = self.tracks["ir"]
        out_ball = ball.copy()
        out_ball[[B_X, B_Y]] = tb.pos
        out_ball[[B_VX, B_VY]] = tb.vel
        nb = len(blue)
        return out_r[:nb].astype(np.float32), out_r[nb:].astype(np.float32), out_ball.astype(np.float32)
