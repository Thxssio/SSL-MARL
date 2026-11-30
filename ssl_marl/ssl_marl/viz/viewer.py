"""Live viewer for the SSL envs using the field widget vendored in `ssl_marl.viz.field`
(originally from the TAURA-Framework visualizer; PyQt6, no ROS).

    python -m ssl_marl.viz.viewer --task kick_to_goal runs/kick_v1/best.pt
    python -m ssl_marl.viz.viewer --task go_to_ball            # random policy

Keys: Space pause | R reset episode | N single step (paused) | +/- speed | D deterministic toggle
      G show/hide the ghost of the ball as the policy sees it (only with --env-kwargs perception)
Mouse: drag the ball or a robot to teleport it (left button, as in the TAURA visualizer).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?", default=None, help="model .pt (omit for random actions)")
    p.add_argument("--task", default="go_to_ball")
    p.add_argument("--env-kwargs", default="{}")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of the mean")
    p.add_argument("--screenshot", default=None, help="run headless-friendly: save a PNG after --frames ticks and exit")
    p.add_argument("--frames", type=int, default=60)
    args = p.parse_args(argv)

    from . import field as fw  # PyQt6 must be loaded before erforce_sim (Qt version clash)
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout, QWidget

    import torch

    from ssl_marl import make_env
    from ssl_marl.sim import R_ID, R_TH, R_X, R_Y, B_X, B_Y
    from ssl_marl.training.ppo import load_model

    env = make_env(args.task, **json.loads(args.env_kwargs))
    model = None
    if args.checkpoint:
        model, _ = load_model(args.checkpoint)
        model.eval()

    f = env.field
    geom = fw.FieldGeom(length=f["length"], width=f["width"], boundary_width=f["boundary_width"],
                        goal_width=f["goal_width"], goal_depth=f["goal_depth"],
                        penalty_area_depth=f["defense_depth"], penalty_area_width=f["defense_width"])

    def robots(arr, color):
        return [fw.RobotState(id=int(r[R_ID]), pose=fw.Pose2D(float(r[R_X]), float(r[R_Y]), float(r[R_TH])),
                              team_color=color) for r in arr]

    class Viewer(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"ssl_marl - {args.task}")
            self.field = fw.FieldWidget()
            self.field.set_render_profile("ssl")
            self.field.set_side_labels("BLUE defends", "BLUE attacks ->")
            self.status = QLabel()
            self.status.setStyleSheet("font-family: monospace; font-size: 13px; padding: 4px;")
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(self.field, 1)
            lay.addWidget(self.status)
            self.setCentralWidget(box)
            self.resize(1200, 860)

            self.field.DragReleased.connect(self.on_drag)
            self.speed, self.paused = args.speed, False
            self.deterministic = not args.stochastic
            self.show_seen = True
            self.episodes, self.successes = 0, 0
            self.seed = args.seed
            self.reset()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(int(1000 * env.control_dt))

        # -------------------------------------------------------------- env loop
        def reset(self):
            self.obs, _ = env.reset(seed=self.seed)
            self.seed += 1
            self.ret, self.t, self.event = 0.0, 0, ""
            self._acc = 0.0
            self.push_world()

        def act(self):
            acts = {}
            for a in env.agents:
                if model is None:
                    acts[a] = env.action_space(a).sample()
                    continue
                o = torch.as_tensor(self.obs[a], dtype=torch.float32)[None]
                with torch.no_grad():
                    acts[a] = (model(o) if self.deterministic else model.dist(o).sample().clamp(-1, 1))[0].numpy()
            return acts

        def step_once(self):
            if not env.agents:
                self.reset()
                return
            self.obs, rew, term, trunc, info = env.step(self.act())
            self.t += 1
            self.ret += float(np.mean(list(rew.values()))) if rew else 0.0
            first = next(iter(info.values()), {})
            if term[next(iter(term))] or trunc[next(iter(trunc))]:
                self.episodes += 1
                self.successes += int(bool(first.get("success", False)))
                self.event = first.get("event", "") or ("timeout" if trunc[next(iter(trunc))] else "done")
                self.reset_pending = 25  # keep the final frame on screen for 0.5 s

        def tick(self):
            if self.paused:
                return
            if getattr(self, "reset_pending", 0):
                self.reset_pending -= 1
                if not self.reset_pending:
                    self.reset()
                return
            self._acc += self.speed
            while self._acc >= 1.0 and not getattr(self, "reset_pending", 0):
                self._acc -= 1.0
                self.step_once()
            self.push_world()

        def push_world(self):
            ball = env._ball
            w = fw.WorldState(friendly_color=fw.TeamColor.kBlue, friendly_defends_positive_x=False,
                              blue_defends_positive_x=False, field=geom,
                              friendly=robots(env._blue, fw.TeamColor.kBlue),
                              opponent=robots(env._yellow[:env.n_yellow], fw.TeamColor.kYellow),
                              ball=fw.BallState(True, fw.Pose2D(float(ball[B_X]), float(ball[B_Y]), 0.0)))
            per = env._perception
            if self.show_seen and not per.identity:
                sb = env._seen[2]
                self.field.seen_ball = {"x": float(sb[B_X]), "y": float(sb[B_Y]),
                                        "detected": bool(getattr(per, "ball_detected", True))}
            else:
                self.field.seen_ball = None
            self.field.set_world(w)
            rate = 100.0 * self.successes / max(1, self.episodes)
            self.status.setText(
                f"{'PAUSED  ' if self.paused else ''}t={self.t * env.control_dt:5.2f}s  return={self.ret:7.2f}  "
                f"speed={self.speed:g}x  {'det' if self.deterministic else 'stoch'}  vmax={env.max_v:.1f}m/s  |  "
                f"{self.seen_label()}"
                f"episodes={self.episodes}  success={rate:5.1f}%  last={self.event or '-'}  |  "
                f"{'policy: ' + Path(args.checkpoint).name if args.checkpoint else 'random policy'}")

        def seen_label(self):
            per = env._perception
            if per.identity:
                return ""
            delay = per.delay_steps * env.control_dt * 1000
            state = "on" if self.show_seen else "off"
            return f"ghost(G)={state} delay={delay:.0f}ms  |  "

        # ----------------------------------------------------------- interaction
        def on_drag(self, is_ball, robot_id, is_yellow, direction, pt, _button):
            x, y = float(pt.x()), float(pt.y())
            if is_ball:
                env.place_ball(x, y)
            else:
                team = env._yellow if is_yellow else env._blue
                idx = next((i for i, r in enumerate(team) if int(r[R_ID]) == int(robot_id)), None)
                if idx is None:
                    return
                env.place_robot(not is_yellow, idx, x, y, float(direction))
            env.sim.step(0.005)  # teleports are applied on the next tick
            env._read_state()
            env._on_reset()      # re-anchor the shaping potentials to the new scene
            env._reset_perception()
            self.obs = {a: env._observe(a) for a in env.agents}
            self.push_world()

        def keyPressEvent(self, ev):
            k = ev.key()
            if k == Qt.Key.Key_Space:
                self.paused = not self.paused
            elif k == Qt.Key.Key_R:
                self.reset_pending = 0
                self.reset()
            elif k == Qt.Key.Key_N and self.paused:
                self.step_once()
            elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self.speed = min(16.0, self.speed * 2)
            elif k == Qt.Key.Key_Minus:
                self.speed = max(0.125, self.speed / 2)
            elif k == Qt.Key.Key_D:
                self.deterministic = not self.deterministic
            elif k == Qt.Key.Key_G:
                self.show_seen = not self.show_seen
            else:
                super().keyPressEvent(ev)
            self.push_world()

    app = QApplication.instance() or QApplication(sys.argv)
    win = Viewer()
    win.show()
    if args.screenshot:
        def snap():
            for _ in range(args.frames):
                win.tick()
            win.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(0, snap)
    app.exec()
    env.close()


if __name__ == "__main__":
    main()
