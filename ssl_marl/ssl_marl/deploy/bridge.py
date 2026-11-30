"""Test a trained policy against the networked ER-Force simulator (simulator-cli).

Unlike training (direct function calls, perfect state), here everything goes through the
real SSL protocols, exactly as with a real team:

    simulator-cli ──SSL-Vision UDP (127.0.0.1:10006)──▶ tracker ──▶ observation ──▶ policy
          ▲                                                                           │
          └──── RobotControl UDP (blue 10301) ◀──── same action→command as training ◀┘
          └──── SimulatorControl UDP (10300): teleports at the start of each episode

The observation is NOT re-implemented: a "shadow" copy of the training env receives the
tracked state and its own `_observe` builds the vector, so it is identical to training.
The initial scene also comes from the env's own `_reset_scene`, sent as teleports.

Start the simulator first (from the repo root):
    simulator/build/bin/simulator-cli -g 2023B --realism Realistic --robots-per-team 1 --localhost

Then (from ssl_marl/):
    python3 -m ssl_marl.deploy.bridge runs/kick_v3_hist/model.pt --task kick_to_goal \
        --env-kwargs '{"action_history":3}' --episodes 30
"""
from __future__ import annotations

import argparse
import json
import socket
import time

import numpy as np

from . import proto

VISION_PORT = 10006
CONTROL_PORT = 10300
BLUE_PORT, YELLOW_PORT = 10301, 10302


class VisionTracker:
    """Latest SSL-Vision detections -> state arrays in the simulator layout (metres).

    Velocity: finite differences on the capture timestamps, smoothed with an EMA (the same
    simple tracker the training perception model assumes). Missing objects are predicted
    with constant velocity.
    """

    def __init__(self, n_blue, n_yellow, alpha=0.5):
        self.n = {True: n_blue, False: n_yellow}
        self.alpha = alpha
        self.robots = {True: {}, False: {}}   # id -> dict(p=(x,y,th), v=(vx,vy,w), t)
        self.ball = None
        self.t_last = None

    def reset(self):
        self.robots = {True: {}, False: {}}
        self.ball = None

    def _upd(self, tr, p, t):
        if tr is None:
            return {"p": np.array(p, float), "v": np.zeros(len(p)), "t": t}
        dt = max(t - tr["t"], 1e-3)
        d = np.array(p, float) - tr["p"]
        if len(p) == 3:
            d[2] = (d[2] + np.pi) % (2 * np.pi) - np.pi
        tr["v"] = self.alpha * d / dt + (1 - self.alpha) * tr["v"]
        tr["p"], tr["t"] = np.array(p, float), t
        return tr

    def feed(self, det):
        t = det.t_capture
        self.t_last = t
        for blue, lst in ((True, det.robots_blue), (False, det.robots_yellow)):
            for r in lst:
                if not r.HasField("robot_id") or r.robot_id >= self.n[blue]:
                    continue
                p = (r.x / 1000.0, r.y / 1000.0, r.orientation)
                self.robots[blue][r.robot_id] = self._upd(self.robots[blue].get(r.robot_id), p, t)
        if len(det.balls):
            b = max(det.balls, key=lambda b: b.confidence)
            self.ball = self._upd(self.ball, (b.x / 1000.0, b.y / 1000.0), t)

    def arrays(self, ir):
        """(blue (n,10), yellow (n,10), ball (6,)) as SimCore.robots()/ball() would return."""
        now = self.t_last or 0.0
        out = []
        for blue in (True, False):
            a = np.zeros((self.n[blue], 10), np.float32)
            for i in range(self.n[blue]):
                tr = self.robots[blue].get(i)
                a[i, 0] = i
                if tr is not None:
                    p = tr["p"] + tr["v"] * (now - tr["t"])  # predict if this frame missed it
                    a[i, 1:4] = p
                    a[i, 4:7] = tr["v"]
                a[i, 8] = 1.0 if (blue and ir.get(i, False)) else 0.0
                a[i, 9] = 1.0
            out.append(a)
        ball = np.zeros(6, np.float32)
        if self.ball is not None:
            ball[0:2] = self.ball["p"] + self.ball["v"] * (now - self.ball["t"])
            ball[3:5] = self.ball["v"]
        return out[0], out[1], ball


class SimClient:
    def __init__(self, host="127.0.0.1"):
        self.pb_wrapper, self.pb_control, self.pb_rc, self.pb_fb = proto.load()
        self.host = host
        self.vision = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.vision.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.vision.bind(("", VISION_PORT))
        self.vision.setblocking(False)
        self.ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.blue = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.blue.setblocking(False)
        self.ir = {}

    def poll_vision(self, tracker):
        """Feed every pending detection frame to the tracker. Returns how many arrived."""
        n = 0
        while True:
            try:
                data = self.vision.recv(65536)
            except BlockingIOError:
                break
            pkt = self.pb_wrapper.SSL_WrapperPacket()
            pkt.ParseFromString(data)
            if pkt.HasField("detection"):
                tracker.feed(pkt.detection)
                n += 1
        return n

    def poll_feedback(self):
        while True:
            try:
                data = self.blue.recv(65536)
            except BlockingIOError:
                break
            resp = self.pb_fb.RobotControlResponse()
            resp.ParseFromString(data)
            for f in resp.feedback:
                self.ir[f.id] = bool(f.dribbler_ball_contact)

    def send_commands(self, cmds):
        """cmds: (N,6) [forward, left, angular, kick_speed, kick_angle, dribbler] for blue ids 0..N-1."""
        msg = self.pb_rc.RobotControl()
        for i, c in enumerate(cmds):
            rc = msg.robot_commands.add()
            rc.id = i
            v = rc.move_command.local_velocity
            v.forward, v.left, v.angular = float(c[0]), float(c[1]), float(c[2])
            rc.kick_speed, rc.kick_angle, rc.dribbler_speed = float(c[3]), float(c[4]), float(c[5])
        self.blue.sendto(msg.SerializeToString(), (self.host, BLUE_PORT))

    def teleport(self, ball=None, robots=()):
        """ball: (x, y, vx, vy); robots: iterable of (is_blue, id, x, y, theta, present)."""
        cmd = self.pb_control.SimulatorCommand()
        if ball is not None:
            b = cmd.control.teleport_ball
            b.x, b.y, b.z = float(ball[0]), float(ball[1]), 0.0
            b.vx, b.vy, b.vz = float(ball[2]), float(ball[3]), 0.0
        for blue, rid, x, y, th, present in robots:
            t = cmd.control.teleport_robot.add()
            t.id.id = int(rid)
            t.id.team = 2 if blue else 1   # gameController.Team: YELLOW = 1, BLUE = 2
            t.x, t.y, t.orientation = float(x), float(y), float(th)
            t.v_x = t.v_y = t.v_angular = 0.0
            t.present = bool(present)
        self.ctrl.sendto(cmd.SerializeToString(), (self.host, CONTROL_PORT))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--task", default="kick_to_goal")
    p.add_argument("--env-kwargs", default="{}", help="same layout options as in training (no perception)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--robots-per-team", type=int, default=1, help="as started in simulator-cli")
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args(argv)

    import torch

    from ssl_marl import make_env
    from ssl_marl.training.ppo import load_model

    model, _ = load_model(args.checkpoint)
    model.eval()
    kw = json.loads(args.env_kwargs)
    kw.pop("perception", None)  # the real vision pipeline replaces the perception model
    env = make_env(args.task, **kw)         # shadow env: observation, scene sampling, events
    agents = list(env.possible_agents)
    dt = env.control_dt
    sim = SimClient(args.host)
    tracker = VisionTracker(env.n_blue, max(env.n_yellow, args.robots_per_team))

    # scene sampling of the env -> network teleports
    def place_robot(blue, idx, x, y, theta, present=True):
        sim.teleport(robots=[(blue, idx, x, y, theta, present)])

    def place_ball(x, y, vx=0.0, vy=0.0):
        sim.teleport(ball=(x, y, vx, vy))

    env.place_robot, env.place_ball = place_robot, place_ball

    def read_state():
        sim.poll_feedback()
        sim.poll_vision(tracker)
        b, y, ball = tracker.arrays(sim.ir)
        return b, y[:env.n_yellow], ball

    print(f"waiting for vision on :{VISION_PORT} …")
    t0 = time.time()
    while sim.poll_vision(tracker) == 0:
        if time.time() - t0 > 5:
            raise SystemExit("no SSL-Vision packets. Is simulator-cli running with --localhost?")
        time.sleep(0.05)

    rng = np.random.default_rng(args.seed)
    results, late = [], 0
    for ep in range(args.episodes):
        # --- reset: zero commands, sample the scene with the env's own code, park extras
        sim.send_commands(np.zeros((env.n_blue, 6)))
        env._rng = np.random.default_rng(int(rng.integers(1 << 31)))
        env.agents = list(agents)
        env._t = 0
        for a in agents:
            env._last_action[a][:] = 0
            env._older_actions[a][:] = 0
        if env.max_v_range is not None:
            env.max_v = float(env._rng.uniform(*env.max_v_range))
        env._reset_scene(env._rng, {})
        for i in range(env.n_yellow, args.robots_per_team):  # robots the task does not use
            place_robot(False, i, 0.0, -10.0, 0.0, present=False)
        for i in range(env.n_blue, args.robots_per_team):
            place_robot(True, i, 0.0, -10.0, 0.0, present=False)
        time.sleep(0.4)
        tracker.reset()
        time.sleep(0.2)
        env._blue, env._yellow, env._ball = read_state()
        env._seen = (env._blue, env._yellow, env._ball)
        env._prev_blue, env._prev_yellow, env._prev_ball = env._blue, env._yellow, env._ball
        env._on_reset()

        info, steps = {}, 0
        next_t = time.perf_counter()
        while True:
            obs = np.stack([env._observe(a) for a in agents])
            with torch.no_grad():
                act = model(torch.as_tensor(obs, dtype=torch.float32)).numpy()
            cmds = np.zeros((env.n_blue, 6), np.float32)
            for i, a in enumerate(agents):
                if env.action_history > 1:
                    env._older_actions[a] = np.roll(env._older_actions[a], 1, axis=0)
                    env._older_actions[a][0] = env._last_action[a]
                env._last_action[a] = act[i]
                cmds[i] = env._action_to_command(act[i])
            sim.send_commands(cmds)

            next_t += dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                late += 1
            env._prev_blue, env._prev_yellow, env._prev_ball = env._blue, env._yellow, env._ball
            env._blue, env._yellow, env._ball = read_state()
            env._seen = (env._blue, env._yellow, env._ball)
            env._t += 1
            steps += 1
            _, done, infos = env._compute_rewards()
            info = infos[agents[0]]
            if done or steps >= env.max_steps:
                break
        ok = bool(info.get("success", False))
        results.append((ok, steps * dt, info.get("event", "") or ("timeout" if not done else "")))
        print(f"ep {ep + 1:3d}: {'SUCESSO' if ok else 'falha  '} {steps * dt:5.2f}s  {results[-1][2]}")

    sim.send_commands(np.zeros((env.n_blue, 6)))
    succ = np.mean([r[0] for r in results])
    print(f"\nsimulator-cli: {args.episodes} episódios, sucesso {succ:.1%}, "
          f"duração média {np.mean([r[1] for r in results]):.2f}s, passos atrasados {late}")


if __name__ == "__main__":
    main()
