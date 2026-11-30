"""Evaluate a trained policy (deterministic) and optionally save a GIF or show a window.

    python -m ssl_marl.training.evaluate runs/go_to_ball/best.pt --episodes 100
    python -m ssl_marl.training.evaluate runs/go_to_ball/best.pt --episodes 3 --gif go_to_ball.gif
    python -m ssl_marl.training.evaluate runs/go_to_ball/best.pt --human
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ssl_marl import make_env
from ssl_marl.training.ppo import load_model


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--task", default=None, help="defaults to the task stored in the checkpoint")
    p.add_argument("--env-kwargs", default=None, help="JSON, defaults to the checkpoint's")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--gif", default=None)
    p.add_argument("--human", action="store_true")
    args = p.parse_args(argv)

    model, meta = load_model(args.checkpoint)
    model.eval()
    task = args.task or meta.get("task", "go_to_ball")
    kw = json.loads(args.env_kwargs) if args.env_kwargs else dict(meta.get("env_kwargs", {}))
    mode = "human" if args.human else ("rgb_array" if args.gif else None)
    env = make_env(task, render_mode=mode, **kw)

    frames, rets, succ, lens = [], [], [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ret, info, n = 0.0, {}, 0
        while env.agents:
            agents = list(obs)
            with torch.no_grad():
                a = model(torch.as_tensor(np.stack([obs[k] for k in agents]))).numpy()
            obs, r, _, _, info = env.step({k: a[i] for i, k in enumerate(agents)})
            ret += float(np.mean(list(r.values())))
            n += 1
            if args.gif and n % 2 == 0:
                frames.append(env.render())
        first = next(iter(info.values()))
        rets.append(ret)
        succ.append(float(first.get("success", False)))
        lens.append(n)
    env.close()
    print(f"task={task} episodes={args.episodes} return={np.mean(rets):.2f}±{np.std(rets):.2f} "
          f"success={np.mean(succ):.2%} len={np.mean(lens):.0f} steps ({np.mean(lens) * env.control_dt:.2f}s)")
    if args.gif and frames:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"saved {args.gif} ({len(imgs)} frames)")


if __name__ == "__main__":
    main()
