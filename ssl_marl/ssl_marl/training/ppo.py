"""PPO with parameter sharing for the SSL PettingZoo envs (CleanRL style, single file).

Every controlled agent of every env is one row of the batch and all agents share the
same actor/critic (IPPO with shared parameters; extendable to MAPPO with a central critic).

    python -m ssl_marl.training.ppo --task go_to_ball --total-steps 3000000
    python -m ssl_marl.training.ppo --task kick_to_goal --init-from runs/go_to_ball/model.pt

Logs go to runs/<run-name> (tensorboard --logdir runs).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter


from .vec_env import SubprocVecEnv  # noqa: E402


# ----------------------------------------------------------------------- model
class RunningNorm(nn.Module):
    """Observation normaliser kept inside the model (so it is exported with it)."""

    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + n
        self.mean += delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


def layer(i, o, std=np.sqrt(2)):
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, hidden
        self.norm = RunningNorm(obs_dim)
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                   layer(hidden, act_dim, 0.01))
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                    layer(hidden, 1, 1.0))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def value(self, obs):
        return self.critic(self.norm(obs)).squeeze(-1)

    def dist(self, obs):
        mu = self.actor(self.norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def forward(self, obs):  # deterministic action (used for export / evaluation)
        return torch.clamp(self.actor(self.norm(obs)), -1.0, 1.0)


def widen_inputs(model, new_obs_dim):
    """Copy of `model` that accepts extra observation features appended at the END.

    The new columns of the first layer of actor and critic start at zero, so the widened
    model computes exactly the same outputs as the original until training moves them.
    """
    old = model.obs_dim
    new = ActorCritic(new_obs_dim, model.act_dim, model.hidden).to(next(model.parameters()).device)
    sd = new.state_dict()
    for k, v in model.state_dict().items():
        if k in ("norm.mean", "norm.var"):
            sd[k][:old] = v
        elif k in ("actor.0.weight", "critic.0.weight"):
            sd[k].zero_()
            sd[k][:, :old] = v
        else:
            sd[k] = v
    new.load_state_dict(sd)
    return new


def save_model(model, path, meta):
    torch.save({"state_dict": model.state_dict(), "obs_dim": model.obs_dim, "act_dim": model.act_dim,
                "hidden": model.hidden, "meta": meta}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ActorCritic(ck["obs_dim"], ck["act_dim"], ck["hidden"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m, ck.get("meta", {})


# ----------------------------------------------------------------------- train
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="go_to_ball")
    p.add_argument("--env-kwargs", default="{}", help="JSON dict forwarded to the env")
    p.add_argument("--run-name", default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=3_000_000, help="agent-steps")
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=128, help="rollout length per env")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatches", type=int, default=16)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--init-from", default=None, help="checkpoint to start from (curriculum / transfer)")
    p.add_argument("--device", default="auto",
                   help="auto = cuda if available. The GPU runs the PPO update and frees CPU cores "
                        "for the simulator workers (the envs always run on CPU)")
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    return p.parse_args(argv)


def train(args):
    env_kwargs = json.loads(args.env_kwargs)
    run = args.run_name or f"{args.task}_{int(time.time())}"
    out = Path("runs") / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    writer = SummaryWriter(str(out))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)

    envs = SubprocVecEnv(args.task, env_kwargs, args.n_envs, args.seed * 1000, args.envs_per_worker)
    B = envs.n_envs * envs.n_agents
    if args.init_from:
        model, _ = load_model(args.init_from, dev)
        assert model.act_dim == envs.act_dim, "incompatible checkpoint (action size)"
        if model.obs_dim < envs.obs_dim:
            old_dim = model.obs_dim
            model = widen_inputs(model, envs.obs_dim)
            print(f"initialised from {args.init_from} (inputs {old_dim} -> {envs.obs_dim},"
                  f" new inputs start with zero weight)")
        else:
            assert model.obs_dim == envs.obs_dim, "incompatible checkpoint (observation size)"
            print(f"initialised from {args.init_from}")
    else:
        model = ActorCritic(envs.obs_dim, envs.act_dim, args.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    T = args.n_steps
    obs_buf = torch.zeros(T, B, envs.obs_dim, device=dev)
    act_buf = torch.zeros(T, B, envs.act_dim, device=dev)
    logp_buf = torch.zeros(T, B, device=dev)
    rew_buf = torch.zeros(T, B, device=dev)
    done_buf = torch.zeros(T, B, device=dev)
    val_buf = torch.zeros(T, B, device=dev)

    obs = torch.as_tensor(envs.reset(args.seed * 1000), device=dev)
    n_updates = max(1, args.total_steps // (T * B))
    stats = {k: deque(maxlen=100) for k in ("return", "length", "success", "kicked", "shot")}
    global_step, t0, best = 0, time.time(), -np.inf
    meta = {"task": args.task, "env_kwargs": env_kwargs}

    for update in range(1, n_updates + 1):
        frac = 1.0 - (update - 1) / n_updates
        opt.param_groups[0]["lr"] = frac * args.lr
        model.norm.update(obs)  # keep normaliser in sync with the data distribution
        for t in range(T):
            obs_buf[t] = obs
            with torch.no_grad():
                d = model.dist(obs)
                a = d.sample()
                logp_buf[t] = d.log_prob(a).sum(-1)
                val_buf[t] = model.value(obs)
            act_buf[t] = a
            res = envs.step(a.clamp(-1, 1).cpu().numpy())
            global_step += B
            rews, dones, next_obs = [], [], []
            for r in res:
                rr = r["rew"].copy()
                if r["trunc"]:  # bootstrap time-limit truncation
                    with torch.no_grad():
                        fo = torch.as_tensor(r["final_obs"], device=dev)
                        rr += args.gamma * model.value(fo).cpu().numpy()
                rews.append(rr)
                dones.append(np.full(envs.n_agents, float(r["term"] or r["trunc"]), np.float32))
                next_obs.append(r["obs"])
                if r["episode"]:
                    for k, v in r["episode"].items():
                        stats[k].append(v)
            rew_buf[t] = torch.as_tensor(np.concatenate(rews), device=dev)
            done_buf[t] = torch.as_tensor(np.concatenate(dones), device=dev)
            obs = torch.as_tensor(np.concatenate(next_obs), device=dev)
            if t % 32 == 0:
                model.norm.update(obs)

        # GAE
        with torch.no_grad():
            next_v = model.value(obs)
            adv = torch.zeros_like(rew_buf)
            last = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + args.gamma * nv * nonterm - val_buf[t]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + val_buf

        b_obs, b_act = obs_buf.reshape(-1, envs.obs_dim), act_buf.reshape(-1, envs.act_dim)
        b_logp, b_adv, b_ret, b_val = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
        N = b_obs.shape[0]
        mb = N // args.minibatches
        clipfracs = []
        for _ in range(args.epochs):
            perm = torch.randperm(N, device=dev)
            for s in range(0, N, mb):
                idx = perm[s:s + mb]
                d = model.dist(b_obs[idx])
                logp = d.log_prob(b_act[idx]).sum(-1)
                ratio = (logp - b_logp[idx]).exp()
                a_ = b_adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                v = model.value(b_obs[idx])
                v_clip = b_val[idx] + (v - b_val[idx]).clamp(-args.clip * 10, args.clip * 10)
                vf = 0.5 * torch.max((v - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + args.vf_coef * vf - args.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())

        sps = global_step / (time.time() - t0)
        writer.add_scalar("charts/sps", sps, global_step)
        writer.add_scalar("losses/policy", pg.item(), global_step)
        writer.add_scalar("losses/value", vf.item(), global_step)
        writer.add_scalar("losses/entropy", ent.item(), global_step)
        writer.add_scalar("losses/clipfrac", float(np.mean(clipfracs)), global_step)
        writer.add_scalar("charts/action_std", model.log_std.exp().mean().item(), global_step)
        line = f"[{update}/{n_updates}] steps={global_step} sps={sps:.0f}"
        if stats["return"]:
            for k, q in stats.items():
                writer.add_scalar(f"episode/{k}", float(np.mean(q)), global_step)
            mean_ret = float(np.mean(stats["return"]))
            line += (f" ret={mean_ret:.2f} len={np.mean(stats['length']):.0f}"
                     f" success={np.mean(stats['success']):.2f}")
            if len(stats["return"]) >= 50 and mean_ret > best:
                best = mean_ret
                save_model(model, out / "best.pt", {**meta, "global_step": global_step, "return": best})
        print(line, flush=True)
        if update % args.save_every == 0 or update == n_updates:
            save_model(model, out / "model.pt", {**meta, "global_step": global_step})

    envs.close()
    writer.close()
    print(f"done -> {out / 'model.pt'}")
    return out


if __name__ == "__main__":
    train(parse_args())
