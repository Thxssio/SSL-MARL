"""Multi-process vectorised wrapper for the SSL PettingZoo envs.

Kept free of torch on purpose: worker processes import only this module (+ the env),
so each one costs tens of MB instead of ~300 MB.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np


def _worker(remote, task, env_kwargs, seeds):
    """Hosts several envs (one per seed) to amortise the IPC cost."""
    from ssl_marl import make_env

    envs = [make_env(task, **env_kwargs) for _ in seeds]
    agents = envs[0].possible_agents
    ep_ret = [0.0] * len(envs)
    ep_len = [0] * len(envs)
    obs = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]

    def stack(o):
        return np.stack([o[a] for a in agents])

    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            outs = []
            for k, env in enumerate(envs):
                o, rew, term, trunc, info = env.step({a: data[k][i] for i, a in enumerate(agents)})
                r = np.array([rew[a] for a in agents], np.float32)
                ep_ret[k] += float(r.mean())
                ep_len[k] += 1
                t_, tr_ = bool(term[agents[0]]), bool(trunc[agents[0]])
                out = {"obs": stack(o), "rew": r, "term": t_, "trunc": tr_, "episode": None}
                if t_ or tr_:
                    out["final_obs"] = out["obs"]
                    inf = info[agents[0]]
                    out["episode"] = {"return": ep_ret[k], "length": ep_len[k],
                                      "success": float(inf.get("success", False)),
                                      "kicked": float(inf.get("kicked", False)),
                                      "shot": float(inf.get("shot_on_target", False))}
                    ep_ret[k], ep_len[k] = 0.0, 0
                    o, _ = env.reset()
                    out["obs"] = stack(o)
                outs.append(out)
            remote.send(outs)
        elif cmd == "reset":
            remote.send([stack(e.reset(seed=data + k)[0]) for k, e in enumerate(envs)])
        elif cmd == "spec":
            a = agents[0]
            remote.send((len(agents), envs[0].observation_space(a).shape[0], envs[0].action_space(a).shape[0]))
        elif cmd == "close":
            for e in envs:
                e.close()
            remote.close()
            break


class SubprocVecEnv:
    def __init__(self, task, env_kwargs, n_envs, seed, envs_per_worker=8):
        # fork: workers share the parent pages (torch etc.) copy-on-write and never touch torch
        ctx = mp.get_context("fork")
        self.remotes, self.procs = [], []
        self.n_envs = n_envs
        chunks = [list(range(i, min(i + envs_per_worker, n_envs))) for i in range(0, n_envs, envs_per_worker)]
        self.chunks = chunks
        for ch in chunks:
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, task, env_kwargs, [seed + i for i in ch]), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        self.remotes[0].send(("spec", None))
        self.n_agents, self.obs_dim, self.act_dim = self.remotes[0].recv()

    def reset(self, seed):
        for ch, r in zip(self.chunks, self.remotes):
            r.send(("reset", seed + ch[0]))
        return np.concatenate([o for r in self.remotes for o in r.recv()])  # (n_envs*n_agents, obs)

    def step(self, actions):
        acts = actions.reshape(self.n_envs, self.n_agents, -1)
        for ch, r in zip(self.chunks, self.remotes):
            r.send(("step", acts[ch[0]:ch[-1] + 1]))
        return [o for r in self.remotes for o in r.recv()]

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except BrokenPipeError:
                pass
        for p in self.procs:
            p.join(timeout=2)
