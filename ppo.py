"""
Proximal Policy Optimization (Schulman et al. 2017) for the compiler environment.

collect: worker processes each play episodes with the current policy on CPU.
update:  clipped surrogate objective + value loss + entropy bonus, several
         epochs of minibatches over the collected steps.

Setting clip=None and epochs=1 gives plain REINFORCE with a value baseline
(one gradient step per batch on -log pi * advantage), for comparison.
"""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .benchmark import make
from .env import CompilerEnv
from .policy import act, collate, log_probs_and_entropy, make_policy, to_env_action


@dataclass
class Config:
    # what to train on (benchmark.py names); held-out circuits are never listed here
    circuits: tuple = ("adder3", "adder4", "adder5", "fanout3", "fanout4",
                       "mqft3", "mqft4", "mqft5", "qft4", "qft5", "qft6")
    max_steps: int = 64            # greedy needs at most ~27 moves on the benchmark
    # network
    width: int = 64
    layers: int = 3
    use_context: bool = True
    architecture: str = "pair"
    # PPO
    gamma: float = 1.0             # the return telescopes to log(C_0 / C_T); no discount
    lam: float = 0.95              # GAE
    clip: float | None = 0.2       # None: REINFORCE with baseline
    epochs: int = 4
    minibatch: int = 512           # steps per gradient step
    lr: float = 1e-3
    value_coef: float = 0.5
    entropy_coef: float = 0.02     # keeps the policy trying uphill moves
    max_grad_norm: float = 0.5
    # run
    workers: int = 32
    episodes_per_worker: int = 8   # episodes per iteration = workers * episodes_per_worker
    iters: int = 150
    eval_every: int = 10
    seed: int = 0


# ---------- workers ----------

_W: dict = {}


def _init_worker(cfg: dict):
    torch.set_num_threads(1)
    _W["cfg"] = cfg
    _W["policy"] = make_policy(cfg["architecture"], cfg["width"], cfg["layers"], cfg["use_context"])


def _load(state):
    _W["policy"].load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})


def _rollout(args):
    """Play episodes with the sampled policy. Returns (steps, episode summaries)."""
    state, seed = args
    cfg = _W["cfg"]
    _load(state)
    torch.manual_seed(seed)
    env = CompilerEnv([make(n) for n in cfg["circuits"]], seed=seed, max_steps=cfg["max_steps"])
    steps, episodes = [], []
    for _ in range(cfg["episodes_per_worker"]):
        env.reset()
        obs, done, traj = env.observe(), False, []
        while not done:
            a, logp, v = act(_W["policy"], obs)
            nxt, r, done = env.step_index(to_env_action(a, obs))
            traj.append([obs, a, logp, v, r])
            obs = nxt
        # GAE; the episode always ends (STOP, no moves left, or the step cap), value after it is 0
        adv, last, next_v = [0.0] * len(traj), 0.0, 0.0
        for t in reversed(range(len(traj))):
            delta = traj[t][4] + cfg["gamma"] * next_v - traj[t][3]
            last = delta + cfg["gamma"] * cfg["lam"] * last
            adv[t], next_v = last, traj[t][3]
        for (o, a, logp, v, r), ad in zip(traj, adv):
            steps.append((o, a, logp, ad, ad + v))
        episodes.append(dict(ret=sum(s[4] for s in traj), steps=len(traj)))
    return steps, episodes


def _eval_task(args):
    """Play one benchmark task with the argmax policy. Returns its return and moves."""
    state, task, max_steps = args
    _load(state)
    mk = make(task["circuit"])
    env = CompilerEnv([mk], max_steps=max_steps)
    env.reset(circuit=mk, N=task["N"], t_react=task["t_react"])
    obs, done, ret = env.observe(), False, 0.0
    while not done:
        a, _, _ = act(_W["policy"], obs, greedy=True)
        obs, r, done = env.step_index(to_env_action(a, obs))
        ret += r
    return dict(ret=ret, moves=[h[0] for h in env.state.history])


def make_pool(cfg: Config):
    return mp.get_context("fork").Pool(cfg.workers, initializer=_init_worker, initargs=(asdict(cfg),))


def numpy_state(policy: Policy):
    return {k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()}


def collect(pool, policy: Policy, cfg: Config, it: int):
    state = numpy_state(policy)
    jobs = [(state, cfg.seed * 1_000_003 + it * 1009 + w) for w in range(cfg.workers)]
    steps, episodes = [], []
    for s, e in pool.map(_rollout, jobs):
        steps += s
        episodes += e
    return steps, episodes


def evaluate(pool, policy: Policy, tasks: list[dict], max_steps: int):
    state = numpy_state(policy)
    return pool.map(_eval_task, [(state, t, max_steps) for t in tasks])


# ---------- the update ----------

def update(policy: Policy, opt, steps, cfg: Config, device) -> dict:
    obs = [s[0] for s in steps]
    actions = torch.tensor([s[1] for s in steps], dtype=torch.long)
    old_logp = torch.tensor([s[2] for s in steps], dtype=torch.float32)
    adv = torch.tensor([s[3] for s in steps], dtype=torch.float32)
    ret = torch.tensor([s[4] for s in steps], dtype=torch.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n, stats = len(steps), []
    for _ in range(cfg.epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, cfg.minibatch):
            idx = perm[i:i + cfg.minibatch]
            b = collate([obs[j] for j in idx]).to(device)
            node_logits, stop_logits, value = policy(b)
            logp, ent = log_probs_and_entropy(node_logits, stop_logits, b, actions[idx].to(device))
            a, r = adv[idx].to(device), ret[idx].to(device)
            if cfg.clip is None:
                pg = -(logp * a).mean()
            else:
                ratio = torch.exp(logp - old_logp[idx].to(device))
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            v_loss = ((value - r) ** 2).mean()
            loss = pg + cfg.value_coef * v_loss - cfg.entropy_coef * ent.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()
            stats.append((pg.item(), v_loss.item(), ent.mean().item()))
    pg, vl, en = np.mean(stats, axis=0)
    return dict(policy_loss=float(pg), value_loss=float(vl), entropy=float(en))
