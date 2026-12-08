"""
Evaluate a trained policy (argmax play) on all 75 benchmark tasks.

    python -m <repo_folder>.scripts.evaluate runs/seed0/best.pt [runs/seed1/best.pt ...] --out results.json

Prints, per circuit family and for held-out circuits: mean return of greedy,
the policy (mean and std over the given checkpoints = seeds) and the best
known circuit, and the fraction of the greedy-to-best gap closed on tasks where greedy is not optimal.
--verify also checks final circuits against the input with the equivalence
checker on the circuits small enough to simulate.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from ..benchmark import make, score
from ..env import CompilerEnv
from ..policy import act, make_policy, to_env_action
from ..ppo import Config, evaluate, make_pool
from ..verify import equivalent
from .train import BENCH, gap_closed

VERIFIABLE = ("adder3", "adder4", "fanout3", "fanout4", "fanout5", "mqft3", "mqft4", "qft4",
              "lookup4", "lookup6")


def verify(policy, tasks, max_steps):
    ok = []
    for t in tasks:
        if t["circuit"] not in VERIFIABLE or t["spare"] not in (4, 400):
            continue
        mk = make(t["circuit"])
        env = CompilerEnv([mk], max_steps=max_steps)
        env.reset(circuit=mk, N=t["N"], t_react=t["t_react"])
        obs, done = env.observe(), False
        while not done:
            a, _, _ = act(policy, obs, greedy=True)
            obs, _, done = env.step_index(to_env_action(a, obs))
        ok.append((t["circuit"], t["N"], bool(equivalent(env.original, env.state.dag, trials=1))))
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--out", default="results.json")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    tasks = json.load(open(BENCH))
    rets, moves = [], []
    for ck in a.checkpoints:
        d = torch.load(ck, map_location="cpu")
        cfg = Config(**{**d["config"], "workers": a.workers})
        cfg.circuits = tuple(cfg.circuits)
        policy = make_policy(cfg.architecture, cfg.width, cfg.layers, cfg.use_context)
        policy.load_state_dict(d["model"])
        pool = make_pool(cfg)
        res = evaluate(pool, policy, tasks, cfg.max_steps)
        pool.close()
        rets.append([r["ret"] for r in res])
        moves.append([r["moves"] for r in res])
        if a.verify:
            v = verify(policy, tasks, cfg.max_steps)
            print(f"{ck}: verified {sum(x[2] for x in v)}/{len(v)} final circuits", [x for x in v if not x[2]])
    rets = np.array(rets)                                   # [seeds, tasks]
    rows = [dict(circuit=t["circuit"], family=t["family"], held_out=t["held_out"], N=t["N"], spare=t["spare"],
                 greedy=t["greedy"], best_known=t["best_known"], literature=t["literature"],
                 policy=rets[:, i].tolist(), policy_mean=float(rets[:, i].mean()),
                 score=[score(t, r) for r in rets[:, i]], moves=moves[0][i])
            for i, t in enumerate(tasks)]
    json.dump(rows, open(a.out, "w"), indent=1)

    groups = defaultdict(list)
    for r in rows:
        groups[("held-out " if r["held_out"] else "") + r["family"]].append(r)
    print(f"\n{'group':16} {'tasks':>5} {'greedy':>7} {'policy':>14} {'best':>6} {'gap tasks':>9} {'gap closed':>20}")
    for g, rs in groups.items():
        per_seed = np.array([[r["policy"][s] for r in rs] for s in range(len(rets))]).mean(1)
        gap = [r for r in rs if r["score"][0] is not None]
        sc = np.array([gap_closed(gap, [r["policy"][s] for r in gap]) for s in range(len(rets))]) if gap else None
        print(f"{g:16} {len(rs):5d} {np.mean([r['greedy'] for r in rs]):7.3f} "
              f"{per_seed.mean():7.3f} ± {per_seed.std():.3f} {np.mean([r['best_known'] for r in rs]):6.3f} "
              f"{len(gap):9d} " + (f"{sc.mean():13.3f} ± {sc.std():.3f}" if gap else f"{'--':>20}"))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
