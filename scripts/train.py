"""
Train a policy with PPO and log progress.

Run from the directory that CONTAINS the repo folder:
    python -m <repo_folder>.scripts.train --seed 0 --out runs/seed0 --device cuda:0

Writes into --out:
    config.json   every setting of the run
    log.jsonl     one line per iteration (sampled return, losses, timing), and,
                  every --eval_every iterations, benchmark results of the argmax policy
    last.pt, best.pt   checkpoints (best = highest mean score on training gap tasks)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, fields

import numpy as np
import torch

from ..benchmark import CIRCUITS, score
from ..policy import make_policy
from ..ppo import Config, collect, evaluate, make_pool, update

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark.json")


def gap_closed(tasks, rets):
    """Fraction of the greedy-to-best gap closed, pooled over the tasks that have a gap:
    sum(R_policy - R_greedy) / sum(R_best - R_greedy). 0 = greedy, 1 = best known.
    Pooled (not a mean of per-task scores) so tasks with a tiny gap do not dominate."""
    num = sum(r - t["greedy"] for t, r in zip(tasks, rets) if score(t, r) is not None)
    den = sum(t["best_known"] - t["greedy"] for t, r in zip(tasks, rets) if score(t, r) is not None)
    return float(num / den) if den > 0 else None


def summarize(tasks, results):
    """Benchmark summary for training circuits and held-out circuits separately:
    gap closed on tasks where greedy is not optimal, and mean (policy - greedy)
    return on the tasks where it is."""
    out = {}
    for split, held in (("train", False), ("heldout", True)):
        sel = [(t, r["ret"]) for t, r in zip(tasks, results) if t["held_out"] == held]
        ts, rs = [x[0] for x in sel], [x[1] for x in sel]
        diff = [r - t["greedy"] for t, r in sel if score(t, r) is None]
        out[f"{split}_gap_score"] = gap_closed(ts, rs)
        out[f"{split}_nogap_diff"] = float(np.mean(diff)) if diff else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reinforce", action="store_true", help="REINFORCE with baseline: no clipping, 1 epoch")
    p.add_argument("--no_context", action="store_true", help="ablation: hide the machine from the policy")
    p.add_argument("--circuits", nargs="+", default=None)
    for f in fields(Config):
        if f.name not in ("circuits", "clip", "use_context"):
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = p.parse_args()
    kw = {f.name: getattr(a, f.name) for f in fields(Config) if hasattr(a, f.name) and f.name != "circuits"}
    cfg = Config(**kw)
    if a.circuits:
        cfg.circuits = tuple(a.circuits)
    if a.reinforce:
        cfg.clip, cfg.epochs = None, 1
    cfg.use_context = not a.no_context
    assert not any(CIRCUITS[c][2] for c in cfg.circuits), "held-out circuits must not be trained on"

    os.makedirs(a.out, exist_ok=True)
    json.dump(asdict(cfg), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tasks = json.load(open(BENCH))
    pool = make_pool(cfg)                      # fork CPU workers before creating a CUDA context
    policy = make_policy(cfg.architecture, cfg.width, cfg.layers, cfg.use_context).to(a.device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    best, episodes, t0 = -1e9, 0, time.time()
    print(f"device {a.device}, {cfg.workers} workers, {cfg.workers * cfg.episodes_per_worker} episodes per iteration")

    for it in range(cfg.iters + 1):
        row = dict(iter=it, episodes=episodes, time=time.time() - t0)
        if it % cfg.eval_every == 0 or it == cfg.iters:
            res = evaluate(pool, policy, tasks, cfg.max_steps)
            row.update(summarize(tasks, res))
            row["eval"] = [dict(circuit=t["circuit"], N=t["N"], ret=r["ret"]) for t, r in zip(tasks, res)]
            torch.save(dict(model=policy.state_dict(), config=asdict(cfg)), os.path.join(a.out, "last.pt"))
            if (row["train_gap_score"] or 0) + min(row["train_nogap_diff"] or 0, 0) > best:
                best = (row["train_gap_score"] or 0) + min(row["train_nogap_diff"] or 0, 0)
                torch.save(dict(model=policy.state_dict(), config=asdict(cfg)), os.path.join(a.out, "best.pt"))
            print(f"[eval] iter {it:4d}  train gap score {row['train_gap_score']:.3f}  "
                  f"no-gap diff {row['train_nogap_diff']:+.3f}  held-out gap score {row['heldout_gap_score']:.3f}  "
                  f"held-out no-gap diff {row['heldout_nogap_diff']:+.3f}", flush=True)
        if it < cfg.iters:
            steps, eps = collect(pool, policy, cfg, it)
            policy.train()
            row.update(update(policy, opt, steps, cfg, a.device))
            episodes += len(eps)
            row.update(sampled_return=float(np.mean([e["ret"] for e in eps])),
                       episode_steps=float(np.mean([e["steps"] for e in eps])), n_steps=len(steps))
            print(f"iter {it:4d}  episodes {episodes:6d}  return {row['sampled_return']:.3f}  "
                  f"steps {row['episode_steps']:.1f}  entropy {row['entropy']:.2f}  {time.time() - t0:.0f}s", flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
    pool.close()


if __name__ == "__main__":
    main()
