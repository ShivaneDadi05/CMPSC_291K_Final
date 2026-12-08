"""
Plots for the paper and slides, from training logs and evaluation results.

    python -m <repo_folder>.scripts.plots --logs runs/seed0/log.jsonl runs/seed1/log.jsonl ... \
        [--results results.json] --out figures

learning_curve.png   benchmark score of the argmax policy vs training episodes (mean and range over seeds)
policy_vs_N.png      (with --results) return vs machine size for greedy, the policy and the best known
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def learning_curve(logs, out):
    runs = [[json.loads(l) for l in open(p)] for p in logs]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for key, label, col in (("train_gap_score", "training circuits", "#C0392B"),
                            ("heldout_gap_score", "held-out circuits", "#185FA5")):
        xs = [r["episodes"] for r in runs[0] if r.get(key) is not None]
        ys = np.array([[r[key] for r in run if r.get(key) is not None][:len(xs)] for run in runs])
        ax.plot(xs, ys.mean(0), color=col, lw=3, label=f"{label} ({len(runs)} seed{'s' if len(runs) > 1 else ''})")
        ax.fill_between(xs, ys.min(0), ys.max(0), color=col, alpha=0.2, lw=0)
    ax.set_ylim(-0.5, 1.1)
    ax.axhline(0, color="gray", lw=1.5, ls="--")
    ax.axhline(1, color="gray", lw=1.5, ls="--")
    ax.text(ax.get_xlim()[1], 0.02, "greedy", ha="right", va="bottom", color="gray")
    ax.text(ax.get_xlim()[1], 1.02, "best known", ha="right", va="bottom", color="gray")
    ax.set_xlabel("training episodes")
    ax.set_ylabel("gap closed on tasks where greedy fails")
    ax.set_title("Learned policy vs greedy and best known", loc="left")
    ax.legend(loc="center right")
    fig.savefig(os.path.join(out, "learning_curve.png"))
    plt.close(fig)


def policy_vs_N(results, out, circuits=("qft6", "qft8", "fanout4", "fanout5")):
    rows = json.load(open(results))
    fig, axes = plt.subplots(1, len(circuits), figsize=(5.2 * len(circuits), 5.4), sharey=False)
    for ax, c in zip(axes, circuits):
        rs = sorted((r for r in rows if r["circuit"] == c), key=lambda r: r["N"])
        N = [r["N"] for r in rs]
        ax.plot(N, [r["best_known"] for r in rs], color="gray", lw=2.5, marker="o", label="best known")
        ax.plot(N, [r["greedy"] for r in rs], color="#1B365D", lw=2.5, marker="s", label="greedy")
        pol = np.array([r["policy"] for r in rs])
        ax.errorbar(N, pol.mean(1), yerr=pol.std(1), color="#C0392B", lw=3, marker="D", capsize=4, label="policy")
        ax.set_xscale("log")
        ax.set_title(c + (" (held out)" if rs[0]["held_out"] else ""), loc="left")
        ax.set_xlabel("logical qubits N")
    axes[0].set_ylabel("return  log(C start / C end)")
    axes[0].legend(loc="upper left")
    fig.savefig(os.path.join(out, "policy_vs_N.png"))
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", required=True)
    p.add_argument("--results", default=None)
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    learning_curve(a.logs, a.out)
    if a.results:
        policy_vs_N(a.results, a.out)
    print("wrote", os.listdir(a.out))