"""Offline cheater arena: runs the validator's scoring loop without a chain.

    python scripts/arena.py --rounds 40 --out arena

Miners:
  honest_a   reference model (trained on seeds 10,000,000+)
  honest_b   same model family, trained on different seeds (earns only what it adds)
  copycat    honest_a's answer with tiny noise, on another hotkey (must earn nothing)
  all_same   reports every account as suspicious
  volume     ranks by total amount
  degree     ranks by number of transfers
  random     random scores
Writes <out>/arena.csv and <out>/arena.png.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aml.generator import generate  # noqa: E402
from aml.model import TRAIN_SEED_BASE, predict, train  # noqa: E402
from aml.scoring import ContributionBook, score_round  # noqa: E402

MINERS = ["honest_a", "honest_b", "copycat", "all_same", "volume", "degree", "random"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train-graphs", type=int, default=30)
    ap.add_argument("--out", default="arena")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("training reference models ...", flush=True)
    model_a = train(a.train_graphs, TRAIN_SEED_BASE)
    model_b = train(a.train_graphs, TRAIN_SEED_BASE + 500_000)
    rng = np.random.default_rng(a.seed)
    book = ContributionBook()
    rows = []
    for r in range(a.rounds):
        g = generate(int(rng.integers(0, 2**31 - 1)))
        pub = g.public
        ha = predict("honest", pub, model_a)
        answers = {
            "honest_a": ha,
            "honest_b": predict("honest", pub, model_b),
            "copycat": ha + rng.normal(0, 1e-4, size=ha.shape),
            "all_same": predict("all_same", pub),
            "volume": predict("volume", pub),
            "degree": predict("degree", pub),
            "random": predict("random", pub, rng=rng),
        }
        res = score_round(g.labels, pub, answers)
        book.update(g.labels, answers, res)
        w = book.weights(MINERS)
        row = {"round": r + 1, "bar": round(res["bar"], 4), "prevalence": round(res["prevalence"], 4)}
        for k, wk in zip(MINERS, w):
            row[f"ap_{k}"] = round(res["miners"][k]["ap"], 4)
            row[f"group_{k}"] = res["miners"][k]["group"]
            row[f"w_{k}"] = round(float(wk), 4)
        rows.append(row)
        print(f"round {r + 1:3d}  bar={res['bar']:.3f}  "
              + "  ".join(f"{k}={wk:.2f}" for k, wk in zip(MINERS, w)), flush=True)

    with open(os.path.join(a.out, "arena.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print("\nmean AP per miner:")
    for k in MINERS:
        print(f"  {k:9s} {np.mean([x[f'ap_{k}'] for x in rows]):.3f}")
    print(f"  {'best baseline':9s} {np.mean([x['bar'] for x in rows]):.3f}")
    print("final weights:", {k: rows[-1][f'w_{k}'] for k in MINERS})
    _plot(rows, os.path.join(a.out, "arena.png"))


def _plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping chart")
        return
    x = [r["round"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    for k in MINERS:
        ax.plot(x, [r[f"w_{k}"] for r in rows], label=k, linewidth=2 if k.startswith("honest") else 1.4)
    ax.set_xlabel("round")
    ax.set_ylabel("weight")
    ax.set_title("Cheaters and copies earn nothing; independent models are paid for what they add")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    print("chart:", path)


if __name__ == "__main__":
    main()
