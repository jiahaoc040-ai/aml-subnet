"""Do independent validators, each with its own secret graphs, agree on the weights?

    python scripts/validator_agreement.py --rounds 240     # writes docs/VALIDATOR_AGREEMENT.md

Offline version of the full testnet line-up: 3 validators, 10 miners. Every
validator draws its own graphs and keeps its own history; nothing is shared.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aml.features import account_features, baselines  # noqa: E402
from aml.generator import generate  # noqa: E402
from aml.model import noisy_copy, train  # noqa: E402
from aml.scoring import NOISE_MARGIN, ContributionBook, average_precision  # noqa: E402

MODELS = {"honest": (40, 10_000_000), "honest_b": (40, 20_000_000), "honest_c": (40, 30_000_000), "strong": (120, 40_000_000)}
MINERS = ["honest", "honest_b", "honest_c", "strong", "copycat", "sybil", "volume", "degree", "all_same", "random"]


def _train(x):
    return x[0], train(*x[1])


def _round(job):
    seed, models = job
    g = generate(seed)
    x, b, rng = account_features(g.public), baselines(g.public), np.random.default_rng(seed)
    a = {k: m.predict_proba(x)[:, 1] for k, m in models.items()}
    a.update(copycat=a["honest"], sybil=noisy_copy(a["honest"], rng), volume=b["total_amount"], degree=b["degree"],
             all_same=np.ones(g.n), random=rng.random(g.n))
    bar = max(average_precision(g.labels, v) for v in b.values()) + NOISE_MARGIN * g.labels.mean()
    return g.labels, bar, a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=240)
    p.add_argument("--validators", type=int, default=3)
    p.add_argument("--out", default="docs/VALIDATOR_AGREEMENT.md")
    a = p.parse_args()
    with Pool(os.cpu_count()) as pool:
        models = dict(pool.map(_train, MODELS.items(), 1))
        seeds = np.random.default_rng(31).integers(1, 9_000_000, a.rounds * a.validators)
        data = pool.map(_round, [(int(s), models) for s in seeds], 8)
    W = np.zeros((a.validators, a.rounds, len(MINERS)))
    for v in range(a.validators):
        book = ContributionBook()
        for r in range(a.rounds):
            y, bar, ans = data[v * a.rounds + r]
            book.update(y, ans, {"bar": bar, "miners": {k: {"ap": average_precision(y, s)} for k, s in ans.items()}})
            W[v, r] = book.weights(MINERS)
    ap = {k: np.mean([average_precision(y, ans[k]) for y, _, ans in data]) for k in MINERS}
    pairs = [(i, j) for i in range(a.validators) for j in range(i)]
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    L = ["# Validator agreement", "", f"{a.validators} independent validators, {len(MINERS)} miners, {a.rounds} rounds each, "
         "offline simulation with the deployed scoring code. Each validator uses different graphs.", "",
         "| After round | Mean cosine similarity of weights | Lowest | Same best-paid miner |", "|---|---|---|---|"]
    for r in [x for x in (20, 40, 80, 120, 160, 240) if x <= a.rounds]:
        c = [cos(W[i, r - 1], W[j, r - 1]) for i, j in pairs]
        top = {int(np.argmax(W[v, r - 1])) for v in range(a.validators)}
        L.append(f"| {r} | {np.mean(c):.2f} | {min(c):.2f} | {'yes' if len(top) == 1 else 'no'} |")
    late = W[:, 40:].mean(1)
    L += ["", "Average weight after round 40:", "", "| Miner | Mean AP | " + " | ".join(f"Validator {v + 1}" for v in range(a.validators)) + " |",
          "|---|---|" + "---|" * a.validators]
    L += [f"| {k} | {ap[k]:.3f} | " + " | ".join(f"{late[v, i]:.3f}" for v in range(a.validators)) + " |" for i, k in enumerate(MINERS)]
    print("\n".join(L))
    open(a.out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
