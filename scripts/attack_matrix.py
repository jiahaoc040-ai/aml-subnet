"""Attack matrix: how each gaming strategy fares under the deployed scoring code.

    python scripts/attack_matrix.py --rounds 160       # writes docs/ATTACK_MATRIX.md (10-15 min)

Simulates a running subnet: the same ContributionBook the validator uses is fed
round after round. Each attack is repeated with three different models as the
attacker's; every cell is the average, with the worst case for us in brackets.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we parallelise over processes instead

import argparse  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aml.features import account_features, baselines  # noqa: E402
from aml.generator import generate  # noqa: E402
from aml.model import TRAIN_SEED_BASE, train  # noqa: E402
from aml.scoring import (LEAD_MARGIN, MIN_CONTRIBUTION, NOISE_MARGIN, REWARD_POWER, ContributionBook,  # noqa: E402
                         average_precision, copy_groups)

# name: (training graphs, seed block). m0-m2 are equals; "strong" has three times the data.
MODELS = {"m0": (30, 0), "m1": (30, 1), "m2": (30, 2), "x0": (30, 5), "x1": (30, 6), "strong": (90, 4)}
OWNERS = ("m0", "m1", "m2")
NOISE = (0.0, 0.05, 0.1, 0.3, 0.5, 1.0)
WARMUP = 40
JOIN = 60
DATA = []


def _train(item):
    name, (n, block) = item
    return name, train(n, TRAIN_SEED_BASE + block * 500_000)


def _round(job):
    seed, models = job
    g = generate(seed)
    x = account_features(g.public)
    b = baselines(g.public)
    bar = max(average_precision(g.labels, v) for v in b.values()) + NOISE_MARGIN * g.labels.mean()
    lazy = {"all_same": np.ones(g.n), "volume": b["total_amount"], "degree": b["degree"],
            "pagerank": b["pagerank"], "fan_in": b["fan_in"]}
    return g.labels, bar, {k: m.predict_proba(x)[:, 1] for k, m in models.items()}, lazy


def simulate(cfg):
    """Returns per-round {miner: weight}. cfg: owner, copies, noise, copies_first, extra models, join round, lazy."""
    owner, copies, noise, first, extra, join, lazy = cfg
    rng = np.random.default_rng(11)
    book, out = ContributionBook(), []
    # The attacker's source registers last among equals, the least favourable place for it.
    honest = [m for m in OWNERS if m != owner] + [owner]
    for r, (y, bar, preds, lz) in enumerate(DATA):
        z = np.log(preds[owner] + 1e-9) - np.log(1 - preds[owner] + 1e-9)
        clones = {f"copy{i}": z + rng.normal(0, noise * z.std(), len(z)) if noise else z for i in range(copies)}
        ans = dict(clones) if first else {}
        ans.update({k: preds[k] for k in honest})
        ans.update(clones)
        ans.update({k: preds[k] for k in extra if r >= join})
        if lazy:
            ans.update(lz)
            ans["random"] = rng.random(len(y))
        res = {"bar": bar, "miners": {k: {"ap": average_precision(y, v)} for k, v in ans.items()}}
        book.update(y, ans, res)
        out.append(dict(zip(ans, book.weights(list(ans)))))
    return cfg, out


def old_share(owner, copies, noise):
    """Owner's share under the previous rule: (gain / copy group size) ** 3, per round."""
    rng, s = np.random.default_rng(11), []
    for y, bar, preds, _ in DATA[:40]:
        z = np.log(preds[owner] + 1e-9) - np.log(1 - preds[owner] + 1e-9)
        ans = {k: preds[k] for k in OWNERS}
        ans.update({f"copy{i}": z + rng.normal(0, noise * z.std(), len(z)) for i in range(copies)})
        grp = copy_groups(ans)
        q = {k: (max(0.0, average_precision(y, v) - bar) / len(grp[k])) ** 3 for k, v in ans.items()}
        s.append(sum(v for k, v in q.items() if k == owner or k.startswith("copy")) / max(sum(q.values()), 1e-12))
    return float(np.mean(s))


def _old(a):
    return a, old_share(*a)


def mean_share(hist, keys, start=WARMUP):
    return float(np.mean([sum(w for k, w in h.items() if k in keys or k.startswith("copy")) for h in hist[start:]]))


def main():
    global DATA
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=160)
    p.add_argument("--procs", type=int, default=os.cpu_count())
    p.add_argument("--out", default="docs/ATTACK_MATRIX.md")
    a = p.parse_args()
    with Pool(a.procs) as pool:
        models = dict(pool.map(_train, MODELS.items(), 1))
        seeds = np.random.default_rng(2026).integers(1, 9_000_000, a.rounds)
        DATA = pool.map(_round, [(int(s), models) for s in seeds], 8)
    print("data ready", flush=True)

    jobs = [(o, 0, 0.0, False, (), 0, False) for o in OWNERS]
    jobs += [(o, c, s, f, (), 0, False) for o in OWNERS for c in (1, 19) for s in NOISE for f in (False, True)]
    jobs += [(o, 0, 0.0, False, e, 0, False) for o in OWNERS for e in (("x0",), ("x0", "x1"))]
    jobs += [("m0", 0, 0.0, False, ("strong",), JOIN, False), ("m0", 0, 0.0, False, (), 0, True)]
    with Pool(a.procs) as pool:  # forked now, so workers see DATA
        sims = dict(pool.imap(simulate, jobs))
        old = dict(pool.imap(_old, [(o, c, s) for o in OWNERS for c, s in [(0, 0.0)] + [(19, s) for s in NOISE]]))
    solo = {o: mean_share(sims[o, 0, 0.0, False, (), 0, False], {o}) for o in OWNERS}

    L = ["# Attack matrix", "",
         f"Generated by `scripts/attack_matrix.py`: {a.rounds} simulated rounds per scenario with the deployed scoring code "
         f"(reward power {REWARD_POWER}, lead margin {LEAD_MARGIN}, minimum contribution {MIN_CONTRIBUTION}); the first "
         f"{WARMUP} rounds are warm-up and not counted. Offline simulation on synthetic graphs.", ""]
    emit = lambda *x: (L.extend(x), print("\n".join(x), flush=True))

    h = sims["m0", 0, 0.0, False, (), 0, True]
    aps = {k: np.mean([average_precision(y, z[k]) for y, _, _, z in DATA]) for k in DATA[0][3]}
    aps["random"] = np.mean([y.mean() for y, *_ in DATA])
    emit("## Lazy strategies", "", "| Strategy | Mean AP | Mean weight | Highest weight in any round |", "|---|---|---|---|")
    for k in ["all_same", "volume", "degree", "pagerank", "fan_in", "random"]:
        w = [x[k] for x in h[WARMUP:]]
        emit(f"| {k} | {aps[k]:.3f} | {np.mean(w):.2%} | {np.max(w):.2%} |")
    emit("", f"Honest models in the same rounds: mean AP {np.mean([average_precision(y, d['m0']) for y, _, d, _ in DATA]):.3f}; "
         f"mean bar {np.mean([b for _, b, *_ in DATA]):.3f}.", "")

    emit("## One owner, many copies", "", "Owner's total reward relative to running one miner, against two equally good rivals. "
         "Average over three owners (worst case in brackets). \"Copies first\" = copies registered before everyone else.", "",
         "| Noise in copies | 1 copy | 19 copies | 19 copies first | 19 copies, previous scoring |", "|---|---|---|---|---|")
    for s in NOISE:
        cell = []
        for c, f in ((1, False), (19, False), (19, True)):
            x = [mean_share(sims[o, c, s, f, (), 0, False], {o}) / solo[o] for o in OWNERS]
            cell.append(f"{np.mean(x):.2f}× ({max(x):.2f}×)")
        x = [old[o, 19, s] / old[o, 0, 0.0] for o in OWNERS]
        emit(f"| {s} | " + " | ".join(cell) + f" | {np.mean(x):.2f}× ({max(x):.2f}×) |")

    emit("", "## One owner, several separately trained models", "", "Not copies: each was trained on different graphs, so each can add something.", "",
         "| Models run by the owner | Owner's reward vs. one model |", "|---|---|")
    for e in (("x0",), ("x0", "x1")):
        x = [mean_share(sims[o, 0, 0.0, False, e, 0, False], {o, *e}) / solo[o] for o in OWNERS]
        emit(f"| {1 + len(e)} | {np.mean(x):.2f}× ({max(x):.2f}×) |")

    h0 = sims["m0", 0, 0.0, False, (), 0, False]
    ranked = np.mean([sorted(x.values(), reverse=True) for x in h0[WARMUP:]], axis=0)
    emit("", "## Concentration and newcomers", "", "Three equally good models, average share in a round: "
         + ", ".join(f"no. {i + 1} {v:.0%}" for i, v in enumerate(ranked)) + ".")
    h = sims["m0", 0, 0.0, False, ("strong",), JOIN, False]
    w = [x.get("strong", 0.0) for x in h]
    lead = next((r - JOIN for r in range(JOIN, len(h)) if w[r] >= max(h[r].values()) and w[r] > 0), None)
    gap = [np.mean([average_precision(y, d[k]) for y, _, d, _ in DATA]) for k in ("strong", "m0")]
    emit("", f"A better model (AP {gap[0]:.3f} vs {gap[1]:.3f}) joining at round {JOIN}: "
         + ", ".join(f"{w[JOIN + k]:.0%} after {k} rounds" for k in (10, 20, 40, 60, 80) if JOIN + k < len(w))
         + (f". It becomes the best paid miner after {lead} rounds." if lead is not None else ". It did not become the best paid miner."))
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
