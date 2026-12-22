"""Compare detectors against lazy strategies, with spread across rounds.

Three test settings, all on seeds that training never uses:
  public   - knobs drawn from the public ranges in generator.KNOB_RANGES
  shifted  - knobs drawn from ranges outside the public ones (stands in for a validator's
             private ranges: does a model trained on the public file still work?)
Usage: python benchmark.py [rounds] [--model extra_model.joblib --model-name name]
"""
import argparse
import random
import statistics

import joblib
import numpy as np

from baseline_miner_logic import detect as rules_detect
from features import account_features
from generator import generate_round
from learned_miner_logic import detect as learned_detect
from scoring import average_precision

SHIFTED_RANGES = {
    "shop_rate": (8.0, 11.0),
    "p2p_rate": (3.0, 4.5),
    "big_share": (0.09, 0.13),
    "agent_base": (0.02, 0.035),
    "decoy_mult": (1.4, 2.0),
    "scheme_scale": (0.6, 1.0),
    "fan_gap_days": (3.0, 4.5),
    "cycle_hop_h": (12.0, 20.0),
    "chain_hop_h": (8.0, 14.0),
    "smurf_low": (0.65, 0.75),
    "camo_mult": (1.6, 2.2),
}


def lazy_all(graph):
    return {a: 1.0 for a in graph["accounts"]}


_rnd = random.Random(0)


def lazy_random(graph):
    return {a: _rnd.random() for a in graph["accounts"]}


def lazy_volume(graph):
    vol = [0.0] * len(graph["accounts"])
    for s, d, amt, _ in graph["transfers"]:
        vol[int(s)] += amt
        vol[int(d)] += amt
    return {a: vol[i] for i, a in enumerate(graph["accounts"])}


def lazy_degree(graph):
    deg = [0] * len(graph["accounts"])
    for s, d, _, _ in graph["transfers"]:
        deg[int(s)] += 1
        deg[int(d)] += 1
    return {a: float(deg[i]) for i, a in enumerate(graph["accounts"])}


def model_detector(path):
    model = joblib.load(path)

    def fn(graph):
        p = model.predict_proba(account_features(graph))[:, 1]
        return {a: float(p[i]) for i, a in enumerate(graph["accounts"])}

    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", nargs="?", type=int, default=20)
    ap.add_argument("--model", default=None)
    ap.add_argument("--model-name", default="other model")
    args = ap.parse_args()

    strategies = {"learned detector": learned_detect}
    if args.model:
        strategies[args.model_name] = model_detector(args.model)
    strategies.update({
        "rule-based detector": rules_detect,
        "flag everyone": lazy_all,
        "random scores": lazy_random,
        "busiest by amount": lazy_volume,
        "busiest by count": lazy_degree,
    })

    for setting, ranges in (("public", None), ("shifted", SHIFTED_RANGES)):
        for difficulty in (0.2, 0.5, 0.8):
            results = {k: [] for k in strategies}
            sizes = []
            for r in range(args.rounds):
                seed = 1000 * r + int(difficulty * 10) + (500 if setting == "shifted" else 0)
                graph, labels = generate_round(seed=seed, difficulty=difficulty, knob_ranges=ranges)
                sizes.append((len(graph["transfers"]), len(labels)))
                for name, fn in strategies.items():
                    results[name].append(average_precision(fn(graph), labels, graph["accounts"]))
            tx, bad = (statistics.mean(x) for x in zip(*sizes))
            print(f"\n[{setting}] difficulty {difficulty}: {tx:.0f} transfers, {bad:.0f} illicit of 1000")
            for name, vals in results.items():
                v = np.array(vals)
                print(f"  {name:<22} AP mean {v.mean():.3f}  sd {v.std(ddof=1):.3f}  min {v.min():.3f}  max {v.max():.3f}")


if __name__ == "__main__":
    main()
