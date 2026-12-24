"""Chart what happened on chain, from a validator log.

    python scripts/plot_validator_log.py logs/validator.log --names 2=honest 3=copycat 4=volume 5=all_same

Writes <log dir>/onchain_weights.png and prints a summary table.
Only rounds from the most recent validator start are used.
"""

from __future__ import annotations

import argparse
import os
import re

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROUND = re.compile(r"Round (\d+): (\d+) accounts")
BAR = re.compile(r"Prevalence ([0-9.]+) .* bar ([0-9.]+)")
MINER = re.compile(r"uid +(\d+) +AP +([0-9.]+|timeout/invalid) +group (\d+) +(?:quality|contribution) ([-+0-9.]+) +weight ([0-9.]+)")
SET = re.compile(r"Weights set successfully")


def parse(path):
    runs, cur = [], None
    for raw in open(path, errors="ignore"):
        line = ANSI.sub("", raw)
        if "Starting validator loop" in line:
            cur = {"rounds": [], "sets": 0}
            runs.append(cur)
            continue
        if cur is None:
            continue
        m = ROUND.search(line)
        if m:
            cur["rounds"].append({"round": int(m.group(1)), "miners": {}, "bar": None})
            continue
        if not cur["rounds"]:
            continue
        r = cur["rounds"][-1]
        m = BAR.search(line)
        if m:
            r["prevalence"], r["bar"] = float(m.group(1)), float(m.group(2))
            continue
        m = MINER.search(line)
        if m:
            ap = None if m.group(2) == "timeout/invalid" else float(m.group(2))
            r["miners"][int(m.group(1))] = {"ap": ap, "group": int(m.group(3)), "weight": float(m.group(5))}
            continue
        if SET.search(line):
            cur["sets"] += 1
    runs = [r for r in runs if r["rounds"]]
    if not runs:
        raise SystemExit("no scored rounds found in the log")
    run = runs[-1]
    run["rounds"] = [r for r in run["rounds"] if r["miners"]]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default="logs/validator.log")
    ap.add_argument("--names", nargs="*", default=["2=honest", "3=copycat", "4=volume", "5=all_same"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = dict(n.split("=", 1) for n in a.names)
    run = parse(a.log)
    rounds = run["rounds"]
    uids = sorted({u for r in rounds for u in r["miners"]})
    label = lambda u: f"uid {u} {names.get(str(u), '')}".strip()

    print(f"rounds scored: {len(rounds)}   weights set on chain: {run['sets']}")
    print(f"mean bar (best baseline + margin): {sum(r['bar'] for r in rounds) / len(rounds):.3f}")
    for u in uids:
        aps = [r["miners"][u]["ap"] for r in rounds if u in r["miners"] and r["miners"][u]["ap"] is not None]
        last = rounds[-1]["miners"].get(u, {})
        print(f"  {label(u):18s} mean AP {sum(aps) / max(len(aps), 1):.3f}   "
              f"group {last.get('group', '-')}   final weight {last.get('weight', 0):.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(1, len(rounds) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    # Copies overlap exactly, so alternate solid/dashed lines to keep both visible.
    styles = [dict(linewidth=3.0, alpha=0.6), dict(linewidth=1.4, linestyle="--")]
    for i, u in enumerate(uids):
        st = styles[i % 2]
        ax1.plot(x, [r["miners"].get(u, {}).get("ap") or 0 for r in rounds], label=label(u), **st)
        ax2.plot(x, [r["miners"].get(u, {}).get("weight", 0) for r in rounds], label=label(u), **st)
    ax1.plot(x, [r["bar"] for r in rounds], color="black", linestyle=":", linewidth=1.4,
             label="bar (best baseline + margin)")
    ax1.set_title("Average precision per round (local chain)")
    ax1.set_xlabel("round")
    ax1.set_ylabel("AP")
    ax2.set_title("Weight set by the validator")
    ax2.set_xlabel("round")
    ax2.set_ylabel("weight")
    ax2.set_ylim(-0.02, 1.02)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{len(rounds)} rounds on chain, weights committed {run['sets']} times")
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.log)), "onchain_weights.png")
    fig.savefig(out)
    print("chart:", out)


if __name__ == "__main__":
    main()
