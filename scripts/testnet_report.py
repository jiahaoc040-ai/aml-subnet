"""Summarise a full testnet run (3 validators, 10 miners) from the validators' logs.

    python scripts/testnet_report.py logs/testnet_validator.log logs/testnet_validator2.log logs/testnet_validator3.log

Writes docs/TESTNET_3x10.md and docs/testnet_3x10.png.
"""

import argparse
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROUND = re.compile(r"(\S+ \S+?)\.\d+ .*Round (\d+): ")
MINER = re.compile(r"uid +(\d+) +AP +(\S+) +group \d+ +contribution \S+ +weight (\S+)")
NAMES = {10: "strong", 2: "honest", 8: "honest_b", 9: "honest_c", 3: "copycat", 11: "sybil",
         4: "volume", 12: "degree", 5: "all_same", 13: "random"}
WHAT = {"strong": "3× training data", "honest": "reference model", "honest_b": "same method, other training data",
        "honest_c": "same method, other training data", "copycat": "exact copy of honest", "sybil": "copy of honest with noise",
        "volume": "ranks by total amount", "degree": "ranks by number of transfers", "all_same": "same score for all",
        "random": "random scores"}
WARMUP = 80


def parse(path):
    times, ap, w, sets = [], [], [], 0
    for raw in open(path, errors="ignore"):
        line = ANSI.sub("", raw)
        sets += "Weights set successfully" in line
        m = ROUND.match(line)
        if m:
            times.append(m[1]); ap.append({}); w.append({})
            continue
        m = MINER.search(line)
        if m and w:
            ap[-1][int(m[1])] = np.nan if m[2].startswith("timeout") else float(m[2])
            w[-1][int(m[1])] = float(m[3])
    keep = [i for i in range(len(w)) if w[i]]
    grid = lambda rows, empty: np.array([[rows[i].get(u, empty) for u in NAMES] for i in keep])
    return {"times": [times[i] for i in keep], "ap": grid(ap, np.nan), "w": grid(w, 0.0), "sets": sets}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    a = p.parse_args()
    V = [parse(x) for x in a.logs]
    n = min(len(v["w"]) for v in V)
    names = list(NAMES.values())
    cos = lambda x, y: float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-12))
    pairs = [(i, j) for i in range(len(V)) for j in range(i)]
    agree = np.array([[cos(V[i]["w"][r], V[j]["w"][r]) for i, j in pairs] for r in range(n)])
    asked = sum(v["ap"].size for v in V)
    lost = sum(int(np.isnan(v["ap"]).sum()) for v in V)

    L = ["# Testnet run: 3 validators, 10 miners (NetUID 741)", "",
         f"{V[0]['times'][0]} to {max(v['times'][-1] for v in V)} (UTC+8), current scoring. All nodes were run by us on one computer; "
         "validators drew separate secret graphs and shared nothing.", "",
         f"- Rounds scored: {sum(len(v['w']) for v in V):,} ({', '.join(str(len(v['w'])) for v in V)})",
         f"- Answers requested: {asked:,}; missing: {lost} ({lost / asked:.2%})",
         f"- Weights set on chain: {sum(v['sets'] for v in V)} times",
         f"- Agreement after round {WARMUP}: median cosine similarity between validators' weights {np.median(agree[WARMUP:]):.3f}; "
         f"all pairs above 0.9 in {np.mean(agree[WARMUP:].min(1) > .9):.1%} of rounds; lowest {agree[WARMUP:].min():.2f}", "",
         f"| Miner | What it does | Mean AP | Mean weight after round {WARMUP} (validator 1 / 2 / 3) | Highest weight after round {WARMUP} |",
         "|---|---|---|---|---|"]
    for k, name in enumerate(names):
        ap = np.nanmean(np.concatenate([v["ap"][:, k] for v in V]))
        L.append(f"| {name} | {WHAT[name]} | {ap:.3f} | " + " / ".join(f"{v['w'][WARMUP:, k].mean():.3f}" for v in V)
                 + f" | {max(v['w'][WARMUP:, k].max() for v in V):.3f} |")
    print("\n".join(L))
    open("docs/TESTNET_3x10.md", "w").write("\n".join(L) + "\n")

    ink, mut, col = "#16202c", "#66717e", {"strong": "#0b6e4f", "honest": "#3b7dd8", "copies": "#d1495b", "lazy": "#8d99a6"}
    grp = {"strong": ["strong"], "honest": ["honest", "honest_b", "honest_c"], "copies": ["copycat", "sybil"],
           "lazy": ["volume", "degree", "all_same", "random"]}
    lab = {"strong": "strong (better model)", "honest": "3 other honest models, total", "copies": "2 copies, total", "lazy": "4 lazy strategies, total"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=160, sharey=True)
    for i, (ax, v) in enumerate(zip(axes, V)):
        x = np.arange(1, len(v["w"]) + 1)
        for g, ms in grp.items():
            ax.plot(x, v["w"][:, [names.index(m) for m in ms]].sum(1), color=col[g], lw=1.6, label=lab[g])
        ax.set_title(f"Validator {i + 1}", loc="left", color=ink, fontsize=12)
        ax.set_xlabel("round", color=mut); ax.set_ylim(-.03, 1.03); ax.grid(axis="y", alpha=.25)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("share of weight", color=mut)
    fig.suptitle("Three independent validators reach the same verdict: the better model is paid, copies are not",
                 x=.012, ha="left", fontsize=14, weight="bold", color=ink)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .97)); fig.savefig("docs/testnet_3x10.png", facecolor="white")


if __name__ == "__main__":
    main()
