"""Per-account features from a transaction graph (used by the learned miner)."""
from collections import defaultdict

import numpy as np

from generator import DAY, REPORT_THRESHOLD

BASE_NAMES = [
    "log_in_sum", "log_out_sum", "in_cnt", "out_cnt", "uniq_in", "uniq_out",
    "flow_balance", "log_in_mean", "log_out_mean", "in_amt_cv", "out_amt_cv",
    "near_thr_in", "near_thr_out", "min_in_to_out_hours", "share_out_within_2d",
    "round_trip_partner", "in_loop", "burstiness_in", "burstiness_out",
]


def _cv(x):
    if len(x) < 2:
        return 0.0
    m = np.mean(x)
    return float(np.std(x) / m) if m > 0 else 0.0


def _burst(times):
    """Share of transfers that fall in the busiest 3-day span."""
    if len(times) < 2:
        return 0.0
    t = np.sort(times)
    j, best = 0, 1
    for i in range(len(t)):
        while t[i] - t[j] > 3 * DAY:
            j += 1
        best = max(best, i - j + 1)
    return best / len(t)


def account_features(graph: dict) -> np.ndarray:
    n = len(graph["accounts"])
    ins = defaultdict(list)   # node -> list of (src, amt, t)
    outs = defaultdict(list)  # node -> list of (dst, amt, t)
    for s, d, a, t in graph["transfers"]:
        s, d = int(s), int(d)
        outs[s].append((d, a, t))
        ins[d].append((s, a, t))

    big_out = {i: [(d, t) for d, a, t in outs[i] if a >= 1_000] for i in range(n)}

    def in_loop(start):
        stack, seen = [(start, 0, -1.0)], set()
        while stack:
            node, depth, tp = stack.pop()
            for nxt, t in big_out[node]:
                if t < tp:
                    continue
                if nxt == start and depth >= 2:
                    return 1.0
                if depth < 6 and (nxt, depth) not in seen:
                    seen.add((nxt, depth))
                    stack.append((nxt, depth + 1, t))
        return 0.0

    X = np.zeros((n, len(BASE_NAMES)), dtype=np.float32)
    for i in range(n):
        ia = np.array([a for _, a, _ in ins[i]]) if ins[i] else np.zeros(0)
        oa = np.array([a for _, a, _ in outs[i]]) if outs[i] else np.zeros(0)
        it = np.array([t for _, _, t in ins[i]]) if ins[i] else np.zeros(0)
        ot = np.array([t for _, _, t in outs[i]]) if outs[i] else np.zeros(0)
        in_sum, out_sum = float(ia.sum()), float(oa.sum())
        # time from a large incoming transfer to the next outgoing transfer
        gap = 30 * 24.0
        if len(it) and len(ot):
            big_in_t = it[ia >= 1_000] if (ia >= 1_000).any() else np.zeros(0)
            for t_in in big_in_t:
                later = ot[ot >= t_in]
                if len(later):
                    gap = min(gap, float((later.min() - t_in) / 3600))
        within = 0.0
        if out_sum > 0 and len(it):
            first_in = it.min()
            within = float(oa[(ot >= first_in) & (ot <= first_in + 2 * DAY)].sum() / out_sum)
        in_src = {s for s, _, _ in ins[i]}
        out_dst = {d for d, _, _ in outs[i]}
        X[i] = [
            np.log1p(in_sum), np.log1p(out_sum), len(ia), len(oa), len(in_src), len(out_dst),
            (min(in_sum, out_sum) / max(in_sum, out_sum)) if max(in_sum, out_sum) > 0 else 0.0,
            np.log1p(ia.mean()) if len(ia) else 0.0, np.log1p(oa.mean()) if len(oa) else 0.0,
            _cv(ia), _cv(oa),
            float(((ia >= 0.8 * REPORT_THRESHOLD) & (ia < REPORT_THRESHOLD)).sum()),
            float(((oa >= 0.8 * REPORT_THRESHOLD) & (oa < REPORT_THRESHOLD)).sum()),
            gap, within,
            float(len(in_src & out_dst) > 0),
            in_loop(i) if in_sum >= 1_000 else 0.0,
            _burst(it), _burst(ot),
        ]

    # One-hop context: mean and max of neighbours' features (laundering is a group activity).
    nbr = [list({d for d, _, _ in outs[i]} | {s for s, _, _ in ins[i]}) for i in range(n)]
    mean_n = np.zeros_like(X)
    max_n = np.zeros_like(X)
    for i in range(n):
        if nbr[i]:
            mean_n[i] = X[nbr[i]].mean(axis=0)
            max_n[i] = X[nbr[i]].max(axis=0)
    # Rank-normalise volume features within the round so absolute money size matters less.
    ranks = np.argsort(np.argsort(X[:, :2], axis=0), axis=0) / max(n - 1, 1)
    return np.hstack([X, ranks.astype(np.float32), mean_n, max_n])
