"""Account-level features computed from the public part of a graph.

Used by the validator for the four public baselines, and by the reference
miner model. Everything here only uses what miners receive.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

DAY = 86_400
FAST = 36 * 3_600  # "forwarded quickly" window


def _bincount(idx, w, n):
    return np.bincount(idx, weights=w, minlength=n).astype(np.float64)


def pagerank(n, src, dst, w=None, d=0.85, iters=40):
    w = np.ones(len(src)) if w is None else np.asarray(w, dtype=np.float64)
    A = sp.csr_matrix((w, (src, dst)), shape=(n, n))
    out = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    P = sp.diags(inv) @ A
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        dangling = r[out == 0].sum()
        r = (1 - d) / n + d * (P.T @ r + dangling / n)
    return r


def _distinct(n, a, b):
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    return np.bincount(pairs[:, 0], minlength=n).astype(np.float64)


def baselines(g: dict) -> dict[str, np.ndarray]:
    """The four public, label-free heuristics every miner must beat."""
    n, src, dst, amt = g["n"], g["src"], g["dst"], g["amt"].astype(np.float64)
    return {
        "total_amount": _bincount(src, amt, n) + _bincount(dst, amt, n),
        "degree": _bincount(src, None, n) + _bincount(dst, None, n),
        "pagerank": pagerank(n, src, dst, amt),
        "fan_in": _distinct(n, dst, src),
    }


def _last_inflow(n, src, dst, amt, ts):
    """For each edge, time and amount of the sender's most recent inflow before it."""
    big = np.int64(ts.max()) + 2
    in_key = dst.astype(np.int64) * big + ts
    order = np.argsort(in_key, kind="stable")
    in_key_sorted = in_key[order]
    out_key = src.astype(np.int64) * big + ts
    pos = np.searchsorted(in_key_sorted, out_key, side="left") - 1
    valid = pos >= 0
    j = order[np.clip(pos, 0, None)]
    valid &= dst[j] == src  # inflow belongs to the same account
    gap = np.where(valid, ts - ts[j], np.inf)
    ratio = np.where(valid, amt / np.maximum(amt[j], 1e-6), 0.0)
    return gap, ratio


def account_features(g: dict) -> np.ndarray:
    n = g["n"]
    src, dst = g["src"].astype(np.int64), g["dst"].astype(np.int64)
    amt, ts = g["amt"].astype(np.float64), g["ts"].astype(np.int64)
    la = np.log1p(amt)

    out_amt, in_amt = _bincount(src, amt, n), _bincount(dst, amt, n)
    out_cnt, in_cnt = _bincount(src, None, n), _bincount(dst, None, n)
    out_deg, in_deg = _distinct(n, src, dst), _distinct(n, dst, src)
    balance = np.minimum(in_amt, out_amt) / np.maximum(np.maximum(in_amt, out_amt), 1e-6)

    gap, ratio = _last_inflow(n, src, dst, amt, ts)
    fast = gap < FAST
    matched = fast & (ratio > 0.8) & (ratio < 1.02)
    fast_share = _bincount(src, amt * fast, n) / np.maximum(out_amt, 1e-6)
    matched_share = _bincount(src, amt * matched, n) / np.maximum(out_amt, 1e-6)
    matched_cnt = _bincount(src, matched.astype(float), n)
    log_gap = np.log1p(np.where(np.isfinite(gap), gap, 30 * DAY))
    min_gap = np.full(n, np.log1p(30 * DAY))
    np.minimum.at(min_gap, src, log_gap)

    # Size of each account's largest transfer relative to its own typical transfer.
    sum_la = _bincount(src, la, n) + _bincount(dst, la, n)
    mean_la = sum_la / np.maximum(out_cnt + in_cnt, 1)
    max_la = np.zeros(n)
    np.maximum.at(max_la, src, la)
    np.maximum.at(max_la, dst, la)
    spike = max_la - mean_la

    # Burstiness: busiest 2-day bucket share of all activity.
    acct = np.concatenate([src, dst])
    bucket = np.concatenate([ts, ts]) // (2 * DAY)
    pairs, counts = np.unique(acct * 1000 + bucket, return_counts=True)
    burst = np.zeros(n)
    np.maximum.at(burst, pairs // 1000, counts)
    burst = burst / np.maximum(out_cnt + in_cnt, 1)

    # Windowed conservation: in some 2-day window, how much of what came in went out again.
    day_in = dst * 64 + ts // DAY
    day_out = src * 64 + ts // DAY
    keys = np.union1d(day_in, day_out)
    vin = np.zeros(len(keys)); vout = np.zeros(len(keys))
    np.add.at(vin, np.searchsorted(keys, day_in), amt)
    np.add.at(vout, np.searchsorted(keys, day_out), amt)
    prev = np.searchsorted(keys, keys - 1)
    has_prev = (prev < len(keys)) & (keys[np.minimum(prev, len(keys) - 1)] == keys - 1)
    vin2 = vin + np.where(has_prev, vin[np.minimum(prev, len(keys) - 1)], 0.0)
    cons = np.minimum(vin2, vout) / np.maximum(np.maximum(vin2, vout), 1e-6)
    flow = np.log1p(np.minimum(vin2, vout))
    owner = keys // 64
    win_cons = np.zeros(n)
    np.maximum.at(win_cons, owner, cons * (flow > np.log1p(50)))
    win_flow = np.zeros(n)
    np.maximum.at(win_flow, owner, flow * (cons > 0.8))
    win_flow_rel = win_flow - mean_la

    # Repeat counterparties (salary, regular shops) look normal.
    repeat_out = 1 - out_deg / np.maximum(out_cnt, 1)
    repeat_in = 1 - in_deg / np.maximum(in_cnt, 1)
    pr = pagerank(n, src, dst, amt)

    own = np.column_stack([
        np.log1p(out_amt), np.log1p(in_amt), out_cnt, in_cnt, out_deg, in_deg, balance,
        fast_share, matched_share, matched_cnt, min_gap, spike, burst, repeat_out, repeat_in,
        np.log(pr * n), win_cons, win_flow, win_flow_rel,
    ])

    # One round of neighbour aggregation (a "GNN-lite"): sources and sinks of
    # laundering do not forward quickly themselves, but their neighbours do.
    hot = np.column_stack([fast_share, matched_share, matched_cnt, balance, win_cons, win_flow_rel])
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    A.data[:] = 1.0
    out_n = A.sum(axis=1).A.ravel()
    in_n = A.sum(axis=0).A.ravel()
    succ = sp.diags(1 / np.maximum(out_n, 1)) @ A @ hot
    pred = sp.diags(1 / np.maximum(in_n, 1)) @ A.T @ hot
    succ_max = _neighbour_max(A, matched_share)
    pred_max = _neighbour_max(A.T.tocsr(), matched_share)
    return np.column_stack([own, succ, pred, succ_max, pred_max]).astype(np.float32)


def _neighbour_max(A: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    A = A.tocsr()
    vals = x[A.indices]
    out = np.zeros(A.shape[0])
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    np.maximum.at(out, rows, vals)
    return out
