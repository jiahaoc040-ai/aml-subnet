"""Simple rule-based detector, used as the reference miner and a sanity check.

A real miner is expected to beat this (e.g. with graph neural networks or better rules).
"""
from collections import defaultdict
from typing import Dict

from generator import REPORT_THRESHOLD, DAY


def detect(graph: dict) -> Dict[str, float]:
    accounts = graph["accounts"]
    n = len(accounts)
    inflow = [0.0] * n
    outflow = [0.0] * n
    in_cnt = [0] * n
    out_cnt = [0] * n
    near_threshold_in = [0] * n
    near_threshold_out = [0] * n
    first_in = [None] * n
    last_out = [None] * n
    out_edges = defaultdict(list)

    for s, d, amt, t in graph["transfers"]:
        s, d = int(s), int(d)
        outflow[s] += amt
        inflow[d] += amt
        out_cnt[s] += 1
        in_cnt[d] += 1
        if 0.8 * REPORT_THRESHOLD <= amt < REPORT_THRESHOLD:
            near_threshold_in[d] += 1
            near_threshold_out[s] += 1
        if first_in[d] is None or t < first_in[d]:
            first_in[d] = t
        if last_out[s] is None or t > last_out[s]:
            last_out[s] = t
        if amt >= 1_000:
            out_edges[s].append((d, amt, t))

    raw = [0.0] * n
    for i in range(n):
        # 1) pass-through: big money in, almost all of it out again, quickly
        if inflow[i] > 5_000 and outflow[i] > 0:
            ratio = min(inflow[i], outflow[i]) / max(inflow[i], outflow[i])
            fast = 1.0
            if first_in[i] is not None and last_out[i] is not None:
                fast = 1.0 if (last_out[i] - first_in[i]) < 5 * DAY else 0.4
            raw[i] += 2.0 * ratio * fast
        # 2) structuring: repeated deposits just under the threshold
        raw[i] += 0.8 * max(0, near_threshold_in[i] - 1) + 0.6 * max(0, near_threshold_out[i] - 1)

    # 3) loops of large transfers (depth-limited search, up to 8 hops)
    def in_loop(start: int) -> bool:
        stack = [(start, 0, -1.0)]
        seen = set()
        while stack:
            node, depth, t_prev = stack.pop()
            for nxt, _, t in out_edges[node]:
                if t < t_prev:
                    continue
                if nxt == start and depth >= 2:
                    return True
                if depth < 8 and (nxt, depth) not in seen:
                    seen.add((nxt, depth))
                    stack.append((nxt, depth + 1, t))
        return False

    for i in range(n):
        if out_edges[i] and inflow[i] >= 5_000 and in_loop(i):
            raw[i] += 2.0

    top = max(raw) or 1.0
    return {accounts[i]: raw[i] / top for i in range(n)}
