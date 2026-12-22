"""Scoring a miner's answer against the hidden labels.

- average_precision: area under the precision-recall curve. Flagging everyone gives about
  the illicit share (1-5%), so lazy answers score near zero.
- duplicate_groups: finds miners returning (near-)identical answers, so that running many
  hotkeys on one model, or relaying another miner's answer, earns no more than one miner.
"""
from typing import Dict, Iterable, List


def average_precision(scores: Dict[str, float], positives: Iterable[str], accounts: Iterable[str]) -> float:
    positives = set(positives)
    if not positives:
        return 0.0
    accounts = list(accounts)
    # Missing or invalid scores count as 0; ties broken against the miner (positives ranked last).
    def val(a):
        v = scores.get(a, 0.0) if scores else 0.0
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        return v if v == v else 0.0  # NaN -> 0

    ranked = sorted(accounts, key=lambda a: (-val(a), a in positives))
    hits, total = 0, 0.0
    for rank, a in enumerate(ranked, start=1):
        if a in positives:
            hits += 1
            total += hits / rank
    return total / len(positives)


def _top_k(scores: Dict[str, float], accounts: List[str], k: int) -> set:
    def val(a):
        try:
            v = float(scores.get(a, 0.0))
        except (TypeError, ValueError, AttributeError):
            return 0.0
        return v if v == v else 0.0

    return set(sorted(accounts, key=lambda a: -val(a))[:k])


def duplicate_groups(
    answers: Dict[int, Dict[str, float]], accounts: Iterable[str], k: int = 100, threshold: float = 0.85
) -> List[List[int]]:
    """Group miners whose top-k flagged accounts overlap at least `threshold` (Jaccard).

    Calibration on 10 rounds (README): two separately trained models overlap 0.52-0.63;
    a relayed copy with small noise 0.89-0.96. A copier who adds enough noise to get under
    the threshold loses score doing it (AP 0.63 -> 0.49 at noise sd 0.1).
    """
    accounts = list(accounts)
    uids = [u for u, s in answers.items() if isinstance(s, dict) and s]
    tops = {u: _top_k(answers[u], accounts, k) for u in uids}
    parent = {u: u for u in uids}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for i, a in enumerate(uids):
        for b in uids[i + 1:]:
            inter = len(tops[a] & tops[b])
            if inter / max(1, len(tops[a] | tops[b])) >= threshold:
                parent[find(a)] = find(b)
    groups: Dict[int, List[int]] = {}
    for u in uids:
        groups.setdefault(find(u), []).append(u)
    return [g for g in groups.values() if len(g) > 1]
