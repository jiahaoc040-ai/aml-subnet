"""Scoring: each miner is paid for what it adds to the subnet's combined answer.

1. Level.        AP(miner) - bar, where bar = max(AP of the 4 public baselines)
                 + NOISE_MARGIN * prevalence. Smoothed per hotkey (EMA).
2. Order.        Miners stand in a line, best level first. A miner passes one ahead
                 of it only if its level is higher by LEAD_MARGIN, so a copy cannot
                 take its source's place by luck.
3. Admission.    Walking down the line, each miner's answer is added to the combined
                 ranking of the admitted miners ahead of it. A miner is admitted if it
                 improves the combined AP by more than MIN_CONTRIBUTION on average.
                 A copy, exact or noisy, adds nothing once its source is in.
4. Reward.       Admitted miners split the reward by Shapley value: the average
                 improvement each brings over every possible joining order. Equal miners
                 are therefore paid equally, whoever registered first.
5. Weight        = Shapley value (EMA) ** REWARD_POWER, normalised.

Extra hotkeys running one model are not admitted, so they earn nothing, and being
copied does not hurt the original. scripts/attack_matrix.py measures this code.
"""

from __future__ import annotations

from math import comb

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

from .features import baselines

COPY_THRESHOLD = 0.75
REWARD_POWER = 3  # above 1: a better model earns more than proportionally
TOP_SHARE = 0.05
EMA_ALPHA = 0.1
LEAD_MARGIN = 0.01
MIN_CONTRIBUTION = 0.002
MAX_PAID = 6  # exact Shapley values need 2**MAX_PAID combinations
MAX_GROUP_CHECK = 64
NOISE_MARGIN = 0.5


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    # sklearn treats tied scores as a single threshold, so a constant answer
    # gets exactly the positive rate. This is the property we rely on.
    return float(average_precision_score(labels, scores))


def baseline_ap(labels: np.ndarray, g: dict) -> dict[str, float]:
    return {k: average_precision(labels, v) for k, v in baselines(g).items()}


def copy_groups(answers: dict[str, np.ndarray], threshold: float = COPY_THRESHOLD) -> dict[str, list[str]]:
    """Group miners whose score vectors rank the top accounts the same way."""
    keys = list(answers)
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    tops = {}
    for k, s in answers.items():
        m = max(10, int(len(s) * TOP_SHARE))
        tops[k] = np.argpartition(-s, m - 1)[:m] if np.ptp(s) > 0 else None
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if tops[a] is None or tops[b] is None:
                continue  # constant answers score 0 anyway
            idx = np.union1d(tops[a], tops[b])
            rho = spearmanr(rankdata(answers[a][idx]), rankdata(answers[b][idx])).statistic
            if np.isfinite(rho) and rho > threshold:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)
    return {k: groups[find(k)] for k in keys}


def score_round(labels: np.ndarray, g: dict, answers: dict[str, np.ndarray | None]) -> dict:
    """AP and bar for one round. answers: hotkey -> score vector, or None for timeout / malformed.
    `group` (how many miners gave a near-identical answer) is reported but not used for reward."""
    base = baseline_ap(labels, g)
    prevalence = float(labels.mean())
    bar = max(base.values()) + NOISE_MARGIN * prevalence
    valid = {k: v for k, v in answers.items() if v is not None}
    groups = copy_groups(valid) if len(valid) <= MAX_GROUP_CHECK else {k: [k] for k in valid}
    detail = {k: {"ap": None if v is None else average_precision(labels, v),
                  "group": 1 if v is None else len(groups[k]), "contribution": 0.0} for k, v in answers.items()}
    return {"baselines": base, "bar": bar, "prevalence": prevalence, "miners": detail}


def _spread(s: np.ndarray) -> np.ndarray:
    """Rank transform that stresses the top of the list; makes any two miners' scores addable."""
    return -np.log(1.0 - (rankdata(s) - 0.5) / len(s))


def shapley(labels: np.ndarray, spread: dict[str, np.ndarray], bar: float) -> dict[str, float]:
    """Exact Shapley value of each miner's answer for the combined AP above the bar."""
    keys = list(spread)
    n = len(keys)
    value = [0.0] * (1 << n)
    for m in range(1, 1 << n):
        value[m] = max(0.0, average_precision(labels, sum(spread[k] for i, k in enumerate(keys) if m >> i & 1)) - bar)
    out = {}
    for i, k in enumerate(keys):
        out[k] = sum((value[m | 1 << i] - value[m]) / (n * comb(n - 1, m.bit_count()))
                     for m in range(1 << n) if not m >> i & 1)
    return out


class ContributionBook:
    """Long-run level, order, contribution and reward, keyed by hotkey (UIDs get recycled)."""

    VERSION = 3

    def __init__(self, alpha: float = EMA_ALPHA):
        self.alpha = alpha
        self.order: list[str] = []
        self.level: dict[str, float] = {}
        self.contribution: dict[str, float] = {}
        self.reward: dict[str, float] = {}

    def _reorder(self):
        for k in list(self.order):
            i = self.order.index(k)
            j = next((j for j in range(i) if self.level[self.order[j]] < self.level[k] - LEAD_MARGIN), None)
            if j is not None:
                self.order.insert(j, self.order.pop(i))

    def update(self, labels: np.ndarray, answers: dict[str, np.ndarray | None], res: dict,
               registered: list[str] | None = None):
        """Add one round. Fills res["miners"][hotkey]["contribution"]. The order comes from
        earlier rounds only, so this round's luck does not decide who is measured first."""
        if registered is not None:
            keep = set(registered)
            self.order = [k for k in self.order if k in keep]
            self.level = {k: v for k, v in self.level.items() if k in keep}
            self.contribution = {k: v for k, v in self.contribution.items() if k in keep}
            self.reward = {k: v for k, v in self.reward.items() if k in keep}
        for k in answers:
            if k not in self.level:  # newcomers start at the back with no history
                self.order.append(k)
                self.level[k] = self.contribution[k] = self.reward[k] = 0.0
        self._reorder()

        a, bar = self.alpha, res["bar"]
        combined, reached = 0.0, bar
        admitted: dict[str, np.ndarray] = {}
        now = {}
        for k in self.order:
            v = answers.get(k)
            if v is None:
                now[k] = 0.0
                continue
            t = _spread(v)
            ap = average_precision(labels, combined + t)
            now[k] = ap - reached
            if len(admitted) < MAX_PAID and (self.contribution[k] > MIN_CONTRIBUTION or (not admitted and ap > bar)):
                combined, reached = combined + t, ap
                admitted[k] = t
        paid = shapley(labels, admitted, bar)
        for k in self.order:
            ap = res["miners"].get(k, {}).get("ap")
            self.contribution[k] = (1 - a) * self.contribution[k] + a * now[k]
            self.level[k] = (1 - a) * self.level[k] + a * (0.0 if ap is None else ap - bar)
            self.reward[k] = (1 - a) * self.reward[k] + a * max(0.0, paid.get(k, 0.0))
            if k in res["miners"]:
                res["miners"][k]["contribution"] = paid.get(k, 0.0)

    def weights(self, hotkeys: list[str]) -> np.ndarray:
        w = np.array([self.reward.get(h, 0.0) ** REWARD_POWER for h in hotkeys], dtype=np.float64)
        s = w.sum()
        return w / s if s > 0 else w

    def state(self) -> dict:
        return {"version": self.VERSION, "order": self.order, "level": self.level, "contribution": self.contribution,
                "reward": self.reward}

    @classmethod
    def from_state(cls, st: dict, alpha: float = EMA_ALPHA) -> "ContributionBook":
        book = cls(alpha)
        if st.get("version") == cls.VERSION:  # older scoring kept a different history: start fresh
            book.order = list(st["order"])
            book.level = {k: float(v) for k, v in st["level"].items()}
            book.contribution = {k: float(v) for k, v in st["contribution"].items()}
            book.reward = {k: float(v) for k, v in st["reward"].items()}
        return book
