"""Synthetic transaction-graph generator with hidden laundering patterns.

generate_round(seed, n_accounts, difficulty, knobs) returns (graph, labels):
- graph: dict with round_id, accounts, transfers, window_seconds (matches protocol.AMLDetection)
- labels: dict account_id -> pattern name, for accounts involved in laundering (hidden from miners)

Design choices that make guessing hard:
- Fresh seed and fresh random account ids every round, so nothing can be memorised.
- Background traffic is heavy-tailed: a few merchants and payroll accounts have huge
  fan-in or fan-out on purpose, so "flag the busiest accounts" scores badly.
- Honest look-alikes (payment agents, big honest movers, near-threshold one-offs, bill-splitting
  loops) so that no single rule is enough.
- Laundering accounts also make ordinary transfers, so they don't look isolated.
- Only a small share of accounts is illicit (1-5%), so "flag everyone" scores badly.
- difficulty (0..1) shrinks pattern size, raises camouflage and adds decoy look-alikes.
- Per-round knobs (rates, speeds, money scales) are drawn from ranges every round
  (domain randomisation). A validator can use its own private ranges (KNOB_RANGES or a JSON
  file), so a miner cannot simply memorise this file's constants.
"""
from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

DAY = 86_400
WINDOW_DAYS = 30
REPORT_THRESHOLD = 10_000.0  # reporting threshold that "smurfing" tries to stay under

# (low, high) ranges; one value is drawn uniformly per round.
KNOB_RANGES: Dict[str, Tuple[float, float]] = {
    "shop_rate": (4.0, 8.0),          # merchant payments per person per month
    "p2p_rate": (1.0, 3.0),           # peer-to-peer transfers per person
    "big_share": (0.04, 0.09),        # share of people who are big honest movers
    "agent_base": (0.005, 0.02),      # share of honest pass-through agents (plus difficulty term)
    "decoy_mult": (0.6, 1.4),         # multiplier on number of decoys
    "scheme_scale": (0.2, 0.6),       # median money scale of non-smurfing schemes
    "fan_gap_days": (1.0, 3.0),       # fan-in -> fan-out delay
    "cycle_hop_h": (3.0, 12.0),       # hours between cycle hops
    "chain_hop_h": (2.0, 8.0),        # hours between layering hops
    "smurf_low": (0.75, 0.90),        # smurf deposits are in [smurf_low, 0.99] x threshold
    "camo_mult": (0.6, 1.6),          # multiplier on camouflage transfers
}
DEFAULT_KNOBS = {k: (lo + hi) / 2 for k, (lo, hi) in KNOB_RANGES.items()}


def load_knob_ranges(path: Optional[str] = None) -> Dict[str, Tuple[float, float]]:
    """Ranges from a private JSON file (validator-only), falling back to the public ones."""
    path = path or os.getenv("AML_KNOB_RANGES")
    ranges = dict(KNOB_RANGES)
    if path and os.path.exists(path):
        with open(path) as f:
            ranges.update({k: tuple(v) for k, v in json.load(f).items()})
    return ranges


def sample_knobs(rng: np.random.Generator, ranges: Optional[Dict[str, Tuple[float, float]]] = None) -> dict:
    ranges = ranges or KNOB_RANGES
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in ranges.items()}


@dataclass
class _Builder:
    rng: np.random.Generator
    n: int
    k: dict
    scale: float = 1.0  # money scale of the scheme being injected
    transfers: List[List[float]] = field(default_factory=list)
    labels: Dict[int, str] = field(default_factory=dict)

    def add(self, src: int, dst: int, amount: float, t: float) -> None:
        if src == dst:
            return
        if not (0.0 <= t < WINDOW_DAYS * DAY):
            return  # outside the observation window: nobody sees it
        self.transfers.append([src, dst, round(float(amount), 2), round(float(t), 1)])

    def amount(self, median: float, sigma: float = 0.8) -> float:
        return float(self.rng.lognormal(np.log(median * self.scale), sigma))

    def time(self, start: float | None = None, spread: float | None = None) -> float:
        if start is None:
            return float(self.rng.uniform(0, WINDOW_DAYS * DAY))
        return float(start + abs(self.rng.normal(0, spread or DAY)))

    def start(self) -> float:
        """Start time for a laundering scheme, leaving room for it to finish inside the window."""
        return float(self.rng.uniform(0, (WINDOW_DAYS - 7) * DAY))

    def pick(self, k: int, exclude: set[int] | None = None) -> List[int]:
        exclude = exclude or set()
        pool = [i for i in range(self.n) if i not in exclude and i not in self.labels]
        k = min(k, len(pool))
        return [int(x) for x in self.rng.choice(pool, size=k, replace=False)]


# ---------------------------------------------------------------- background
def _background(b: _Builder, difficulty: float) -> None:
    rng, n, k = b.rng, b.n, b.k
    n_merchants = max(3, n // 50)
    n_payroll = max(2, n // 100)
    merchants = list(range(n_merchants))
    payroll = list(range(n_merchants, n_merchants + n_payroll))
    people = list(range(n_merchants + n_payroll, n))

    # Preferential "friends" network for peer-to-peer transfers.
    weights = rng.pareto(1.5, size=len(people)) + 1
    weights /= weights.sum()

    for p in people:
        emp = int(rng.choice(payroll))  # salary: monthly, from one employer
        b.add(emp, p, b.amount(3_500, 0.4), float(rng.uniform(0, WINDOW_DAYS)) * DAY)
        for _ in range(int(rng.poisson(k["shop_rate"]))):  # shopping
            b.add(p, int(rng.choice(merchants)), b.amount(60, 1.0), b.time())
        for _ in range(int(rng.poisson(k["p2p_rate"]))):  # peer-to-peer
            q = int(rng.choice(people, p=weights))
            b.add(p, q, b.amount(150, 1.1), b.time())
        if rng.random() < 0.15:  # occasional large legit payment (rent, tuition)
            b.add(p, int(rng.choice(people)), b.amount(12_000, 0.5), b.time())

    # merchants settle to suppliers (other merchants) - big legit fan-out
    for m in merchants:
        for _ in range(int(rng.poisson(4))):
            b.add(m, int(rng.choice(merchants)), b.amount(8_000, 0.7), b.time())

    # High-value honest accounts (SMEs, investors, property buyers)
    n_big = max(5, int(len(people) * k["big_share"]))
    big = [int(x) for x in rng.choice(people, size=n_big, replace=False)]
    for a in big:
        for _ in range(int(rng.poisson(5))):
            other = int(rng.choice(big if rng.random() < 0.6 else people))
            b.add(a, other, b.amount(18_000, 0.9), b.time())
        for _ in range(int(rng.poisson(4))):
            b.add(int(rng.choice(big)), a, b.amount(18_000, 0.9), b.time())

    # Honest pass-through accounts (payment agents, remittance shops, escrow)
    n_agents = max(3, int(len(people) * (k["agent_base"] + 0.02 * difficulty)))
    agents = [int(x) for x in rng.choice(people, size=n_agents, replace=False)]
    for a in agents:
        for _ in range(int(rng.integers(2, 5))):
            t0 = b.time()
            k_in = int(rng.integers(3, 12))
            total = 0.0
            for s in rng.choice(people, size=k_in, replace=False):
                amt = b.amount(3_000, 0.8)
                total += amt
                b.add(int(s), a, amt, b.time(t0, 0.5 * DAY))
            k_out = int(rng.integers(2, 10))
            for d in rng.choice(people, size=k_out, replace=False):
                b.add(a, int(d), total / k_out * rng.uniform(0.9, 0.99), b.time(t0 + DAY, 0.5 * DAY))

    # Decoys: honest accounts that look a bit like laundering (harder rounds get more)
    n_decoys = int(len(people) * (0.01 + 0.04 * difficulty) * k["decoy_mult"])
    for d in rng.choice(people, size=n_decoys, replace=False):
        d = int(d)
        kind = rng.integers(3)
        if kind == 0:  # small business collecting many small payments
            for _ in range(int(rng.integers(8, 20))):
                b.add(int(rng.choice(people)), d, b.amount(40, 0.6), b.time())
        elif kind == 1:  # one deposit just under the threshold (once, not repeated)
            b.add(int(rng.choice(people)), d, REPORT_THRESHOLD * rng.uniform(0.85, 0.99), b.time())
        else:  # friends splitting a bill in a loop
            q, r = (int(x) for x in rng.choice(people, size=2, replace=False))
            t = b.time()
            amt = b.amount(80, 0.3)
            b.add(d, q, amt, t)
            b.add(q, r, amt, t + 3600)
            b.add(r, d, amt, t + 7200)


# ------------------------------------------------------------------ patterns
def _fan_in_out(b: _Builder, size: int) -> None:
    """Many sources send to one collector, who quickly sends out to many destinations."""
    hub = b.pick(1)[0]
    srcs = b.pick(size, {hub})
    dsts = b.pick(size, {hub, *srcs})
    t0 = b.start()
    total = 0.0
    for s in srcs:
        a = b.amount(4_000, 0.4)
        total += a
        b.add(s, hub, a, b.time(t0, DAY))
    gap = b.k["fan_gap_days"] * DAY
    for d in dsts:
        b.add(hub, d, total / len(dsts) * b.rng.uniform(0.85, 0.98), b.time(t0 + gap, DAY))
    for acc in [hub, *srcs, *dsts]:
        b.labels[acc] = "fan_in_out"


def _cycle(b: _Builder, size: int) -> None:
    """Money goes round a loop of accounts and comes back, minus small fees."""
    ring = b.pick(max(3, size))
    amt = b.amount(20_000, 0.3)
    t = b.start()
    hop = b.k["cycle_hop_h"] * 3600
    for i, a in enumerate(ring):
        nxt = ring[(i + 1) % len(ring)]
        amt *= b.rng.uniform(0.95, 0.995)
        t = b.time(t, hop)
        b.add(a, nxt, amt, t)
        b.labels[a] = "cycle"


def _smurfing(b: _Builder, size: int) -> None:
    """A large sum split into many deposits just under the reporting threshold."""
    target = b.pick(1)[0]
    mules = b.pick(size, {target})
    t0 = b.start()
    for m in mules:
        for _ in range(int(b.rng.integers(2, 4))):
            frac = b.rng.uniform(b.k["smurf_low"], 0.99)
            b.add(m, target, REPORT_THRESHOLD * frac, b.time(t0, 2 * DAY))
        b.labels[m] = "smurfing"
    b.labels[target] = "smurfing"


def _layering_chain(b: _Builder, size: int) -> None:
    """Money hops through a chain of pass-through accounts quickly (peel-off at each hop)."""
    chain = b.pick(max(3, size))
    amt = b.amount(50_000, 0.3)
    t = b.start()
    hop = b.k["chain_hop_h"] * 3600
    for a, nxt in zip(chain, chain[1:]):
        peel = amt * b.rng.uniform(0.02, 0.08)
        side = b.pick(1, set(chain))[0]
        b.add(a, side, peel, t + 600)
        amt -= peel
        t = b.time(t, hop)
        b.add(a, nxt, amt, t)
    for a in chain:
        b.labels[a] = "layering_chain"


PATTERNS = {
    "fan_in_out": _fan_in_out,
    "cycle": _cycle,
    "smurfing": _smurfing,
    "layering_chain": _layering_chain,
}


def _camouflage(b: _Builder, difficulty: float) -> None:
    """Give illicit accounts ordinary-looking activity so they don't stand out as isolated."""
    for acc in list(b.labels):
        for _ in range(int(b.rng.poisson((1 + 2 * difficulty) * b.k["camo_mult"]))):
            other = int(b.rng.integers(b.n))
            if b.rng.random() < 0.5:
                b.add(acc, other, b.amount(60, 1.0), b.time())
            else:
                b.add(other, acc, b.amount(150, 1.0), b.time())


# ---------------------------------------------------------------------- API
def generate_round(
    seed: int | None = None,
    n_accounts: int = 1_000,
    difficulty: float = 0.5,
    knobs: Optional[dict] = None,
    knob_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[dict, Dict[str, str]]:
    """knobs=None draws fresh knobs from knob_ranges (default public ranges); pass
    DEFAULT_KNOBS to switch domain randomisation off."""
    seed = secrets.randbits(63) if seed is None else seed
    rng = np.random.default_rng(seed)
    k = dict(knobs) if knobs is not None else sample_knobs(rng, knob_ranges)
    b = _Builder(rng=rng, n=n_accounts, k=k)

    _background(b, difficulty)

    # Number and size of laundering schemes: harder rounds use smaller schemes.
    n_schemes = int(rng.integers(3, 7))
    base_size = int(round(10 - 6 * difficulty))
    for _ in range(n_schemes):
        name = str(rng.choice(list(PATTERNS)))
        size = max(3, int(rng.normal(base_size, 2)))
        # Smurfing keeps its own scale (it is defined by the reporting threshold).
        b.scale = 1.0 if name == "smurfing" else float(rng.lognormal(np.log(k["scheme_scale"]), 0.7))
        PATTERNS[name](b, size)
        b.scale = 1.0

    _camouflage(b, difficulty)

    # Fresh random ids every round (derived from the seed, so a seeded round is fully reproducible).
    perm = rng.permutation(n_accounts)  # old index -> new position
    ids = [rng.bytes(6).hex() for _ in range(n_accounts)]
    accounts = [None] * n_accounts
    for old, new in enumerate(perm):
        accounts[new] = ids[old]
    transfers = [[int(perm[int(s)]), int(perm[int(d)]), a, t] for s, d, a, t in b.transfers]
    transfers.sort(key=lambda x: (x[3], x[0], x[1]))

    graph = {
        "round_id": rng.bytes(8).hex(),
        "accounts": accounts,
        "transfers": transfers,
        "window_seconds": WINDOW_DAYS * DAY,
    }
    labels = {ids[old]: pattern for old, pattern in b.labels.items()}
    return graph, labels
