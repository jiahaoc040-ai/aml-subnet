"""Synthetic transaction-graph generator.

Design rules (see README "Generator"):
1. Build a full normal economy first (payroll fan-out, merchant fan-in,
   P2P, refunds that form short cycles, supplier and platform flows).
2. Launder *through existing accounts* that already have normal history
   (parasitic injection), with amounts scaled to each account's own history
   and the same rounding / time-of-day habits as normal traffic.
3. Every laundering typology has a benign twin with the same topology,
   so template matching or volume ranking is not enough.
4. Every round re-samples its parameters from the public ranges in
   PARAM_RANGES, then adds observation noise (dropped edges, time jitter)
   and shuffles account ids.

Only the validator ever sees `Graph.labels` and `Graph.injected`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DAY = 86_400
HOUR = 3_600

# Public parameter ranges. Each round draws its own values from these.
PARAM_RANGES = {
    "n_accounts": (2_000, 8_000),
    "days": (30, 30),
    "positive_rate": (0.005, 0.03),  # share of accounts labelled as laundering
    "purchase_rate": (0.25, 0.45),  # purchases per individual per day
    "p2p_rate": (0.04, 0.10),
    "large_rate": (1.0, 2.5),  # large P2P transfers per individual per month
    "refund_prob": (0.01, 0.04),
    "round_amount_prob": (0.10, 0.20),
    "twin_ratio": (1.0, 2.0),  # benign twins per laundering instance
    "fee": (0.01, 0.05),  # value lost per laundering hop
    "edge_drop": (0.0, 0.05),  # observation noise
    "jitter_hours": (0.0, 2.0),
}

ROLE_INDIVIDUAL, ROLE_MERCHANT, ROLE_EMPLOYER, ROLE_PLATFORM = 0, 1, 2, 3

# Relative transaction intensity by hour of day (quiet nights, busy evenings).
_HOUR_PROFILE = np.array(
    [0.15, 0.08, 0.05, 0.04, 0.04, 0.08, 0.25, 0.5, 0.8, 1.0, 1.0, 1.05,
     1.15, 1.0, 0.95, 0.95, 1.0, 1.05, 1.15, 1.2, 1.15, 0.95, 0.6, 0.3]
)
_HOUR_PROFILE = _HOUR_PROFILE / _HOUR_PROFILE.sum()

TYPOLOGIES = ("scatter_gather", "peel_chain", "pass_through")


@dataclass
class Graph:
    n: int
    src: np.ndarray  # int32, account index of sender
    dst: np.ndarray  # int32, account index of receiver
    amt: np.ndarray  # float32, USD, 2 decimals
    ts: np.ndarray  # int32, seconds from window start
    # Validator-private fields below; never sent to miners.
    labels: np.ndarray = field(repr=False)  # bool per account
    injected: np.ndarray = field(repr=False)  # bool per edge (laundering edge)
    twin_nodes: np.ndarray = field(repr=False)  # bool per account (benign look-alikes)
    roles: np.ndarray = field(repr=False)
    meta: dict = field(default_factory=dict)

    @property
    def public(self) -> dict:
        return {"n": self.n, "src": self.src, "dst": self.dst, "amt": self.amt, "ts": self.ts}


class _Builder:
    """Accumulates edges, then freezes them into arrays."""

    def __init__(self, rng: np.random.Generator, horizon: int, round_prob: float):
        self.rng = rng
        self.horizon = horizon
        self.round_prob = round_prob
        self.src: list[np.ndarray] = []
        self.dst: list[np.ndarray] = []
        self.amt: list[np.ndarray] = []
        self.ts: list[np.ndarray] = []
        self.inj: list[np.ndarray] = []

    def times(self, k: int) -> np.ndarray:
        """k timestamps following the daily activity profile."""
        days = self.rng.integers(0, self.horizon // DAY, size=k)
        hours = self.rng.choice(24, size=k, p=_HOUR_PROFILE)
        secs = self.rng.integers(0, HOUR, size=k)
        return days * DAY + hours * HOUR + secs

    def humanise(self, amounts: np.ndarray) -> np.ndarray:
        """Round a share of amounts the way people do, in normal and laundering flows alike."""
        amounts = np.asarray(amounts, dtype=np.float64)
        mask = self.rng.random(amounts.shape) < self.round_prob
        step = np.where(amounts >= 1_000, 100.0, np.where(amounts >= 100, 10.0, 5.0))
        rounded = np.maximum(step, np.round(amounts / step) * step)
        return np.round(np.where(mask, rounded, amounts), 2)

    def add(self, s, d, a, t, injected: bool = False):
        s, d, a, t = np.broadcast_arrays(
            np.asarray(s, dtype=np.int64), np.asarray(d, dtype=np.int64),
            np.asarray(a, dtype=np.float64), np.asarray(t, dtype=np.int64),
        )
        s, d, a, t = (np.atleast_1d(x).copy() for x in (s, d, a, t))
        keep = (s != d) & (t >= 0) & (t < self.horizon) & (a > 0)
        if not keep.any():
            return
        self.src.append(s[keep])
        self.dst.append(d[keep])
        self.amt.append(self.humanise(a[keep]))
        self.ts.append(t[keep])
        self.inj.append(np.full(int(keep.sum()), injected))

    def freeze(self):
        return (np.concatenate(self.src), np.concatenate(self.dst), np.concatenate(self.amt),
                np.concatenate(self.ts), np.concatenate(self.inj))


def sample_params(rng: np.random.Generator) -> dict:
    p = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        p[k] = int(rng.integers(lo, hi + 1)) if isinstance(lo, int) else float(rng.uniform(lo, hi))
    return p


def generate(seed: int, params: dict | None = None) -> Graph:
    rng = np.random.default_rng(seed)
    p = sample_params(rng)
    if params:
        p.update(params)
    n = p["n_accounts"]
    horizon = p["days"] * DAY
    b = _Builder(rng, horizon, p["round_amount_prob"])

    # ---------- accounts and communities ----------
    roles = rng.choice(
        [ROLE_INDIVIDUAL, ROLE_MERCHANT, ROLE_EMPLOYER, ROLE_PLATFORM], size=n, p=[0.85, 0.10, 0.04, 0.01]
    )
    roles[: max(2, n // 400)] = ROLE_PLATFORM  # make sure a few hubs exist
    n_comm = max(8, n // 200)
    comm = rng.integers(0, n_comm, size=n)
    income = rng.lognormal(np.log(3_000), 0.6, size=n)  # monthly income scale per account

    ind = np.flatnonzero(roles == ROLE_INDIVIDUAL)
    mer = np.flatnonzero(roles == ROLE_MERCHANT)
    emp = np.flatnonzero(roles == ROLE_EMPLOYER)
    plat = np.flatnonzero(roles == ROLE_PLATFORM)
    by_comm = {c: np.flatnonzero(comm == c) for c in range(n_comm)}
    mer_by_comm = {c: mer[comm[mer] == c] for c in range(n_comm)}
    ind_by_comm = {c: ind[comm[ind] == c] for c in range(n_comm)}
    # Merchant popularity is heavy-tailed: a few merchants get most purchases.
    mer_pop = rng.pareto(1.2, size=len(mer)) + 1
    mer_pop /= mer_pop.sum()

    # ---------- payroll: benign fan-out every 14 +/- 1 days ----------
    employer_of = np.full(n, -1)
    emp_size = rng.pareto(1.0, size=len(emp)) + 1
    emp_size /= emp_size.sum()
    employed = ind[rng.random(len(ind)) < 0.8]
    employer_of[employed] = rng.choice(emp, size=len(employed), p=emp_size)
    pay_day0 = rng.integers(0, 14, size=n)
    for e in emp:
        staff = np.flatnonzero(employer_of == e)
        if len(staff) == 0:
            continue
        first = pay_day0[e]
        for day in range(first, p["days"], 14):
            d = day + int(rng.integers(-1, 2))
            t = d * DAY + 9 * HOUR + rng.integers(0, 2 * HOUR, size=len(staff))
            pay = income[staff] / 2 * rng.uniform(0.98, 1.02, size=len(staff))
            b.add(np.full(len(staff), e), staff, pay, t)

    # ---------- purchases: benign fan-in to merchants ----------
    k = rng.poisson(p["purchase_rate"] * p["days"], size=len(ind))
    buyers = np.repeat(ind, k)
    local = rng.random(len(buyers)) < 0.6
    shop = rng.choice(mer, size=len(buyers), p=mer_pop)
    for i in np.flatnonzero(local):
        pool = mer_by_comm[comm[buyers[i]]]
        if len(pool):
            shop[i] = pool[rng.integers(len(pool))]
    spend = rng.lognormal(np.log(income[buyers] / 60), 0.9)
    t_buy = b.times(len(buyers))
    b.add(buyers, shop, spend, t_buy)

    # ---------- refunds: merchant returns a purchase -> short benign cycle ----------
    ref = rng.random(len(buyers)) < p["refund_prob"]
    t_ref = t_buy[ref] + rng.integers(HOUR, 5 * DAY, size=int(ref.sum()))
    b.add(shop[ref], buyers[ref], spend[ref], t_ref)

    # ---------- P2P inside communities ----------
    k = rng.poisson(p["p2p_rate"] * p["days"], size=len(ind))
    senders = np.repeat(ind, k)
    recv = np.empty_like(senders)
    for i, s in enumerate(senders):
        pool = ind_by_comm[comm[s]] if rng.random() < 0.85 else ind
        recv[i] = pool[rng.integers(len(pool))]
    b.add(senders, recv, rng.lognormal(np.log(income[senders] / 40), 1.0), b.times(len(senders)))

    # ---------- rent: individuals paying individual landlords (benign fan-in to a person) ----------
    landlords = rng.choice(ind, size=max(5, len(ind) // 20), replace=False)
    tenants = ind[rng.random(len(ind)) < 0.4]
    tenants = tenants[~np.isin(tenants, landlords)]
    lord_of = landlords[rng.integers(len(landlords), size=len(tenants))]
    rent = income[tenants] * rng.uniform(0.25, 0.4, size=len(tenants))
    rent_day = rng.integers(0, 28, size=len(tenants))
    for month_start in range(0, p["days"], 30):
        d = np.clip(month_start + rent_day + rng.integers(-2, 3, size=len(tenants)), 0, p["days"] - 1)
        t = d * DAY + rng.choice(24, size=len(tenants), p=_HOUR_PROFILE) * HOUR
        b.add(tenants, lord_of, rent, t)

    # ---------- occasional large person-to-person transfers (family, loans, big purchases) ----------
    k = rng.poisson(p["large_rate"] * p["days"] / 30, size=len(ind))
    senders = np.repeat(ind, k)
    recv = np.empty_like(senders)
    for i, s in enumerate(senders):
        pool = ind_by_comm[comm[s]] if rng.random() < 0.7 else ind
        recv[i] = pool[rng.integers(len(pool))]
    big = income[senders] * rng.lognormal(np.log(0.5), 0.8, size=len(senders))
    t_big = b.times(len(senders))
    b.add(senders, recv, big, t_big)
    # Some of that money is passed on within days (paying back, splitting) -> benign forwarding.
    fwd = rng.random(len(senders)) < 0.25
    nxt = ind[rng.integers(len(ind), size=int(fwd.sum()))]
    b.add(recv[fwd], nxt, big[fwd] * rng.uniform(0.3, 1.0, size=int(fwd.sum())),
          t_big[fwd] + rng.integers(HOUR, 4 * DAY, size=int(fwd.sum())))

    # ---------- merchants pay suppliers weekly and settle with platforms ----------
    for m in mer:
        sup = rng.choice(np.concatenate([mer, emp]), size=int(rng.integers(1, 4)))
        for week in range(p["days"] // 7):
            s = sup[rng.integers(len(sup))]
            t = week * 7 * DAY + int(rng.integers(0, 7 * DAY))
            b.add(m, s, income[m] * rng.uniform(0.5, 2.0), t)
        if rng.random() < 0.5:
            pl = plat[rng.integers(len(plat))]
            t = rng.integers(0, horizon, size=int(rng.integers(2, 8)))
            b.add(np.full(len(t), m), pl, income[m] * rng.uniform(0.05, 0.3, size=len(t)), t)

    # ---------- platform deposits / withdrawals: high-throughput hubs ----------
    users = ind[rng.random(len(ind)) < 0.3]
    for u in users:
        pl = plat[rng.integers(len(plat))]
        kk = int(rng.integers(1, 6))
        dep = rng.lognormal(np.log(income[u] / 5), 0.8, size=kk)
        t = b.times(kk)
        b.add(np.full(kk, u), pl, dep, t)
        back = rng.random(kk) < 0.6
        b.add(np.full(int(back.sum()), pl), u, dep[back] * rng.uniform(0.7, 1.3, size=int(back.sum())),
              t[back] + rng.integers(HOUR, 10 * DAY, size=int(back.sum())))

    # ---------- laundering (parasitic) + benign twins ----------
    labels = np.zeros(n, dtype=bool)
    twins = np.zeros(n, dtype=bool)
    target = max(4, int(round(p["positive_rate"] * n)))
    typ_count = {t: 0 for t in TYPOLOGIES}
    used = np.zeros(n, dtype=bool)
    # Laundering adds a few edges to each account it touches. Drawing accounts with
    # a mild preference for quieter ones keeps their final degree in the normal range.
    deg_now = np.bincount(np.concatenate(b.src + b.dst), minlength=n).astype(np.float64)

    def pick(k_):
        """Existing individuals with normal history, not used by another instance."""
        free = ind[~used[ind]]
        w = 1.0 / (deg_now[free] + 8.0)
        c = rng.choice(free, size=k_, replace=False, p=w / w.sum())
        used[c] = True
        return c

    def base_amount(acct):
        # Laundering size is tied to the accounts' own scale, not a global constant.
        return float(income[acct] * rng.lognormal(np.log(0.5), 0.7))

    guard = 0
    while labels.sum() < target and guard < 500:
        guard += 1
        typ = TYPOLOGIES[int(rng.integers(len(TYPOLOGIES)))]
        typ_count[typ] += 1
        _inject(typ, b, rng, p, pick, base_amount, labels, laundering=True)
        for _ in range(max(1, int(round(p["twin_ratio"] * rng.uniform(0.7, 1.3))))):
            _inject(typ, b, rng, p, pick, base_amount, twins, laundering=False)

    src, dst, amt, ts, inj = b.freeze()

    # ---------- observation noise ----------
    keep = rng.random(len(src)) >= p["edge_drop"]
    src, dst, amt, ts, inj = src[keep], dst[keep], amt[keep], ts[keep], inj[keep]
    jitter = (rng.uniform(-1, 1, size=len(ts)) * p["jitter_hours"] * HOUR).astype(np.int64)
    ts = np.clip(ts + jitter, 0, horizon - 1)

    # ---------- anonymise ids and sort by time ----------
    perm = rng.permutation(n)  # old id -> new id
    src, dst = perm[src], perm[dst]
    order = np.argsort(ts, kind="stable")
    new_labels = np.zeros(n, dtype=bool)
    new_labels[perm] = labels
    new_twins = np.zeros(n, dtype=bool)
    new_twins[perm] = twins & ~labels
    new_roles = np.empty(n, dtype=np.int8)
    new_roles[perm] = roles

    return Graph(
        n=n,
        src=src[order].astype(np.int32),
        dst=dst[order].astype(np.int32),
        amt=amt[order].astype(np.float32),
        ts=ts[order].astype(np.int32),
        labels=new_labels,
        injected=inj[order],
        twin_nodes=new_twins,
        roles=new_roles,
        meta={"seed": seed, "params": p, "typologies": typ_count},
    )


def _follow_rhythm(rng, t):
    """Move a forward-in-time stamp onto the daily activity rhythm. A stamp that
    lands in a quiet hour is kept with probability equal to that hour's relative
    activity, otherwise it moves to a profile-sampled hour later the same or next day."""
    t = np.atleast_1d(np.asarray(t, dtype=np.int64)).copy()
    rel = _HOUR_PROFILE / _HOUR_PROFILE.max()
    hour = (t // HOUR) % 24
    move = rng.random(len(t)) > rel[hour]
    if move.any():
        day = t[move] // DAY
        new = day * DAY + rng.choice(24, size=int(move.sum()), p=_HOUR_PROFILE) * HOUR \
            + rng.integers(0, HOUR, size=int(move.sum()))
        new = np.where(new <= t[move], new + DAY, new)
        t[move] = new
    return t


def _inject(typ, b, rng, p, pick, base_amount, mark, laundering: bool):
    """Add one instance of `typ`. Laundering and its benign twin share topology;
    they differ in dwell time, value conservation and counterparties."""
    horizon = b.horizon
    fee = p["fee"]
    if laundering:
        dwell = lambda k: rng.integers(10 * 60, 30 * HOUR, size=k)  # minutes to hours
        keep_share = lambda k: rng.uniform(1 - fee * 1.5, 1 - fee * 0.5, size=k)
    else:
        dwell = lambda k: rng.integers(2 * DAY, 9 * DAY, size=k)  # days
        keep_share = lambda k: rng.uniform(0.3, 1.4, size=k)  # no conservation
    t0 = int(rng.integers(0, horizon - 12 * DAY))
    t0 = t0 - t0 % DAY + int(rng.choice(24, p=_HOUR_PROFILE)) * HOUR + int(rng.integers(0, HOUR))

    if typ == "scatter_gather":
        k = int(rng.integers(3, 9))
        accts = pick(k + 2)
        s, mids, g = accts[0], accts[1:-1], accts[-1]
        total = base_amount(s) * rng.uniform(1, 3)
        part = total * rng.dirichlet(np.full(k, 3.0))
        t1 = _follow_rhythm(rng, t0 + rng.integers(0, 6 * HOUR, size=k))
        b.add(np.full(k, s), mids, part, t1, injected=laundering)
        b.add(mids, np.full(k, g), part * keep_share(k), _follow_rhythm(rng, t1 + dwell(k)), injected=laundering)
        mark[accts] = True
    elif typ == "peel_chain":
        length = int(rng.integers(4, 9))
        chain = pick(length + 1)
        exits = pick(length - 1) if laundering else None
        amount = base_amount(chain[0]) * rng.uniform(0.8, 2)
        t = t0
        for i in range(length):
            peel = amount * rng.uniform(0.05, 0.15)
            t = int(_follow_rhythm(rng, t + int(dwell(1)[0]))[0])
            if i > 0 and laundering:
                b.add(chain[i], exits[i - 1], peel,
                      int(_follow_rhythm(rng, t + int(rng.integers(60, 6 * HOUR)))[0]), injected=True)
                amount -= peel
            nxt = amount * (keep_share(1)[0] if laundering else rng.uniform(0.85, 1.1))
            b.add(chain[i], chain[i + 1], nxt, t, injected=laundering)
            amount = nxt
        mark[chain] = True
    else:  # pass_through
        m = int(rng.integers(2, 6))
        accts = pick(m + 2)
        sources, mule, out = accts[:m], accts[m], accts[m + 1:]
        ins = np.array([base_amount(sx) * rng.uniform(0.3, 1.0) for sx in sources])
        t_in = _follow_rhythm(rng, t0 + rng.integers(0, 12 * HOUR, size=m))
        b.add(sources, np.full(m, mule), ins, t_in, injected=laundering)
        outs = ins.sum() * keep_share(1)[0] * rng.dirichlet(np.full(len(out), 4.0))
        t_out = _follow_rhythm(rng, int(t_in.max()) + dwell(len(out)))
        b.add(np.full(len(out), mule), out, outs, t_out, injected=laundering)
        # Sources are victims / unwitting payers, so only mule and receiver are labelled.
        mark[[mule, *out]] = True
