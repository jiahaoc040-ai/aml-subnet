"""Run with:  python -m pytest tests -q

The leak audit is the important one: a classifier that only sees each edge's
own marginal features (amount, hour, roundness, size vs. the sender's usual
size, endpoint degrees) must not be able to tell laundering edges from
other person-to-person transfers. If it can, the generator leaks a
fingerprint and miners could win by memorising it instead of analysing flows.

The comparison is restricted to person-to-person edges because laundering
here always runs through personal (mule) accounts; against all edges the
audit would only rediscover "this is not a purchase at a shop".

History: the first version of the generator failed this test with AUC 0.99
(laundering amounts far above each account's usual size, forwards at night,
receivers with unusually low degree). Fixes: rent and large family
transfers in the normal economy, amounts tied to each account's own scale,
forwards that follow the daily rhythm, and mule selection that keeps final
degrees normal.
"""

import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aml.encoding import decode_graph, decode_scores, encode_graph, encode_scores  # noqa: E402
from aml.features import account_features  # noqa: E402
from aml.generator import generate  # noqa: E402
from aml.scoring import ContributionBook, average_precision, copy_groups, score_round  # noqa: E402

LEAK_AUC_MAX = 0.60


def edge_marginals(g):
    n, src, dst = g.n, g.src.astype(np.int64), g.dst.astype(np.int64)
    amt = g.amt.astype(np.float64)
    la = np.log1p(amt)
    hour = (g.ts // 3600) % 24
    cents = np.round(amt * 100) % 100
    roundness = np.select([amt % 100 == 0, amt % 10 == 0, cents == 0], [3, 2, 1], 0)
    deg = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
    mean_out = np.bincount(src, weights=la, minlength=n) / np.maximum(np.bincount(src, minlength=n), 1)
    return np.column_stack([la, hour, roundness, deg[src], deg[dst], la - mean_out[src]])


def test_leak_audit_injected_edges_not_separable():
    X_tr, y_tr, X_te, y_te = [], [], [], []
    for s in range(12):
        g = generate(1000 + s)
        p2p = (g.roles[g.src] == 0) & (g.roles[g.dst] == 0)
        (X_tr if s < 8 else X_te).append(edge_marginals(g)[p2p])
        (y_tr if s < 8 else y_te).append(g.injected[p2p])
    X_tr, y_tr = np.concatenate(X_tr), np.concatenate(y_tr)
    clf = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0)
    clf.fit(X_tr, y_tr)
    auc = roc_auc_score(np.concatenate(y_te), clf.predict_proba(np.concatenate(X_te))[:, 1])
    print(f"leak audit AUC = {auc:.3f}")
    assert auc < LEAK_AUC_MAX, f"generator leaks a per-edge fingerprint (AUC {auc:.3f})"


def test_ids_carry_no_label_information():
    g = generate(7)
    ids = np.arange(g.n)
    auc = roc_auc_score(g.labels, ids)
    assert 0.4 < auc < 0.6


def test_constant_answer_gets_prevalence():
    g = generate(3)
    assert abs(average_precision(g.labels, np.ones(g.n)) - g.labels.mean()) < 1e-9


def test_baselines_and_cheaters_score_zero():
    g = generate(11)
    pub = g.public
    from aml.features import baselines
    b = baselines(pub)
    answers = {
        "all_same": np.ones(g.n),
        "volume": b["total_amount"],
        "fan_in": b["fan_in"],
        "timeout": None,
    }
    book = ContributionBook()
    for _ in range(10):
        book.update(g.labels, answers, score_round(g.labels, pub, answers))
    assert book.weights(list(answers)).sum() == 0


def test_copies_are_grouped_but_different_rankings_are_not():
    rng = np.random.default_rng(0)
    a = rng.random(5000)
    groups = copy_groups({"a": a, "a_copy": a + rng.normal(0, 1e-6, 5000), "b": rng.random(5000)})
    assert sorted(groups["a"]) == ["a", "a_copy"]
    assert groups["b"] == ["b"]


def test_wire_roundtrip():
    g = generate(5)
    back = decode_graph(encode_graph(g.public))
    assert back["n"] == g.n and np.array_equal(back["src"], g.src)
    s = np.random.default_rng(1).random(g.n)
    assert np.allclose(decode_scores(encode_scores(s), g.n), s.astype(np.float32))
    assert decode_scores(encode_scores(s[:-1]), g.n) is None
    assert decode_scores("not base64!!", g.n) is None


def test_features_shape():
    g = generate(9)
    f = account_features(g.public)
    assert f.shape[0] == g.n and np.all(np.isfinite(f))


def test_per_miner_shuffle_maps_back():
    from aml.commitment import permute_graph
    from aml.features import baselines
    g = generate(21)
    pub = g.public
    rng = np.random.default_rng(0)
    pg, perm = permute_graph(pub, rng)
    assert not np.array_equal(pg["src"], pub["src"])
    # A miner ranking on its shuffled copy gets the same AP once mapped back.
    seen = baselines(pg)["total_amount"]
    assert abs(average_precision(g.labels, seen[perm]) - average_precision(g.labels, baselines(pub)["total_amount"])) < 1e-12


def test_seed_derivation_is_reproducible():
    from aml.commitment import decode, derive_seed, encode, label_digest
    s = bytes(range(32))
    assert derive_seed(s, 5, 3) == derive_seed(s, 5, 3) != derive_seed(s, 5, 4)
    assert decode(encode(7, s, 'abc123abc123')) == (7, s, 'abc123abc123')
    assert decode(f'aml1:7:{s.hex()}') == (7, s, None)  # older format still reads
    g1, g2 = generate(derive_seed(s, 1, 0)), generate(derive_seed(s, 1, 0))
    assert label_digest(g1.labels) == label_digest(g2.labels)


def test_seed_schedule_secret_never_used_when_public_and_never_overwritten(tmp_path):
    from types import SimpleNamespace as NS

    from aml.commitment import SeedSchedule, decode

    wallet = NS(hotkey=NS(ss58_address="hk"))

    class Chain:
        """12 s blocks; a commitment replaces a pending one and reveals 103 blocks later."""
        now, pending, revealed, lost, commits, down = 0.0, None, [], 0, 0, False

        def settle(self):
            if self.pending and self.get_current_block() >= self.pending[1]:
                self.revealed = self.revealed + [self.pending]
                self.pending = None

        def get_current_block(self):
            if self.down:
                raise ConnectionError("offline")
            return 1000 + int(self.now // 12)

        def set_reveal_commitment(self, wallet, netuid, data, blocks_until_reveal):
            self.settle()
            self.lost += self.pending is not None
            self.commits += 1
            self.pending = (data, self.get_current_block() + blocks_until_reveal + 3)
            return NS(success=True, message="")

        def query_module(self, **_):
            self.settle()
            return NS(value_serialized=self.revealed)

    c, path = Chain(), str(tmp_path / "seed.json")
    mk = lambda: SeedSchedule(100, path, safety_seconds=90, clock=lambda: c.now)
    s, ran, committed_at = mk(), [], {}
    for step in range(1200):                       # 10 hours of 30 s rounds
        if step in (15, 700):
            s = mk()                               # validator restarts
            assert s.start()
        if step == 400:
            c.now += 6 * 3600                      # the machine sleeps for six hours
        ok, _ = s.prepare(c, wallet, 1)
        committed_at.setdefault(s.epoch, c.now)
        if ok:
            _, epoch, rnd, _ = s.next_seed()
            ran.append((epoch, rnd))
            assert c.now + 30 < committed_at[epoch] + 100 * 12     # answered before the secret is public
        c.now += 30
    assert c.lost == 0 and len(set(ran)) == len(ran)               # nothing overwritten, no seed reused
    assert c.commits > 20 and len(ran) > 900                       # and the pauses stay short
    epochs = [decode(d)[0] for d, _ in c.revealed]
    assert set(e for e, _ in ran) - set(epochs) <= {s.epoch}       # every finished epoch is verifiable


def test_parse_revealed_handles_text_hex_and_bytes():
    from aml.commitment import decode, encode, parse_revealed

    msg = encode(1039926494, bytes(range(32)), "abc123abc123")
    raw = ((len(msg) << 2) | 1).to_bytes(2, "little") + msg.encode()   # SCALE length prefix
    got = parse_revealed([(raw.decode(), 10), ("0x" + raw.hex(), 11), (raw, 12), ("unrelated", 13)])
    assert [b for b, _ in got] == [10, 11, 12]
    assert all(decode(t) == (1039926494, bytes(range(32)), "abc123abc123") for _, t in got)
    assert parse_revealed(None) == []


def _toy_rounds(n_rounds=60):
    """Labels plus two independent, equally informative noisy rankings."""
    rng = np.random.default_rng(4)
    for _ in range(n_rounds):
        y = rng.random(3000) < 0.02
        yield rng, y, y * 1.5 + rng.normal(0, 1, 3000), y * 1.5 + rng.normal(0, 1, 3000)


def _res(y, answers):
    return {"bar": 1.5 * y.mean(), "miners": {k: {"ap": None if v is None else average_precision(y, v)}
                                              for k, v in answers.items()}}


def test_copies_earn_nothing_extra_and_do_not_hurt_the_original():
    def run(copies, noise):
        book, owner = ContributionBook(), []
        for i, (rng, y, a, b) in enumerate(_toy_rounds()):
            ans = {"a": a, "b": b, **{f"c{j}": a + rng.normal(0, noise, len(a)) for j in range(copies)}}
            book.update(y, ans, _res(y, ans))
            w = dict(zip(ans, book.weights(list(ans))))
            if i >= 20:
                owner.append((w["a"] + sum(w[k] for k in w if k[0] == "c"), w["b"]))
        return np.mean(owner, axis=0)
    solo = run(0, 0.0)
    assert solo[0] > 0.2 and solo[1] > 0.2           # both independent miners are paid
    for noise in (0.0, 0.3, 1.0):
        assert abs(run(15, noise)[0] - solo[0]) < 0.06


def test_book_state_roundtrip_timeouts_and_deregistration():
    book = ContributionBook()
    for _, y, a, b in _toy_rounds(20):
        ans = {"a": a, "b": b}
        book.update(y, ans, _res(y, ans), registered=["a", "b"])
    again = ContributionBook.from_state(__import__("json").loads(__import__("json").dumps(book.state())))
    assert np.allclose(again.weights(["a", "b"]), book.weights(["a", "b"]))
    assert ContributionBook.from_state({"alpha": 0.2, "ema": {"a": 1.0}}).order == []   # older format
    for _, y, a, b in _toy_rounds(60):
        ans = {"a": None, "b": b}                    # a stops answering
        again.update(y, ans, _res(y, ans), registered=["a", "b"])
    assert again.weights(["a", "b"])[0] < 1e-3
    again.update(y, {"b": b}, _res(y, {"b": b}), registered=["b"])
    assert again.order == ["b"]


def test_equal_miners_are_paid_equally_whoever_came_first():
    from aml.scoring import shapley
    w = {}
    for names in (("a", "b"), ("b", "a")):
        book = ContributionBook()
        for _, y, a, b in _toy_rounds(80):
            vals = {"a": a, "b": b}
            ans = {k: vals[k] for k in names}
            book.update(y, ans, _res(y, ans))
        w[names] = book.weights(["a", "b"])
    assert np.allclose(w["a", "b"], w["b", "a"], atol=0.05)
    # Shapley values add up to the value of everyone together.
    _, y, a, b = next(_toy_rounds(1))
    s = {"a": np.exp(a), "b": np.exp(b)}
    assert abs(sum(shapley(y, s, 0.0).values()) - average_precision(y, s["a"] + s["b"])) < 1e-9
