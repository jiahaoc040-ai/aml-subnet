"""Check that the validator did not change any round after seeing answers.

    python scripts/verify_rounds.py --netuid 741 --network test [--sample 20]
    (defaults: hotkey from the local owner/aml_validator wallet, log from the validator's folder)

1. Reads the validator's revealed seed commitments from chain
   (timelocked commitments become readable after their reveal block).
2. For rounds whose epoch secret is revealed, regenerates the graph from
   H(secret, epoch, round) and compares its hidden-label digest with the one
   the validator logged when it scored that round.

Any mismatch would mean the round's answers were graded against labels that
were not the ones committed before the round.

It also reports rounds that ran AFTER their secret became public: their labels
are honest, but a miner could have looked the answers up.
"""

import argparse
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bittensor import Subtensor  # noqa: E402

from aml.commitment import decode, derive_seed, generator_hash, label_digest, parse_revealed  # noqa: E402
from aml.generator import generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="test")
    ap.add_argument("--hotkey", default=None, help="validator hotkey ss58 (default: read from the local wallet)")
    ap.add_argument("--wallet", default="owner")
    ap.add_argument("--wallet-hotkey", default="aml_validator")
    ap.add_argument("--log", default=None, help="rounds_v3.csv (default: this wallet's validator folder)")
    ap.add_argument("--sample", type=int, default=20, help="rounds to regenerate (0 = all)")
    a = ap.parse_args()

    if a.log is None:
        a.log = os.path.expanduser(
            f"~/.bittensor/miners/{a.wallet}/{a.wallet_hotkey}/netuid{a.netuid}/validator/rounds_v3.csv")
    if a.hotkey is None:
        from bittensor_wallet import Wallet
        a.hotkey = Wallet(name=a.wallet, hotkey=a.wallet_hotkey).hotkey.ss58_address
    st = Subtensor(network=a.network)
    query = st.query_module(module="Commitments", name="RevealedCommitments", params=[a.netuid, a.hotkey])
    revealed = parse_revealed(getattr(query, "value_serialized", None) or getattr(query, "value", None))
    secrets_by_epoch = {}
    for block, data in revealed:
        d = decode(data)
        if d:
            secrets_by_epoch[d[0]] = (d[1], block, d[2])
    print(f"revealed seed commitments on chain: {len(secrets_by_epoch)} epoch(s)")
    local = generator_hash()
    for e, (_, block, ch) in sorted(secrets_by_epoch.items(), key=lambda x: x[1][1]):
        tag = "no code hash (older format)" if ch is None else (
            "generator code matches" if ch == local else f"GENERATOR CODE DIFFERS (chain {ch}, local {local})")
        print(f"  epoch {e} revealed at block {block}: {tag}")

    # Block time is 12 s, so a past block's time follows from the current block.
    now, head = time.time(), st.get_current_block()
    public_at = {e: now - (head - blk) * 12 for e, (_, blk, _) in secrets_by_epoch.items()}

    rounds = {}
    with open(a.log) as f:
        for row in csv.DictReader(f):
            rounds[(row["epoch"], row["round_in_epoch"])] = row  # one row per miner; round fields are identical
    done = [r for r in rounds.values() if int(r["committed"])]
    checkable = [r for r in done if int(r["epoch"]) in secrets_by_epoch]
    late = sum(float(r["time"]) >= public_at[int(r["epoch"])] for r in checkable)
    print(f"rounds in log: {len(rounds)}   verifiable now: {len(checkable)}   "
          f"secret not on chain (pending, or replaced before reveal): {len(done) - len(checkable)}")
    print(f"of the verifiable rounds, {len(checkable) - late} finished while the secret was still hidden, "
          f"{late} ran after it was public")
    if not checkable:
        print("nothing to verify yet: wait for the reveal block of the first epoch")
        return
    if a.sample and len(checkable) > a.sample:
        checkable = random.sample(checkable, a.sample)

    ok = bad = 0
    for r in sorted(checkable, key=lambda x: int(x["round"])):
        secret = secrets_by_epoch[int(r["epoch"])][0]
        seed = derive_seed(secret, int(r["epoch"]), int(r["round_in_epoch"]))
        match = seed == int(r["seed"]) and label_digest(generate(seed).labels) == r["label_digest"]
        ok += match
        bad += not match
        print(f"  round {r['round']:>5}  epoch {r['epoch']} #{r['round_in_epoch']:>3}  {'OK' if match else 'MISMATCH'}")
    print(f"\nverified {ok} round(s), {bad} mismatch(es)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
