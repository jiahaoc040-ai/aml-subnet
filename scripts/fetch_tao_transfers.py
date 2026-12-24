"""Download public TAO transfers from Bittensor mainnet (read-only: no wallet, no password).

    python scripts/fetch_tao_transfers.py --blocks 40          # quick test, about a minute
    python scripts/fetch_tao_transfers.py --hours 2            # run for 2 hours, newest blocks first

Writes data/tao_transfers.csv (block, seconds, from, to, amount in TAO). Safe to stop with
Ctrl+C and run again: finished chunks are kept in data/chunks/ and skipped next time.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CHUNKS = os.path.join(DATA, "chunks")
SIZE = 20
_sub = None
_net = "archive"


def address(x):
    if isinstance(x, str) and not x.startswith("0x"):
        return x
    from scalecodec.utils.ss58 import ss58_encode
    if isinstance(x, str):
        return ss58_encode(x, 42)
    while isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    return ss58_encode(bytes(x).hex(), 42)


def transfers(events):
    """Balances.Transfer events as [from, to, tao]. Accepts the client's dict or object forms."""
    out = []
    for e in events:
        e = getattr(e, "value", e)
        d = e.get("event", e)
        if not isinstance(d, dict):
            d = getattr(d, "value", {})
        if d.get("module_id", e.get("module_id")) != "Balances" or d.get("event_id", e.get("event_id")) != "Transfer":
            continue
        a = d.get("attributes", e.get("attributes"))
        f, t, v = (a["from"], a["to"], a["amount"]) if isinstance(a, dict) else a
        out.append([address(f), address(t), int(v) / 1e9])
    return out


def init(network):
    global _sub, _net
    _net, _sub = network, None


def work(first):
    """Fetch blocks [first, first + SIZE). Returns (first, transfers found, error or None)."""
    global _sub
    path = os.path.join(CHUNKS, f"{first}.json")
    if os.path.exists(path):
        return first, None, None
    err = None
    for attempt in range(4):
        try:
            if _sub is None:
                from bittensor import Subtensor
                _sub = Subtensor(network=_net).substrate
            rows = []
            for b in range(first, first + SIZE):
                h = _sub.get_block_hash(b)
                rows += [[b, *r] for r in transfers(_sub.get_events(block_hash=h))]
            with open(path + ".tmp", "w") as f:
                json.dump(rows, f)
            os.replace(path + ".tmp", path)
            return first, len(rows), None
        except KeyboardInterrupt:
            raise
        except Exception as e:
            err, _sub = f"{type(e).__name__}: {str(e)[:200]}", None  # reconnect and back off
            time.sleep(5 * (attempt + 1))
    return first, None, err


def merge():
    """Join the longest unbroken run of chunks that ends at the newest one."""
    have = {int(os.path.basename(p)[:-5]) for p in glob.glob(os.path.join(CHUNKS, "*.json"))}
    if not have:
        return
    run, c = [], max(have)
    while c in have:
        run.append(c)
        c -= SIZE
    start, n, people = run[-1], 0, set()
    with open(os.path.join(DATA, "tao_transfers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "seconds", "from", "to", "tao"])
        for c in reversed(run):
            for b, s, d, v in json.load(open(os.path.join(CHUNKS, f"{c}.json"))):
                w.writerow([b, (b - start) * 12, s, d, v])
                n += 1
                people.update((s, d))
    blocks = len(run) * SIZE
    print(f"data/tao_transfers.csv: {n:,} transfers, {len(people):,} addresses, "
          f"{blocks:,} unbroken blocks ({blocks * 12 / 86400:.2f} days), blocks {start} to {run[0] + SIZE - 1}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=216_000, help="how far back to go (216000 = 30 days)")
    ap.add_argument("--hours", type=float, default=12, help="stop after this long")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--network", default="archive")
    a = ap.parse_args()
    os.makedirs(CHUNKS, exist_ok=True)

    from bittensor import Subtensor
    head = Subtensor(network=a.network).get_current_block() - 10
    have = [int(os.path.basename(p)[:-5]) for p in glob.glob(os.path.join(CHUNKS, "*.json"))]
    # Continue behind earlier work instead of leaving a gap in front of it.
    top = max(have) if have else head // SIZE * SIZE - SIZE
    todo = [c for c in range(top, max(0, top - a.blocks), -SIZE)]
    started, done, found, bad = time.time(), 0, 0, 0
    print(f"mainnet block {head}; going back from {top + SIZE - 1}; Ctrl+C stops and keeps the data", flush=True)
    pool = mp.get_context("spawn").Pool(a.workers, init, (a.network,))
    try:
        for first, n, err in pool.imap(work, todo):
            if err:
                bad += 1
                print(f"  blocks from {first} failed: {err}", flush=True)
                if bad >= 3:
                    print("  stopping after 3 failures; run the same command again later")
                    break
                continue
            if n is None:
                continue
            done += 1
            found += n
            mins = (time.time() - started) / 60
            if done <= 2 or done % 25 == 0:
                rate = done * SIZE / max(mins, 1e-9)
                print(f"  {done * SIZE:,} blocks, {found:,} transfers, {mins:.1f} min, {rate:.0f} blocks/min "
                      f"(one day of chain = {7200 / rate:.0f} min)", flush=True)
            if mins > a.hours * 60:
                break
    except KeyboardInterrupt:
        print("\nstopped by you")
    finally:
        pool.terminate()
        pool.join()
    merge()


if __name__ == "__main__":
    main()
