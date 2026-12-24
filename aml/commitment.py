"""Seed commitment: the validator cannot change a round's graph after seeing answers.

Rounds are grouped into epochs. At the start of an epoch the validator draws a
32-byte secret S and puts it on chain with a *timelocked* commitment
(drand timelock encryption via `set_reveal_commitment`): nobody can read S
until the reveal block, after which the chain shows it to everyone.

Each round's seed is derived from S:   seed = H(S, epoch, round_in_epoch)
so every graph of the epoch, and its hidden labels, was fixed on chain before
any miner answered. scripts/verify_rounds.py regenerates past rounds from the
revealed secrets and checks them against the validator's round log.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time

import numpy as np

PREFIX = "aml1"


def derive_seed(secret: bytes, epoch: int, rnd: int) -> int:
    h = hashlib.sha256(secret + epoch.to_bytes(8, "big") + rnd.to_bytes(8, "big")).digest()
    return int.from_bytes(h[:8], "big") >> 1  # fits a non-negative int64


def label_digest(labels: np.ndarray) -> str:
    return hashlib.sha256(np.flatnonzero(labels).astype(np.int64).tobytes()).hexdigest()[:16]


GENERATOR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generator.py")


def generator_hash() -> str:
    """Short hash of the graph generator's source: proves the question rules did not change."""
    with open(GENERATOR_FILE, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def encode(epoch: int, secret: bytes, code_hash: str | None = None) -> str:
    code_hash = generator_hash() if code_hash is None else code_hash
    return f"{PREFIX}:{epoch}:{secret.hex()}:{code_hash}"


def decode(data: str):
    """Returns (epoch, secret, code_hash or None), or None if the data is not ours."""
    try:
        parts = data.strip().split(":")
        if parts[0] != PREFIX or len(parts) not in (3, 4):
            return None
        code_hash = parts[3] if len(parts) == 4 else None
        return int(parts[1]), bytes.fromhex(parts[2]), code_hash
    except Exception:
        return None


_ENTRY = re.compile(PREFIX + r":\d+:[0-9a-f]{64}(?::[0-9a-f]{12})?")


def parse_revealed(entries):
    """Turn raw `RevealedCommitments` storage into [(block, commitment_text), ...].

    Each entry is (data, block). Depending on the bytes, the substrate client returns
    `data` as "0x..." hex, as already decoded text, or as raw bytes, each still carrying
    a SCALE length prefix. bittensor 10.5.0 only handles hex and raises ValueError on
    the text form, so we read the storage ourselves and look for our own format.
    """
    out = []
    for data, block in entries or ():
        if isinstance(data, str):
            try:
                text = bytes.fromhex(data.removeprefix("0x")).decode("utf-8", errors="ignore")
            except ValueError:
                text = data
        else:
            text = bytes(data).decode("utf-8", errors="ignore")
        m = _ENTRY.search(text)
        if m:
            out.append((int(block), m.group(0)))
    return out


BLOCK_SECONDS = 12


class SeedSchedule:
    """Holds the current epoch secret and decides when it may still be used.

    Two rules, both needed:
    1. A committed secret is used only BEFORE it becomes public. Once the timelock
       opens, anyone can regenerate the epoch's graphs and labels, so rounds stop
       `safety_seconds` ahead of the reveal (this also covers the answer timeout).
    2. The chain keeps ONE pending commitment per hotkey: a new one replaces an
       unrevealed one, whose secret would then never be published. So the next
       epoch is committed only after the previous secret is visible on chain.

    Between the two there is a short pause with no rounds. The current epoch is saved
    to disk so a validator restart resumes it instead of overwriting it.
    """

    def __init__(self, reveal_blocks: int = 100, state_path: str | None = None,
                 safety_seconds: float = 90.0, clock=time.time):
        self.reveal_blocks = reveal_blocks
        self.state_path = state_path
        self.safety_seconds = safety_seconds
        self.clock = clock
        self.epoch = 0
        self.secret = secrets.token_bytes(32)
        self.round_in_epoch = 0
        self.committed = False
        self.commit_block = None
        self.commit_time = None
        self.reveal_blocks_pending = reveal_blocks

    # ---- persistence -------------------------------------------------------
    def _save(self):
        if not self.state_path:
            return
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"epoch": self.epoch, "secret": self.secret.hex(), "round_in_epoch": self.round_in_epoch,
                       "commit_block": self.commit_block, "commit_time": self.commit_time,
                       "reveal_blocks": self.reveal_blocks, "code_hash": generator_hash()}, f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.state_path)

    def _load(self):
        """Resume the saved epoch, if any. An epoch from other generator code, or without a
        commit time (older format), is kept only so that its reveal is waited for."""
        if not self.state_path or not os.path.exists(self.state_path):
            return False
        try:
            with open(self.state_path) as f:
                d = json.load(f)
            if d.get("commit_block") is None:
                return False
            self.epoch, self.secret = int(d["epoch"]), bytes.fromhex(d["secret"])
            self.round_in_epoch, self.commit_block = int(d["round_in_epoch"]), int(d["commit_block"])
            self.reveal_blocks_pending = int(d["reveal_blocks"])
            usable = d.get("commit_time") is not None and d.get("code_hash") == generator_hash()
            self.commit_time = float(d["commit_time"]) if usable else float("-inf")
            self.committed = True
            return True
        except Exception:
            return False

    # ---- timing ------------------------------------------------------------
    def _still_secret(self) -> bool:
        # Wall clock, because the timelock opens by time even if this machine slept or is offline.
        opens = self.commit_time + self.reveal_blocks_pending * BLOCK_SECONDS
        return self.clock() < opens - self.safety_seconds

    def _revealed(self, subtensor, wallet, netuid) -> bool:
        """Is the current epoch's secret visible on chain? Chain errors propagate to the caller."""
        block = subtensor.get_current_block()
        due = self.commit_block + self.reveal_blocks_pending
        if block < due:
            return False
        q = subtensor.query_module(module="Commitments", name="RevealedCommitments",
                                   params=[netuid, wallet.hotkey.ss58_address])
        seen = parse_revealed(getattr(q, "value_serialized", None) or getattr(q, "value", None))
        if any(decode(text)[0] == self.epoch for _, text in seen):
            return True
        return block > due + 50  # it was replaced or lost: do not wait forever

    def _commit_new(self, subtensor, wallet, netuid, epoch) -> tuple[bool, str]:
        secret, now = secrets.token_bytes(32), self.clock()  # clock read before sending: conservative
        try:
            block = subtensor.get_current_block()
            resp = subtensor.set_reveal_commitment(wallet=wallet, netuid=netuid, data=encode(epoch, secret),
                                                   blocks_until_reveal=self.reveal_blocks)
            if not resp.success:
                return False, str(getattr(resp, "message", ""))[:120]
        except Exception as e:
            return False, str(e)[:120]
        self.epoch, self.secret, self.round_in_epoch, self.committed = epoch, secret, 0, True
        self.commit_block, self.commit_time, self.reveal_blocks_pending = block, now, self.reveal_blocks
        self._save()
        return True, f"committed epoch {epoch} at block {block} (public after {self.reveal_blocks} blocks)"

    # ---- used by the validator ---------------------------------------------
    def start(self) -> str | None:
        return f"found saved epoch {self.epoch}" if self._load() else None

    def prepare(self, subtensor, wallet, netuid) -> tuple[bool, str | None]:
        """Call before every round. Returns (may_run_a_round, note)."""
        if self.committed:
            if self._still_secret():
                return True, None
            if not self._revealed(subtensor, wallet, netuid):
                return False, f"epoch {self.epoch} is about to become public; pausing until it has revealed"
            ok, msg = self._commit_new(subtensor, wallet, netuid, self.epoch + 1)
        else:
            ok, msg = self._commit_new(subtensor, wallet, netuid, int.from_bytes(secrets.token_bytes(4), "big"))
        return ok, msg if ok else f"commitment not accepted yet ({msg}); no rounds until it is"

    def next_seed(self) -> tuple[int, int, int, bool]:
        seed = derive_seed(self.secret, self.epoch, self.round_in_epoch)
        out = (seed, self.epoch, self.round_in_epoch, self.committed)
        self.round_in_epoch += 1
        if self.committed:
            self._save()
        return out


def permute_graph(g: dict, rng: np.random.Generator):
    """Give a miner its own copy of the graph with shuffled account ids.

    Returns (graph_for_miner, perm) where perm[original_id] = id_seen_by_miner.
    The miner's scores map back with scores_original = scores_seen[perm].
    """
    n = g["n"]
    perm = rng.permutation(n)
    out = dict(g)
    out["src"] = perm[g["src"]].astype(np.int32)
    out["dst"] = perm[g["dst"]].astype(np.int32)
    return out, perm
