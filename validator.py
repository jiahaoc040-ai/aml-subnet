"""AML subnet validator (bittensor 10.5.0).

Every round: build a fresh synthetic transaction graph with hidden laundering
accounts, send it to every serving miner, score each answer against the hidden
labels, keep a moving average per miner, and set weights once per tempo.

    python validator.py --wallet.name validator --wallet.hotkey default --netuid <NETUID> \
        --subtensor.network test --logging.info
"""
import argparse
import asyncio
import json
import os
import random
import time
import traceback
from typing import List

import numpy as np
from bittensor import Config, Dendrite, Subtensor, Wallet
from bittensor.utils.btlogging import logging

from generator import generate_round, load_knob_ranges
from protocol import AMLDetection
from scoring import average_precision, duplicate_groups


class Validator:
    def __init__(self, config=None, wallet=None, subtensor=None, metagraph=None, dendrite=None):
        """Normal use: Validator().run(). Tests can pass fake chain objects."""
        self.config = config or self.get_config()
        if wallet is None:
            self.setup_logging()
            self.wallet = Wallet(config=self.config)
            self.subtensor = Subtensor(config=self.config)
            self.metagraph = self.subtensor.metagraph(netuid=self.config.netuid)
            self.dendrite = Dendrite(wallet=self.wallet)
            if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
                logging.error(
                    f"Validator hotkey {self.wallet.hotkey.ss58_address} is not registered on netuid "
                    f"{self.config.netuid}. Run `btcli subnets register` first."
                )
                raise SystemExit(1)
        else:
            self.wallet, self.subtensor, self.metagraph, self.dendrite = wallet, subtensor, metagraph, dendrite
        self.my_uid = self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        self.moving_avg = np.zeros(len(self.metagraph.uids), dtype=np.float64)
        self.hotkeys = list(self.metagraph.hotkeys)
        self.rng = random.SystemRandom()
        self.knob_ranges = load_knob_ranges(getattr(self.config, "knob_ranges", "") or None)
        self.round_log = os.path.join(self.config.full_path, "rounds.jsonl")
        self.loop = asyncio.new_event_loop()  # one loop for the dendrite's HTTP session

    def get_config(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--netuid", type=int, default=1, help="The chain subnet uid.")
        parser.add_argument("--round_seconds", type=int, default=60, help="Seconds between rounds.")
        parser.add_argument("--n_accounts", type=int, default=1000, help="Accounts per synthetic graph.")
        parser.add_argument("--timeout", type=float, default=30.0, help="Seconds a miner has to answer.")
        parser.add_argument("--alpha", type=float, default=0.1, help="Moving-average weight of the newest round.")
        parser.add_argument(
            "--knob_ranges", type=str, default="",
            help="Private JSON file of generator knob ranges (keep it off GitHub). Default: public ranges.",
        )
        Subtensor.add_args(parser)
        logging.add_args(parser)
        Wallet.add_args(parser)
        config = Config(parser)
        config.full_path = os.path.expanduser(
            "{}/{}/{}/netuid{}/validator".format(
                config.logging.logging_dir, config.wallet.name, config.wallet.hotkey, config.netuid
            )
        )
        os.makedirs(config.full_path, exist_ok=True)
        return config

    def setup_logging(self):
        logging(config=self.config, logging_dir=self.config.full_path)
        logging.info(f"Running AML validator on subnet {self.config.netuid}, network {self.config.subtensor.network}")

    # ---------------------------------------------------------------- round
    def resync(self):
        """Reset scores of uids whose hotkey changed (a new miner took the slot)."""
        new_hotkeys = list(self.metagraph.hotkeys)
        if len(new_hotkeys) > len(self.moving_avg):
            self.moving_avg = np.concatenate([self.moving_avg, np.zeros(len(new_hotkeys) - len(self.moving_avg))])
        for uid, hk in enumerate(new_hotkeys):
            if uid < len(self.hotkeys) and self.hotkeys[uid] != hk:
                self.moving_avg[uid] = 0.0
        self.hotkeys = new_hotkeys

    def miner_uids(self) -> List[int]:
        return [
            int(uid)
            for uid in self.metagraph.uids
            if int(uid) != self.my_uid and self.metagraph.axons[int(uid)].is_serving
        ]

    async def run_round(self) -> dict:
        difficulty = round(self.rng.uniform(0.2, 0.9), 2)
        graph, labels = generate_round(
            n_accounts=self.config.n_accounts, difficulty=difficulty, knob_ranges=self.knob_ranges
        )
        uids = self.miner_uids()
        if not uids:
            logging.warning("No serving miners found.")
            return {"round_id": graph["round_id"], "difficulty": difficulty, "scores": {}}

        synapse = AMLDetection(**graph)
        responses = await self.dendrite.forward(
            axons=[self.metagraph.axons[u] for u in uids],
            synapse=synapse,
            timeout=self.config.timeout,
            deserialize=False,
        )
        round_scores, answers, latency = {}, {}, {}
        for uid, resp in zip(uids, responses):
            ok = resp is not None and resp.dendrite.status_code == 200 and isinstance(resp.scores, dict)
            round_scores[uid] = average_precision(resp.scores, labels, graph["accounts"]) if ok else 0.0
            if ok:
                answers[uid] = resp.scores
                pt = resp.dendrite.process_time
                latency[uid] = float(pt) if pt is not None else float("inf")

        # Same answer from several uids (one model on many hotkeys, or a miner relaying another
        # miner's answer): only the fastest in each group keeps its score. A relay is always slower
        # than the miner it copies, so it earns nothing.
        duplicates = duplicate_groups(answers, graph["accounts"])
        for group in duplicates:
            keep = min(group, key=lambda u: latency[u])
            for u in group:
                if u != keep:
                    round_scores[u] = 0.0

        a = self.config.alpha
        for uid in uids:
            self.moving_avg[uid] = (1 - a) * self.moving_avg[uid] + a * round_scores[uid]

        record = {
            "time": time.time(),
            "round_id": graph["round_id"],
            "difficulty": difficulty,
            "n_illicit": len(labels),
            "scores": {str(u): round(s, 4) for u, s in round_scores.items()},
            "duplicate_groups": duplicates,
            "moving_avg": {str(u): round(float(self.moving_avg[u]), 4) for u in uids},
        }
        with open(self.round_log, "a") as f:
            f.write(json.dumps(record) + "\n")
        logging.info(
            f"round {graph['round_id']} difficulty {difficulty}: "
            + ", ".join(f"uid {u}: {s:.3f} (avg {self.moving_avg[u]:.3f})" for u, s in round_scores.items())
        )
        return record

    # -------------------------------------------------------------- weights
    def weights(self) -> np.ndarray:
        w = np.clip(self.moving_avg, 0, None).copy()
        w[self.my_uid] = 0.0
        total = w.sum()
        return w / total if total > 0 else w

    def maybe_set_weights(self):
        tempo = self.subtensor.tempo(self.config.netuid) or 360
        limit = self.subtensor.weights_rate_limit(self.config.netuid) or 0
        since = self.subtensor.blocks_since_last_update(self.config.netuid, self.my_uid) or 0
        if since < max(tempo, limit):
            return
        w = self.weights()
        if w.sum() == 0:
            logging.info("All scores are zero; skipping set_weights.")
            return
        uids = [int(u) for u in self.metagraph.uids]
        logging.info("Setting weights: " + ", ".join(f"uid {u}: {w[u]:.3f}" for u in uids if w[u] > 0))
        resp = self.subtensor.set_weights(
            wallet=self.wallet, netuid=self.config.netuid, uids=uids, weights=w[: len(uids)].tolist(),
            wait_for_inclusion=True, wait_for_finalization=False, period=tempo,
        )
        if resp.success:
            logging.success("Weights set.")
        else:
            logging.error(f"Failed to set weights: {resp.message}")

    # ------------------------------------------------------------------ run
    def run(self):
        logging.info("Starting validator loop.")
        while True:
            try:
                t0 = time.time()
                self.metagraph.sync(subtensor=self.subtensor)
                self.resync()
                self.loop.run_until_complete(self.run_round())
                self.maybe_set_weights()
                time.sleep(max(0.0, self.config.round_seconds - (time.time() - t0)))
            except KeyboardInterrupt:
                logging.success("Validator stopped.")
                break
            except Exception:
                logging.error(traceback.format_exc())
                time.sleep(10)


if __name__ == "__main__":
    Validator().run()
