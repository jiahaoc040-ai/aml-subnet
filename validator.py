import argparse
import asyncio
import csv
import json
import os
import secrets
import time
import traceback

import numpy as np
from bittensor import Config, Dendrite, Subtensor, Wallet
from bittensor.utils.btlogging import logging

from aml.commitment import SeedSchedule, label_digest, permute_graph
from aml.encoding import decode_scores, encode_graph
from aml.generator import generate
from aml.scoring import EMA_ALPHA, ContributionBook, score_round
from protocol import AMLGraph


class Validator:
    """Each round: generate a fresh graph, send it to every serving miner,
    score the answers against the hidden labels, update the per-hotkey EMA
    and set weights on chain (respecting the subnet's weights rate limit)."""

    def __init__(self):
        self.config = self.get_config()
        self.setup_logging()
        self.setup_bittensor_objects()
        self.my_uid = self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        self.tempo = self.subtensor.tempo(self.config.netuid)
        self.state_path = os.path.join(self.config.full_path, "state.json")
        self.log_path = os.path.join(self.config.full_path, "rounds_v3.csv")
        self.book, self.round_id = self.load_state()
        self.seeds = SeedSchedule(self.config.reveal_blocks, os.path.join(self.config.full_path, "seed_state.json"),
                                  safety_seconds=60.0 + self.config.timeout)
        self.last_note = None
        self.rng = np.random.default_rng(secrets.randbits(63))
        if not self.config.no_commit:
            note = self.seeds.start()
            if note:
                logging.info(f"Seed commitment: {note}")

    def get_config(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--netuid", type=int, default=1, help="The chain subnet uid.")
        parser.add_argument("--timeout", type=float, default=30.0, help="Seconds a miner has to answer.")
        parser.add_argument("--round_interval", type=float, default=30.0, help="Seconds between rounds.")
        parser.add_argument("--alpha", type=float, default=EMA_ALPHA, help="EMA smoothing per round.")
        parser.add_argument("--reset_state", action="store_true", help="Forget saved EMA history.")
        parser.add_argument("--reveal_blocks", type=int, default=100, help="Blocks until a seed commitment becomes public; rounds stop shortly before.")
        parser.add_argument("--no_commit", action="store_true", help="Do not commit seeds on chain.")
        parser.add_argument("--same_graph", action="store_true", help="Send every miner the same ids (no per-miner shuffle).")
        Subtensor.add_args(parser)
        logging.add_args(parser)
        Wallet.add_args(parser)
        config = Config(parser)
        config.full_path = os.path.expanduser(
            "{}/{}/{}/netuid{}/validator".format(
                config.logging.logging_dir,
                config.wallet.name,
                config.wallet.hotkey,
                config.netuid,
            )
        )
        os.makedirs(config.full_path, exist_ok=True)
        return config

    def setup_logging(self):
        logging(config=self.config, logging_dir=self.config.full_path)
        logging.info(
            f"Running validator for subnet: {self.config.netuid} on network: {self.config.subtensor.network}"
        )

    def setup_bittensor_objects(self):
        logging.info("Setting up Bittensor objects.")
        self.wallet = Wallet(config=self.config)
        logging.info(f"Wallet: {self.wallet}")
        self.subtensor = Subtensor(config=self.config)
        logging.info(f"Subtensor: {self.subtensor}")
        self.dendrite = Dendrite(wallet=self.wallet)
        logging.info(f"Dendrite: {self.dendrite}")
        self.metagraph = self.subtensor.metagraph(netuid=self.config.netuid)
        logging.info(f"Metagraph: {self.metagraph}")
        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            logging.error(
                f"Your validator: {self.wallet} is not registered to chain connection: {self.subtensor} \n"
                "Run 'btcli register' and try again."
            )
            exit()
        logging.info(f"Running validator on uid: {self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)}")

    # ---------- persistence ----------

    def load_state(self):
        if not self.config.reset_state and os.path.exists(self.state_path):
            with open(self.state_path) as f:
                st = json.load(f)
            book = ContributionBook.from_state(st["book"], self.config.alpha)
            logging.info(f"Loaded history for {len(book.order)} hotkeys.")
            return book, int(st.get("round_id", 0))
        return ContributionBook(self.config.alpha), 0

    def save_state(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"round_id": self.round_id, "book": self.book.state()}, f)
        os.replace(tmp, self.state_path)

    def log_round(self, res, uids, hotkeys, weights, gen_meta):
        new = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["round", "time", "seed", "epoch", "round_in_epoch", "committed", "label_digest",
                            "n_accounts", "prevalence", "bar",
                            "uid", "hotkey", "ap", "group_size", "contribution", "weight"])
            for uid, hk, wt in zip(uids, hotkeys, weights):
                d = res["miners"].get(hk)
                if d is None:
                    continue
                w.writerow([self.round_id, int(time.time()), gen_meta["seed"], gen_meta["epoch"],
                            gen_meta["round_in_epoch"], int(gen_meta["committed"]), gen_meta["digest"], gen_meta["n"],
                            round(res["prevalence"], 5), round(res["bar"], 5), uid, hk,
                            "" if d["ap"] is None else round(d["ap"], 5), d["group"],
                            round(d["contribution"], 5), round(float(wt), 5)])

    # ---------- one round ----------

    def run_round(self):
        # Seed epoch: committed on chain (timelocked) before its rounds, and used only while
        # still secret. Parameter ranges are public (aml/generator.py).
        if not self.config.no_commit:
            ready, note = self.seeds.prepare(self.subtensor, self.wallet, self.config.netuid)
            if note and note != self.last_note:
                logging.info(f"Seed commitment: {note}")
            self.last_note = note
            if not ready:
                return
        self.round_id += 1
        self.metagraph.sync()
        uids = [int(u) for u in self.metagraph.uids]
        hotkeys = list(self.metagraph.hotkeys)

        # Miners = every serving axon except ourselves.
        targets = [
            i for i, ax in enumerate(self.metagraph.axons)
            if i != self.my_uid and ax.is_serving
        ]
        if not targets:
            logging.warning("No serving miners found; skipping round.")
            return

        seed, epoch, rie, committed = self.seeds.next_seed()
        t0 = time.time()
        g = generate(seed)
        digest = label_digest(g.labels)
        logging.info(
            f"Round {self.round_id}: {g.n} accounts, {len(g.src)} transfers, "
            f"{int(g.labels.sum())} laundering accounts, typologies {g.meta['typologies']} "
            f"(generated in {time.time() - t0:.1f}s) | epoch {epoch} round {rie} "
            f"{'committed' if committed and not self.config.no_commit else 'uncommitted'} labels {digest}"
        )

        # Each miner gets its own copy with shuffled account ids, so a raw answer
        # cannot be passed to another miner without solving the graph matching.
        synapses, perms = [], []
        for _ in targets:
            if self.config.same_graph:
                pg, perm = g.public, np.arange(g.n)
            else:
                pg, perm = permute_graph(g.public, self.rng)
            synapses.append(AMLGraph(round_id=self.round_id, graph_b64=encode_graph(pg), n_accounts=g.n))
            perms.append(perm)

        async def ask_all():
            return await asyncio.gather(*[
                self.dendrite.forward(axons=self.metagraph.axons[i], synapse=syn, timeout=self.config.timeout)
                for i, syn in zip(targets, synapses)
            ])

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        responses = loop.run_until_complete(ask_all())

        answers = {}
        for i, resp, perm in zip(targets, responses, perms):
            seen = decode_scores(getattr(resp, "scores_b64", None), g.n)
            answers[hotkeys[i]] = None if seen is None else seen[perm]  # back to original ids

        res = score_round(g.labels, g.public, answers)
        self.book.update(g.labels, answers, res, registered=hotkeys)
        weights = self.book.weights(hotkeys)
        weights[self.my_uid] = 0.0
        if weights.sum() > 0:
            weights = weights / weights.sum()

        base = ", ".join(f"{k}={v:.3f}" for k, v in res["baselines"].items())
        logging.info(f"Prevalence {res['prevalence']:.4f} | baselines: {base} | bar {res['bar']:.3f}")
        for i in targets:
            d = res["miners"][hotkeys[i]]
            ap = "timeout/invalid" if d["ap"] is None else f"{d['ap']:.3f}"
            logging.info(
                f"  uid {uids[i]:3d}  AP {ap:>15}  group {d['group']}  contribution {d['contribution']:+.3f}  "
                f"weight {weights[i]:.3f}"
            )

        self.log_round(res, uids, hotkeys, weights, {"seed": seed, "n": g.n, "epoch": epoch,
                       "round_in_epoch": rie, "committed": committed and not self.config.no_commit,
                       "digest": digest})
        self.save_state()
        self.maybe_set_weights(uids, weights)

    def maybe_set_weights(self, uids, weights):
        if weights.sum() <= 0:
            logging.info("All qualities are 0 so far; not setting weights.")
            return
        since = self.subtensor.blocks_since_last_update(self.config.netuid, self.my_uid)
        limit = self.subtensor.weights_rate_limit(self.config.netuid) or 0
        if since is not None and since <= limit:
            logging.info(f"Weights rate limit: {since}/{limit} blocks since last update; will set later.")
            return
        logging.info(f"[blue]Setting weights: {[(u, round(float(w), 3)) for u, w in zip(uids, weights)]}[/blue]")
        response = self.subtensor.set_weights(
            wallet=self.wallet,
            netuid=self.config.netuid,
            uids=np.array(uids, dtype=np.int64),
            weights=weights.astype(np.float32),
            wait_for_inclusion=True,
            period=self.tempo,
        )
        if response.success:
            logging.success(f"Weights set successfully. Fee: {response.extrinsic_fee}")
        else:
            logging.error(f"Failed to set weights: {response.error} - {response.message}")

    def run(self):
        logging.info("Starting validator loop.")
        failures = 0
        while True:
            try:
                started = time.time()
                self.run_round()
                failures = 0
                time.sleep(max(0.0, self.config.round_interval - (time.time() - started)))
            except KeyboardInterrupt:
                logging.success("Keyboard interrupt detected. Exiting validator.")
                exit()
            except Exception as e:
                failures += 1
                logging.error(f"Round failed ({failures}): {e}")
                if failures == 1:
                    traceback.print_exc()
                if failures >= 30:
                    logging.error("Chain unreachable for about 5 minutes; stopping validator.")
                    exit(1)
                time.sleep(10)


if __name__ == "__main__":
    validator = Validator()
    validator.run()
