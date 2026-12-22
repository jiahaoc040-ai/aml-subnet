"""AML subnet miner (bittensor 10.5.0).

Receives a transaction graph, returns a suspicion score for every account.

    python miner.py --wallet.name miner --wallet.hotkey default --netuid <NETUID> \
        --subtensor.network test --axon.port 8901 --detector learned --logging.info
"""
import argparse
import os
import time
import traceback
from typing import Tuple

from bittensor import Axon, Config, Subtensor, Wallet
from bittensor.utils.btlogging import logging

from protocol import AMLDetection


class Miner:
    def __init__(self):
        self.config = self.get_config()
        self.setup_logging()
        self.load_detector()
        self.setup_bittensor_objects()

    def get_config(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--netuid", type=int, default=1, help="The chain subnet uid.")
        parser.add_argument(
            "--detector", choices=["learned", "rules"], default="learned",
            help="learned = gradient-boosted model (run `python learned_miner_logic.py train` first); rules = simple heuristics.",
        )
        parser.add_argument(
            "--blacklist.force_validator_permit", action="store_true", default=False,
            help="Only answer callers that hold a validator permit.",
        )
        Subtensor.add_args(parser)
        logging.add_args(parser)
        Wallet.add_args(parser)
        Axon.add_args(parser)
        config = Config(parser)
        config.full_path = os.path.expanduser(
            "{}/{}/{}/netuid{}/miner".format(
                config.logging.logging_dir, config.wallet.name, config.wallet.hotkey, config.netuid
            )
        )
        os.makedirs(config.full_path, exist_ok=True)
        return config

    def setup_logging(self):
        logging(config=self.config, logging_dir=self.config.full_path)
        logging.info(f"Running AML miner on subnet {self.config.netuid}, network {self.config.subtensor.network}")

    def load_detector(self):
        if self.config.detector == "learned":
            from learned_miner_logic import detect
        else:
            from baseline_miner_logic import detect
        self.detect = detect
        logging.info(f"Detector: {self.config.detector}")

    def setup_bittensor_objects(self):
        self.wallet = Wallet(config=self.config)
        self.subtensor = Subtensor(config=self.config)
        self.metagraph = self.subtensor.metagraph(netuid=self.config.netuid)
        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            logging.error(
                f"Miner hotkey {self.wallet.hotkey.ss58_address} is not registered on netuid "
                f"{self.config.netuid}. Run `btcli subnets register` first."
            )
            raise SystemExit(1)
        self.my_uid = self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        logging.info(f"Miner uid: {self.my_uid}")

    # ------------------------------------------------------------- handlers
    def forward(self, synapse: AMLDetection) -> AMLDetection:
        t0 = time.time()
        graph = {
            "accounts": synapse.accounts,
            "transfers": synapse.transfers,
            "window_seconds": synapse.window_seconds,
        }
        synapse.scores = self.detect(graph)
        logging.info(
            f"round {synapse.round_id}: {len(synapse.accounts)} accounts, "
            f"{len(synapse.transfers)} transfers, answered in {time.time() - t0:.2f}s"
        )
        return synapse

    def blacklist(self, synapse: AMLDetection) -> Tuple[bool, str]:
        hotkey = synapse.dendrite.hotkey
        if hotkey not in self.metagraph.hotkeys:
            return True, "Unrecognized hotkey"
        if self.config.blacklist.force_validator_permit:
            uid = self.metagraph.hotkeys.index(hotkey)
            if not bool(self.metagraph.validator_permit[uid]):
                return True, "No validator permit"
        return False, "Hotkey recognized"

    def priority(self, synapse: AMLDetection) -> float:
        hotkey = synapse.dendrite.hotkey
        if hotkey not in self.metagraph.hotkeys:
            return 0.0
        return float(self.metagraph.S[self.metagraph.hotkeys.index(hotkey)])

    # ------------------------------------------------------------------ run
    def run(self):
        self.axon = Axon(wallet=self.wallet, config=self.config)
        self.axon.attach(forward_fn=self.forward, blacklist_fn=self.blacklist, priority_fn=self.priority)
        self.axon.serve(netuid=self.config.netuid, subtensor=self.subtensor)
        self.axon.start()
        logging.info(f"Axon serving on port {self.config.axon.port}")

        step = 0
        while True:
            try:
                if step % 60 == 0:
                    self.metagraph.sync(subtensor=self.subtensor)
                    logging.info(
                        f"Block {self.metagraph.block.item()} | Incentive {float(self.metagraph.I[self.my_uid]):.4f}"
                    )
                step += 1
                time.sleep(1)
            except KeyboardInterrupt:
                self.axon.stop()
                logging.success("Miner stopped.")
                break
            except Exception:
                logging.error(traceback.format_exc())


if __name__ == "__main__":
    Miner().run()
