import argparse
import os
import time
import traceback
from typing import Tuple

from bittensor import Subtensor, Wallet, Config, Axon
from bittensor.utils.btlogging import logging

import numpy as np

from aml.encoding import decode_graph, encode_scores
from aml.model import STRATEGIES, load_or_train, predict
from protocol import AMLGraph


class Miner:
    def __init__(self):
        self.subtensor = None
        self.wallet = None
        self.metagraph = None
        self.axon = None
        self.my_subnet_uid = None

        self.config = self.get_config()
        self.setup_logging()
        self.setup_bittensor_objects()
        self.rng = np.random.default_rng()
        self.model = None
        if self.config.strategy in ("honest", "noisy_copy"):
            logging.info("Loading reference model (first run trains it, about 20 seconds).")
            self.model = load_or_train(
                self.config.model_path, self.config.train_graphs, self.config.train_seed_base
            )
        logging.info(f"Miner strategy: {self.config.strategy}")

    def get_config(self):
        # Set up the configuration parser
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--strategy",
            default="honest",
            choices=STRATEGIES,
            help="honest = reference model. The others are cheaters for the arena demo.",
        )
        parser.add_argument(
            "--model_path",
            default="~/.aml_subnet/model.pkl",
            help="Where the reference model is cached.",
        )
        parser.add_argument(
            "--train_graphs", type=int, default=40, help="Graphs used to train the reference model."
        )
        parser.add_argument(
            "--train_seed_base", type=int, default=10_000_000,
            help="Training seeds. Give a second honest miner a different value, "
                 "otherwise it is an exact copy and earns nothing.",
        )
        # Adds override arguments for network and netuid.
        parser.add_argument(
            "--netuid", type=int, default=1, help="The chain subnet uid."
        )
        # Adds subtensor specific arguments.
        Subtensor.add_args(parser)
        # Adds logging specific arguments.
        logging.add_args(parser)
        # Adds wallet specific arguments.
        Wallet.add_args(parser)
        # Adds axon specific arguments.
        Axon.add_args(parser)
        # Parse the arguments.
        config = Config(parser)
        # Set up logging directory
        config.full_path = os.path.expanduser(
            "{}/{}/{}/netuid{}/{}".format(
                config.logging.logging_dir,
                config.wallet.name,
                config.wallet.hotkey,
                config.netuid,
                "miner",
            )
        )
        # Ensure the directory for logging exists.
        os.makedirs(config.full_path, exist_ok=True)
        return config

    def setup_logging(self):
        # Activate Bittensor's logging with the set configurations.
        logging(config=self.config, logging_dir=self.config.full_path)
        logging.info(
            f"Running miner for subnet: {self.config.netuid} on network: {self.config.subtensor.network} with config:"
        )
        logging.info(self.config)

    def setup_bittensor_objects(self):
        # Initialize Bittensor miner objects
        logging.info("Setting up Bittensor objects.")

        # Initialize wallet.
        self.wallet = Wallet(config=self.config)
        logging.info(f"Wallet: {self.wallet}")

        # Initialize subtensor.
        self.subtensor = Subtensor(config=self.config)
        logging.info(f"Subtensor: {self.subtensor}")

        # Initialize metagraph.
        self.metagraph = self.subtensor.metagraph(netuid=self.config.netuid)
        logging.info(f"Metagraph: {self.metagraph}")

        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            logging.error(
                f"\nYour miner: {self.wallet} is not registered to chain connection: {self.subtensor} \nRun 'btcli register' and try again."
            )
            exit()
        else:
            # Each miner gets a unique identity (UID) in the network.
            self.my_subnet_uid = self.metagraph.hotkeys.index(
                self.wallet.hotkey.ss58_address
            )
            logging.info(f"Running miner on uid: {self.my_subnet_uid}")

    def blacklist_fn(self, synapse: AMLGraph) -> Tuple[bool, str]:
        # Ignore requests from unrecognized entities.
        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            logging.trace(f"Blacklisting unrecognized hotkey {synapse.dendrite.hotkey}")
            return True, None
        logging.trace(f"Not blacklisting recognized hotkey {synapse.dendrite.hotkey}")
        return False, None

    def forward(self, synapse: AMLGraph) -> AMLGraph:
        start = time.time()
        g = decode_graph(synapse.graph_b64)
        scores = predict(self.config.strategy, g, self.model, self.rng)
        synapse.scores_b64 = encode_scores(scores)
        synapse.graph_b64 = ""  # do not send the graph back
        logging.info(
            f"Round {synapse.round_id}: {g['n']} accounts, {len(g['src'])} transfers, "
            f"answered in {time.time() - start:.2f}s"
        )
        return synapse

    def setup_axon(self):
        # Build and link miner functions to the axon.
        self.axon = Axon(wallet=self.wallet, config=self.config)

        # Attach functions to the axon.
        logging.info("Attaching forward function to axon.")
        self.axon.attach(
            forward_fn=self.forward,
            blacklist_fn=self.blacklist_fn,
        )

        # Serve the axon.
        logging.info(
            f"Serving axon on network: {self.config.subtensor.network} with netuid: {self.config.netuid}"
        )
        self.axon.serve(netuid=self.config.netuid, subtensor=self.subtensor)
        logging.info(f"Axon: {self.axon}")

        # Start the axon server.
        logging.info(f"Starting axon server on port: {self.config.axon.port}")
        self.axon.start()

    def run(self):
        self.setup_axon()

        # Keep the miner alive.
        logging.info("Starting main loop")
        step = 0
        failures = 0
        while True:
            try:
                # Periodically update our knowledge of the network graph.
                if step % 60 == 0:
                    self.metagraph.sync()
                    log = (
                        f"Block: {self.metagraph.block.item()} | "
                        f"Incentive: {self.metagraph.I[self.my_subnet_uid]} | "
                    )
                    logging.info(log)
                step += 1
                failures = 0
                time.sleep(1)

            except KeyboardInterrupt:
                self.axon.stop()
                logging.success("Miner killed by keyboard interrupt.")
                break
            except Exception as e:
                # Chain unreachable etc.: back off instead of spinning, and give up
                # after about 5 minutes so a dead chain cannot fill the disk.
                failures += 1
                logging.error(f"Main loop error ({failures}): {e}")
                if failures == 1:
                    logging.error(traceback.format_exc())
                if failures >= 30:
                    logging.error("Chain unreachable for about 5 minutes; stopping miner.")
                    self.axon.stop()
                    break
                time.sleep(10)
                continue


# Run the miner.
if __name__ == "__main__":
    miner = Miner()
    miner.run()
