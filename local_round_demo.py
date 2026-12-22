"""One full detection round over the network, without a chain.

Starts a miner Axon on 127.0.0.1 that runs the reference detector, has a
validator Dendrite send it a fresh transaction graph, and scores the answer
against the hidden labels. Chain steps (register, set_weights) still need
localnet or testnet.
"""
import asyncio
import json
import tempfile
import time
from typing import Tuple

from bittensor import Axon, Config, Dendrite
from bittensor_wallet import Wallet

from baseline_miner_logic import detect
from generator import generate_round
from protocol import AMLDetection
from scoring import average_precision


def make_wallet(root: str, name: str) -> Wallet:
    w = Wallet(name=name, hotkey="default", path=root)
    w.create_new_coldkey(use_password=False, overwrite=True, suppress=True)
    w.create_new_hotkey(use_password=False, overwrite=True, suppress=True)
    return w


async def main():
    root = tempfile.mkdtemp(prefix="aml_wallets_")
    miner_w = make_wallet(root, "miner")
    validator_w = make_wallet(root, "validator")
    registered = {validator_w.hotkey.ss58_address}

    def forward(synapse: AMLDetection) -> AMLDetection:
        synapse.scores = detect(
            {"accounts": synapse.accounts, "transfers": synapse.transfers,
             "window_seconds": synapse.window_seconds}
        )
        return synapse

    def blacklist(synapse: AMLDetection) -> Tuple[bool, str]:
        if synapse.dendrite.hotkey not in registered:
            return True, "unregistered hotkey"
        return False, "ok"

    cfg = Config(Axon)
    cfg.axon.port = 8911
    cfg.axon.ip = "127.0.0.1"
    cfg.axon.external_ip = "127.0.0.1"
    axon = Axon(wallet=miner_w, config=cfg)
    axon.attach(forward_fn=forward, blacklist_fn=blacklist)
    axon.start()

    dendrite = Dendrite(wallet=validator_w)
    try:
        for difficulty in (0.2, 0.5, 0.8):
            graph, labels = generate_round(difficulty=difficulty)
            payload_kb = len(json.dumps(graph)) / 1024
            synapse = AMLDetection(**graph)
            t0 = time.time()
            resp = (await dendrite.forward(axons=[axon.info()], synapse=synapse, timeout=30, deserialize=False))[0]
            elapsed = time.time() - t0
            ap = average_precision(resp.scores or {}, labels, graph["accounts"])
            print(
                f"difficulty {difficulty}: status={resp.dendrite.status_code} "
                f"payload={payload_kb:.0f} KB round_trip={elapsed:.2f}s "
                f"illicit={len(labels)} answered={len(resp.scores or {})} average_precision={ap:.3f}"
            )
            assert resp.dendrite.status_code == 200 and resp.scores
        print("LOCAL ROUND DEMO PASSED")
    finally:
        await dendrite.aclose_session()
        axon.stop()


if __name__ == "__main__":
    asyncio.run(main())
