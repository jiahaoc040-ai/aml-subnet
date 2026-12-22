"""Run the real Validator and Miner classes against fake chain objects.

Four miners answer over real HTTP on 127.0.0.1: the learned detector, the
rule-based detector, a lazy miner that flags everyone, and a copycat that relays the
learned miner's answer with a little noise added (slower, as a relay must be). The validator runs
several rounds and computes the weights it would set on chain. This checks
miner.py and validator.py end to end, except the chain calls themselves.
"""
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from bittensor import Axon, Config, Dendrite
from bittensor_wallet import Wallet

import baseline_miner_logic
import learned_miner_logic
from miner import Miner
from validator import Validator


def make_wallet(root, name):
    w = Wallet(name=name, hotkey="default", path=root)
    w.create_new_coldkey(use_password=False, overwrite=True, suppress=True)
    w.create_new_hotkey(use_password=False, overwrite=True, suppress=True)
    return w


class FakeMetagraph:
    def __init__(self, wallets, axons):
        self.hotkeys = [w.hotkey.ss58_address for w in wallets]
        self.uids = np.arange(len(wallets))
        self.axons = axons
        self.S = np.array([1000.0] + [0.0] * (len(wallets) - 1))
        self.validator_permit = np.array([True] + [False] * (len(wallets) - 1))

    def sync(self, subtensor=None):
        pass


class FakeSubtensor:
    def __init__(self):
        self.weights_set = []

    def tempo(self, netuid):
        return 10

    def weights_rate_limit(self, netuid):
        return 0

    def blocks_since_last_update(self, netuid, uid):
        return 100

    def set_weights(self, **kw):
        self.weights_set.append(kw)
        return SimpleNamespace(success=True, message="ok")


def lazy_detect(graph):
    return {a: 1.0 for a in graph["accounts"]}


_noise = np.random.default_rng(0)


def copycat_detect(graph):
    """Stands in for a relay: gets the learned miner's answer, adds noise, answers later."""
    ans = learned_miner_logic.detect(graph)
    time.sleep(1.0)
    return {a: min(1.0, max(0.0, v + float(_noise.normal(0, 0.02)))) for a, v in ans.items()}


def start_miner(wallet, port, detect, metagraph):
    m = Miner.__new__(Miner)
    m.config = SimpleNamespace(blacklist=SimpleNamespace(force_validator_permit=True))
    m.metagraph = metagraph
    m.detect = detect
    cfg = Config(Axon)
    cfg.axon.port, cfg.axon.ip, cfg.axon.external_ip = port, "127.0.0.1", "127.0.0.1"
    axon = Axon(wallet=wallet, config=cfg)
    axon.attach(forward_fn=m.forward, blacklist_fn=m.blacklist, priority_fn=m.priority)
    axon.start()
    return axon


def main(rounds=6):
    root = tempfile.mkdtemp(prefix="aml_net_")
    names = ["validator", "learned", "rules", "lazy", "copycat"]
    wallets = [make_wallet(root, n) for n in names]
    metagraph = FakeMetagraph(wallets, [None] * len(names))
    detectors = {1: learned_miner_logic.detect, 2: baseline_miner_logic.detect, 3: lazy_detect, 4: copycat_detect}
    axons = {uid: start_miner(wallets[uid], 8920 + uid, fn, metagraph) for uid, fn in detectors.items()}
    validator_axon_info = axons[1].info()
    validator_axon_info.ip = "0.0.0.0"  # validator does not serve
    metagraph.axons = [validator_axon_info] + [axons[u].info() for u in (1, 2, 3, 4)]

    subtensor = FakeSubtensor()
    config = SimpleNamespace(netuid=1, n_accounts=1000, timeout=30.0, alpha=0.3,
                             full_path=tempfile.mkdtemp(prefix="aml_val_"))
    v = Validator(config=config, wallet=wallets[0], subtensor=subtensor,
                  metagraph=metagraph, dendrite=Dendrite(wallet=wallets[0]))
    try:
        for _ in range(rounds):
            rec = v.loop.run_until_complete(v.run_round())
            print(f"round difficulty {rec['difficulty']}: "
                  + ", ".join(f"{names[int(u)]}={s:.3f}" for u, s in rec["scores"].items())
                  + f"  duplicate groups: {[[names[u] for u in g] for g in rec['duplicate_groups']]}")
        v.maybe_set_weights()
        w = subtensor.weights_set[-1]["weights"]
        print("weights the validator would set:", {names[i]: round(x, 3) for i, x in enumerate(w)})
        assert w[1] > w[2] > w[3], "learned should beat rules, rules should beat lazy"
        assert w[4] < w[3] + 1e-9 or w[4] < 0.01, "copycat should earn nothing"
        print("OFFLINE NETWORK TEST PASSED")
    finally:
        v.loop.run_until_complete(v.dendrite.aclose_session())
        for a in axons.values():
            a.stop()


if __name__ == "__main__":
    main()
