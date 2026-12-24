"""Set up a fresh local chain for the demo, with no prompts.

Called by scripts/localnet.sh. Uses the well-known //Alice dev key (local
chain only, it holds test TAO and its seed is public) in a separate wallet
called aml_local, so your own wallets are not touched.

Creates a subnet, registers one validator and four miners, starts the
subnet, stakes the validator, and writes the netuid to logs/netuid.txt.
"""

import os
import sys
import time

from bittensor import Subtensor
from bittensor.utils.balance import Balance
from bittensor_wallet import Wallet

WALLET = "aml_local"
HOTKEYS = ["validator", "honest", "copycat", "volume", "all_same"]
ENDPOINT = "ws://127.0.0.1:9944"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def connect(timeout=180):
    start = time.time()
    while True:
        try:
            st = Subtensor(network=ENDPOINT)
            st.get_current_block()
            return st
        except Exception as e:  # chain still booting
            if time.time() - start > timeout:
                sys.exit(f"Could not reach the local chain at {ENDPOINT}: {e}")
            print("  waiting for the local chain ...", flush=True)
            time.sleep(3)


def ok(resp, what):
    if not resp.success:
        sys.exit(f"FAILED: {what}: {resp.message}")
    print(f"  ok: {what}", flush=True)


def retry(fn, what, tries=20, wait=3):
    last = None
    for _ in range(tries):
        resp = fn()
        if resp.success:
            print(f"  ok: {what}", flush=True)
            return resp
        last = resp.message
        time.sleep(wait)
    sys.exit(f"FAILED: {what}: {last}")


def main():
    print("1/5 connecting to the local chain", flush=True)
    st = connect()

    print("2/5 preparing wallet aml_local (//Alice dev key, local only)", flush=True)
    owner = Wallet(name=WALLET, hotkey="default")
    owner.create_coldkey_from_uri("//Alice", use_password=False, overwrite=True, suppress=True)
    owner.create_hotkey_from_uri("//Alice", use_password=False, overwrite=True, suppress=True)
    wallets = {}
    for hk in HOTKEYS:
        w = Wallet(name=WALLET, hotkey=hk)
        if not os.path.exists(os.path.expanduser(f"~/.bittensor/wallets/{WALLET}/hotkeys/{hk}")):
            w.create_new_hotkey(n_words=12, use_password=False, overwrite=False, suppress=True)
        wallets[hk] = w
    print(f"  balance: {st.get_balance(owner.coldkeypub.ss58_address)}", flush=True)

    print("3/5 creating the subnet", flush=True)
    before = set(int(x) for x in st.get_all_subnets_netuid())
    ok(st.register_subnet(owner), "register subnet")
    after = set(int(x) for x in st.get_all_subnets_netuid())
    new = sorted(after - before)
    if not new:
        sys.exit("FAILED: subnet was not created")
    netuid = new[-1]
    print(f"  netuid = {netuid}", flush=True)

    print("4/5 registering validator and miners", flush=True)
    for hk, w in wallets.items():
        if not st.is_hotkey_registered(w.hotkey.ss58_address, netuid):
            ok(st.burned_register(w, netuid), f"register {hk}")

    print("5/5 starting the subnet and staking the validator", flush=True)
    retry(lambda: st.start_call(owner, netuid, wait_for_finalization=False), "start subnet")
    ok(st.add_stake(owner, netuid, wallets["validator"].hotkey.ss58_address, Balance.from_tao(100),
                    safe_staking=False), "stake 100 TAO on validator")

    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "netuid.txt"), "w") as f:
        f.write(str(netuid))
    print(f"done: netuid {netuid}", flush=True)


if __name__ == "__main__":
    main()
