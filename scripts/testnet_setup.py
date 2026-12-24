"""Deploy the subnet on Bittensor testnet.

    python scripts/testnet_setup.py --check     # read-only: balance and costs, no password, no transactions
    python scripts/testnet_setup.py             # create subnet, register, start, stake (asks the coldkey password)
    python scripts/testnet_setup.py --netuid N  # subnet already created: only register / start / stake
    python scripts/testnet_setup.py --netuid N --full   # grow to 3 validators + 10 miners

Uses your `owner` wallet (coldkey pays for everything). Creates five
password-less hotkeys under it for the nodes: aml_validator, aml_honest,
aml_copycat, aml_volume, aml_all_same. Writes the netuid to logs/testnet_netuid.txt.
"""

import argparse
import getpass
import os
import sys
import time

from bittensor import Subtensor
from bittensor.utils.balance import Balance
from bittensor_wallet import Wallet

HOTKEYS = ["aml_validator", "aml_honest", "aml_copycat", "aml_volume", "aml_all_same"]
FULL = HOTKEYS + ["aml_validator2", "aml_validator3", "aml_honest_b", "aml_honest_c", "aml_strong",
                  "aml_sybil", "aml_degree", "aml_random"]
VALIDATORS = ["aml_validator", "aml_validator2", "aml_validator3"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOCK_SECONDS = 12


def ok(resp, what, fatal=True):
    if resp.success:
        print(f"  ok: {what}", flush=True)
        return True
    print(f"  FAILED: {what}: {resp.message}", flush=True)
    if fatal:
        sys.exit(1)
    return False


def unlock(wallet):
    """Ask for the coldkey password once. It is kept only in this process's memory, so the
    wallets opened later for each hotkey do not ask again."""
    if not wallet.coldkey_file.is_encrypted():
        return
    for attempt in range(3):
        wallet.coldkey_file.save_password_to_env(getpass.getpass("owner coldkey password (typing is invisible): "))
        try:
            wallet.unlock_coldkey()
            return
        except Exception:
            print("  wrong password", flush=True)
    sys.exit("Three wrong passwords. Nothing was changed; run the command again.")


def share_stake(st, owner, netuid):
    """Split the first validator's stake evenly over all three, so no single validator decides alone.
    Moves stake inside the same subnet and coldkey: costs only the transaction fee."""
    addr = owner.coldkeypub.ss58_address
    hk = {v: Wallet(name=owner.name, hotkey=v).hotkey.ss58_address for v in VALIDATORS}
    have = {v: float(st.get_stake(addr, hk[v], netuid).tao) for v in VALIDATORS}
    print("validator stake before: " + ", ".join(f"{v} {x:.2f}" for v, x in have.items()), flush=True)
    target = sum(have.values()) / len(VALIDATORS)
    for v in VALIDATORS[1:]:
        missing = target - have[v]
        if missing <= 0.05 * target:
            print(f"  {v}: already has its share")
            continue
        amount = Balance.from_tao(missing).set_unit(netuid)
        for attempt in range(10):
            resp = st.move_stake(owner, netuid, hk[VALIDATORS[0]], netuid, hk[v], amount)
            if resp.success:
                break
            if not any(k in str(resp.message) for k in ("Custom error: 6", "RateLimit")):
                break
            print(f"  move stake to {v}: rate limited, retrying in 30 s", flush=True)
            time.sleep(30)
        ok(resp, f"move {missing:.2f} stake to {v}", fatal=False)
    print("validator stake after:  " + ", ".join(
        f"{v} {float(st.get_stake(addr, hk[v], netuid).tao):.2f}" for v in VALIDATORS), flush=True)


def rate_limit_info(st):
    """Best effort: blocks left in the chain-wide subnet registration window."""
    try:
        limit = int(st.substrate.query("SubtensorModule", "NetworkRateLimit").value)
        last = int(st.substrate.query("SubtensorModule", "NetworkLastRegistered").value)
        left = last + limit - st.get_current_block()
        if left > 0:
            return f"about {left} blocks, {left * BLOCK_SECONDS / 60:.0f} min left"
        return "window should be open now"
    except Exception:
        return "remaining time unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wallet", default="owner")
    ap.add_argument("--check", action="store_true", help="read-only cost check")
    ap.add_argument("--netuid", type=int, default=None, help="use an existing subnet")
    ap.add_argument("--stake", type=float, default=None, help="TAO to stake on the validator")
    ap.add_argument("--retry", type=int, default=120, help="seconds between subnet-creation retries")
    ap.add_argument("--max-wait", type=float, default=720, help="minutes to keep retrying")
    ap.add_argument("--full", action="store_true", help="3 validators and 10 miners (needs --netuid)")
    a = ap.parse_args()
    if a.full and a.netuid is None:
        sys.exit("--full grows an existing subnet: give --netuid")
    hotkeys = FULL if a.full else HOTKEYS

    st = Subtensor(network="test")
    owner = Wallet(name=a.wallet, hotkey="default")
    addr = owner.coldkeypub.ss58_address
    bal = st.get_balance(addr)
    burn = st.get_subnet_burn_cost()
    try:
        delay = int(st.get_start_call_delay())
    except Exception:
        delay = 0
    print(f"wallet {a.wallet}: {addr}")
    print(f"  balance:                 {bal}")
    print(f"  subnet creation cost:    {burn}")
    print(f"  start-call delay:        {delay} blocks (about {delay * BLOCK_SECONDS / 3600:.1f} h)")
    if a.netuid is not None:
        print(f"  registration on netuid {a.netuid}: {st.recycle(a.netuid)} per neuron")
    need = (burn.tao if burn else 0) + 2.0
    if a.check:
        verdict = "enough" if a.netuid is not None or bal.tao >= need else f"NOT enough (need about {need:.2f})"
        print(f"  -> {verdict}")
        return

    netuid = a.netuid
    if netuid is None:
        if bal.tao < need:
            sys.exit(f"Balance {bal} is below about {need:.2f} TAO needed. Stopping before spending anything.")
        unlock(owner)
        before = set(int(x) for x in st.get_all_subnets_netuid())
        print("creating subnet; retries automatically while the chain rate limit is active", flush=True)
        start = time.time()
        while True:
            resp = st.register_subnet(owner)
            if resp.success:
                print("  ok: register subnet", flush=True)
                break
            msg = str(resp.message)
            if "Custom error: 6" not in msg and "RateLimit" not in msg:
                sys.exit(f"FAILED: register subnet: {msg}")
            waited = (time.time() - start) / 60
            if waited > a.max_wait:
                sys.exit(f"Still rate limited after {waited:.0f} min. Run the same command again later.")
            print(f"  rate limited ({rate_limit_info(st)}); retrying in {a.retry} s "
                  f"[waited {waited:.0f} min, Ctrl+C to stop]", flush=True)
            time.sleep(a.retry)
        new = sorted(set(int(x) for x in st.get_all_subnets_netuid()) - before)
        if not new:
            sys.exit("FAILED: subnet was not created")
        netuid = new[-1]
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "testnet_netuid.txt"), "w") as f:
        f.write(str(netuid))
    print(f"  netuid = {netuid}  (saved to logs/testnet_netuid.txt)", flush=True)

    print(f"registering nodes ({st.recycle(netuid)} each)", flush=True)
    if a.netuid is not None:
        unlock(owner)
    for hk in hotkeys:
        w = Wallet(name=a.wallet, hotkey=hk)
        if not os.path.exists(os.path.expanduser(f"~/.bittensor/wallets/{a.wallet}/hotkeys/{hk}")):
            w.create_new_hotkey(n_words=12, use_password=False, overwrite=False, suppress=True)
        if st.is_hotkey_registered(w.hotkey.ss58_address, netuid):
            print(f"  already registered: {hk}")
            continue
        for attempt in range(30):
            resp = st.burned_register(w, netuid)
            if resp.success or st.is_hotkey_registered(w.hotkey.ss58_address, netuid):
                print(f"  ok: register {hk}", flush=True)
                break
            msg = str(resp.message)
            if not any(k in msg for k in ("Custom error: 6", "RateLimit", "TooManyRegistrations")):
                sys.exit(f"FAILED: register {hk}: {msg}")
            print(f"  register {hk}: rate limited, retrying in 60 s", flush=True)
            time.sleep(60)
        else:
            sys.exit(f"FAILED: register {hk}: still rate limited after 30 tries; run the command again later")

    print("starting the subnet", flush=True)
    if not st.is_subnet_active(netuid):
        if not ok(st.start_call(owner, netuid), "start subnet", fatal=False):
            print(f"  The subnet can be started {delay} blocks after creation. Nodes still run and set weights;")
            print(f"  emissions begin after: python scripts/testnet_setup.py --netuid {netuid}")
    else:
        print("  already active")

    if a.full:
        share_stake(st, owner, netuid)
        with open(os.path.join(ROOT, "logs", "testnet_full"), "w") as f:
            f.write("3 validators, 10 miners\n")
        print(f"done. netuid {netuid}. balance left: {st.get_balance(addr)}")
        return

    left = st.get_balance(addr).tao
    amount = a.stake if a.stake is not None else max(0.0, min(5.0, left - 1.0))
    if amount > 0:
        v = Wallet(name=a.wallet, hotkey="aml_validator")
        ok(st.add_stake(owner, netuid, v.hotkey.ss58_address, Balance.from_tao(amount), safe_staking=False),
           f"stake {amount:.2f} TAO on aml_validator", fatal=False)
    print(f"done. netuid {netuid}. balance left: {st.get_balance(addr)}")


if __name__ == "__main__":
    main()
