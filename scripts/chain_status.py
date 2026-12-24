"""What the chain itself says about the subnet (read-only, no password).

    python scripts/chain_status.py --netuid 741 --network test

Incentive = share of miner rewards the chain pays. It changes only when the
chain closes an epoch, so it lags behind the validators' latest weights.
"""

import argparse
import os

from bittensor import Subtensor

ap = argparse.ArgumentParser()
ap.add_argument("--netuid", type=int, required=True)
ap.add_argument("--network", default="test")
ap.add_argument("--wallet", default="owner")
a = ap.parse_args()

names = {}
folder = os.path.expanduser(f"~/.bittensor/wallets/{a.wallet}/hotkeys")
if os.path.isdir(folder):
    from bittensor_wallet import Wallet
    for h in sorted(os.listdir(folder)):
        if h.startswith("aml_") and not h.endswith("pub.txt"):
            try:
                names[Wallet(name=a.wallet, hotkey=h).hotkey.ss58_address] = h.removeprefix("aml_")
            except Exception:
                pass

st = Subtensor(network=a.network)
m = st.metagraph(a.netuid)
w = {int(u): {int(t): x for t, x in row} for u, row in st.weights(a.netuid)}
w = {u: {t: x / max(sum(row.values()), 1) for t, x in row.items()} for u, row in w.items() if row}
print(f"netuid {a.netuid}  block {int(m.block)}  blocks since the last epoch: {st.blocks_since_last_step(a.netuid)} of {st.tempo(a.netuid)}")
print(f"{'uid':>3}  {'name':<12}{'stake':>10}  {'validator':<10}{'incentive':>9}  weight from " + "  ".join(f"uid{u:<3}" for u in w))
for u in range(len(m.hotkeys)):
    print(f"{u:>3}  {names.get(m.hotkeys[u], m.hotkeys[u][:8]):<12}{float(m.S[u]):>10.1f}  "
          f"{'yes' if bool(m.validator_permit[u]) else '-':<10}{float(m.I[u]):>9.3f}              "
          + "  ".join(f"{row.get(u, 0):<6.3f}" for row in w.values()))
