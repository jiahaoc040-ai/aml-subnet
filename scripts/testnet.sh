#!/usr/bin/env bash
# Deploy to Bittensor testnet and start the nodes.
#   bash scripts/testnet.sh          # first time: creates the subnet (asks owner coldkey password)
#   bash scripts/testnet.sh --nodes  # subnet exists already: only (re)start the nodes
#   bash scripts/testnet.sh --grow   # once: grow to 3 validators + 10 miners, then start them
# Stop with: bash scripts/testnet_stop.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs

if [ "$1" = "--grow" ]; then
  python scripts/testnet_setup.py --netuid "$(cat logs/testnet_netuid.txt)" --full
elif [ "$1" != "--nodes" ]; then
  if [ -f logs/testnet_netuid.txt ]; then
    python scripts/testnet_setup.py --netuid "$(cat logs/testnet_netuid.txt)" 2>&1 | tee logs/testnet_setup.log
  else
    python scripts/testnet_setup.py 2>&1 | tee logs/testnet_setup.log
  fi
fi
NETUID=$(cat logs/testnet_netuid.txt)
SIZE=small; [ -f logs/testnet_full ] && SIZE=full
bash scripts/run_nodes.sh owner test "$NETUID" aml_ testnet_ "$SIZE"
echo "Stop with: bash scripts/testnet_stop.sh"
