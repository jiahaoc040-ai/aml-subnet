#!/usr/bin/env bash
# One command for the local demo:
#   bash scripts/localnet.sh
# Starts the local chain (in the background), sets up a fresh subnet,
# then runs 1 validator + 4 miners in the background:
#   honest    reference model
#   copycat   the same model on a second hotkey (should share one reward)
#   volume    ranks by total amount (should get 0)
#   all_same  reports everyone as suspicious (should get 0)
# Logs go to logs/. Stop everything with: bash scripts/localnet_stop.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs

echo "== stopping old miners / validator =="
pkill -f "miner.py --wallet.name aml_local" 2>/dev/null || true
pkill -f "validator.py --wallet.name aml_local" 2>/dev/null || true

echo "== starting the local chain =="
if ! docker info >/dev/null 2>&1; then
  open -a Docker
  echo "waiting for Docker Desktop ..."
  until docker info >/dev/null 2>&1; do sleep 2; done
fi
if docker ps -a --format '{{.Names}}' | grep -qx local_chain; then
  docker restart local_chain >/dev/null
else
  docker run -d --name local_chain -p 9944:9944 -p 9945:9945 \
    ghcr.io/raofoundation/subtensor-localnet:testnet >/dev/null
fi
sleep 8

rm -f logs/netuid.txt
echo "== setting up subnet =="
python scripts/localnet_setup.py 2>&1 | tee logs/setup.log
NETUID=$(cat logs/netuid.txt)

bash scripts/run_nodes.sh aml_local local "$NETUID" "" ""
echo "Stop everything with:"
echo "  bash scripts/localnet_stop.sh"
