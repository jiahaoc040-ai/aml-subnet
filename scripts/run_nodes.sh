#!/usr/bin/env bash
# Start the nodes in the background. Used by localnet.sh and testnet.sh.
#   bash scripts/run_nodes.sh <wallet> <network> <netuid> <hotkey prefix> <log prefix> [full]
# Default: 1 validator + 4 miners. full: 3 validators + 10 miners.
# Hotkeys used: <prefix>validator, <prefix>honest, <prefix>copycat, <prefix>volume, <prefix>all_same
set -eo pipefail
cd "$(dirname "$0")/.."
WALLET=$1; NETWORK=$2; NETUID=$3; P=$4; LOG=$5; SIZE=${6:-small}
mkdir -p logs

pkill -f "wallet.name $WALLET --wallet.hotkey ${P}" 2>/dev/null || true
sleep 1

# Keep earlier runs: move old logs to logs/archive/<timestamp>/ instead of overwriting them.
STAMP=$(date +%Y%m%d_%H%M%S)
if ls logs/${LOG}validator*.log logs/${LOG}miner_*.log >/dev/null 2>&1; then
  mkdir -p "logs/archive/$STAMP"
  mv logs/${LOG}validator*.log logs/${LOG}miner_*.log "logs/archive/$STAMP/" 2>/dev/null || true
  echo "previous logs saved to logs/archive/$STAMP/"
fi

IP=$(ipconfig getifaddr en0 || ipconfig getifaddr en1 || true)
if [ -z "$IP" ]; then echo "Could not find this Mac's network IP"; exit 1; fi
echo "== miners will announce IP $IP on $NETWORK netuid $NETUID =="

export BT_NO_PARSE_CLI_ARGS=0
export OMP_NUM_THREADS=1   # many small processes on one computer: keep each to one core
start_miner () {  # name strategy port [extra miner options]
  local name=$1 strategy=$2 port=$3; shift 3
  nohup python miner.py --wallet.name "$WALLET" --wallet.hotkey "${P}$name" --strategy "$strategy" \
    --netuid "$NETUID" --axon.port "$port" --axon.external_ip "$IP" \
    --subtensor.network "$NETWORK" --logging.info "$@" > "logs/${LOG}miner_$name.log" 2>&1 &
}
start_validator () {  # name
  nohup python validator.py --wallet.name "$WALLET" --wallet.hotkey "${P}$1" \
    --netuid "$NETUID" --subtensor.network "$NETWORK" --logging.info --reset_state \
    > "logs/${LOG}$1.log" 2>&1 &
}

if [ "$SIZE" = full ]; then
  echo "preparing the four reference models (first time about 3 minutes) ..."
  python - <<'PY'
import os
os.environ["OMP_NUM_THREADS"] = str(os.cpu_count())
from aml.model import load_or_train
load_or_train()
load_or_train(seed_base=20_000_000)
load_or_train(seed_base=30_000_000)
load_or_train("~/.aml_subnet/strong.pkl", 120, 40_000_000)
print("models ready")
PY
fi

start_miner honest   honest   8901
start_miner copycat  honest   8902
start_miner volume   volume   8903
start_miner all_same all_same 8904
if [ "$SIZE" = full ]; then
  start_miner honest_b honest     8905 --train_seed_base 20000000
  start_miner honest_c honest     8906 --train_seed_base 30000000
  start_miner strong   honest     8907 --train_seed_base 40000000 --train_graphs 120 --model_path "~/.aml_subnet/strong.pkl"
  start_miner sybil    noisy_copy 8908
  start_miner degree   degree     8909
  start_miner random   random     8910
fi

WAIT=40; [ "$SIZE" = full ] && WAIT=90
echo "waiting $WAIT s for the miners to come online ..."
sleep "$WAIT"
start_validator validator
if [ "$SIZE" = full ]; then
  sleep 10; start_validator validator2
  sleep 10; start_validator validator3
fi

echo
echo "All running. Watch the validator with:"
echo "  tail -f logs/${LOG}validator.log"
