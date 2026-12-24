#!/usr/bin/env bash
# Stops the demo miners, validator and the local chain.
pkill -f "miner.py --wallet.name aml_local" 2>/dev/null || true
pkill -f "validator.py --wallet.name aml_local" 2>/dev/null || true
docker stop local_chain >/dev/null 2>&1 || true
echo "stopped"
