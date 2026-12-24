#!/usr/bin/env bash
# Stops the testnet miners and validator (the subnet itself stays on testnet).
pkill -f "wallet.name owner --wallet.hotkey aml_" 2>/dev/null || true
echo "stopped"
