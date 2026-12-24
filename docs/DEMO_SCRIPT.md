# Demo video script (about 3.5 minutes)

Record the screen at 1080p. Narration in English, short sentences.

| # | Time | On screen | Say |
|---|---|---|---|
| 1 | 0:00–0:20 | Title card, then a headline about the 2024 Bittensor theft being laundered through NFTs | "Laundering keeps changing shape. Detectors age. This subnet turns AML detection into an open competition that rewards only real skill." |
| 2 | 0:20–0:50 | `aml/generator.py` parameter table, then a small rendered graph | "Every round the validator builds a new 30-day economy: payroll, shops, rent, refunds. It hides three laundering patterns inside real accounts, and adds a harmless look-alike for each one." |
| 3 | 0:50–1:20 | README "Incentive design" box | "Miners rank accounts. A miner only earns what it scores above four public shortcuts: total amount, transfer count, PageRank and fan-in. A copy adds nothing new, so it earns nothing." |
| 4 | 1:20–2:10 | Terminal: `bash scripts/localnet.sh`, then `tail -f logs/validator.log` showing a round | "Here it is on chain: one validator, four miners. An honest model, a copy of it on another hotkey, a volume ranker, and a miner that reports everyone." |
| 5 | 2:10–2:40 | `docs/localnet_weights.png` | "Over every round on chain: the honest model is paid. Its copy and the two cheaters stay at zero." |
| 6 | 2:40–3:00 | `docs/arena.png` and `pytest` output with the leak-audit line | "Offline, the same holds against random answers. And a leak audit checks the generator: our first version failed it at AUC 0.99. We fixed it; it now passes at 0.585." |
| 7 | 3:00–3:20 | Testnet: `btcli subnets list --network test` with the NetUID highlighted | "Deployed on Bittensor testnet as NetUID 741." |
| 8 | 3:20–3:35 | Go-to-market table | "First customers: exchanges and payment start-ups that need ranked alerts on public-chain data. Scores support investigators; they are not accusations." |

## Before recording

- `docs/localnet_weights.png` still shows the earlier scoring (copy splits the reward). Regenerate it before recording.
- Run `bash scripts/localnet.sh` at least 15 minutes ahead so the log has enough rounds.
- Regenerate the chart: `python scripts/plot_validator_log.py logs/validator.log`
  and copy `logs/onchain_weights.png` to `docs/localnet_weights.png`.
- Testnet NetUID: 741.
