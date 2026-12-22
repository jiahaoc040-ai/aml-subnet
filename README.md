# AML Graph Subnet

A Bittensor subnet where miners compete to detect money laundering in transaction graphs.
Built for the 2026 Bittensor Global Hackathon, Track 1 (Build a Subnet). Bittensor testnet NetUID: **741**.

Every round the validator generates a fresh synthetic 30-day transaction graph with hidden laundering schemes. Miners return a suspicion score per account. The validator scores each answer with average precision (area under the precision-recall curve), keeps a moving average per miner, and sets weights once per tempo.

## Why Bittensor
Banks and AML (anti-money-laundering) vendors cannot share labelled transaction data, so detection models are hard to benchmark and slow to improve. A subnet turns detection into an open, continuously refreshed competition: anyone can train a detector, and validators reward the ones that find laundering, without any real customer data leaving an institution.

## Files
| File | Purpose |
|---|---|
| `protocol.py` | `AMLDetection` synapse sent from validator to miner |
| `generator.py` | Synthetic graph generator with hidden laundering patterns; per-round randomised settings |
| `scoring.py` | Average precision, and detection of duplicate (copied) answers |
| `features.py` | Per-account features (amounts, counts, pass-through, near-threshold deposits, loops, neighbours) |
| `learned_miner_logic.py` | Reference learned detector (gradient-boosted trees); `python learned_miner_logic.py train 160` retrains |
| `baseline_miner_logic.py` | Rule-based detector |
| `model.joblib` | Trained reference model (160 rounds, 160,000 accounts) |
| `miner.py` / `validator.py` | On-chain miner and validator |
| `benchmark.py` | Compares detectors with lazy strategies, including on unseen generator settings |
| `offline_network_test.py` | Runs the real validator against 4 miners over HTTP with a fake chain (incl. a copycat) |
| `local_round_demo.py` | Minimal single-round demo |

## The generator
- ~1,000 accounts, ~10,000 transfers over 30 days; 3–5% of accounts are illicit; difficulty 0–1.
- Honest traffic: salaries, shopping, peer-to-peer, big business payments, honest payment agents (money in and quickly out), and decoys that look like laundering.
- Laundering patterns: fan-in/fan-out, cycles, smurfing (deposits just under the 10,000 reporting threshold), layering chains with peel-offs.
- New seed, new account ids and new transfer order every round; the same seed reproduces the same graph exactly.
- **Domain randomisation:** shopping rate, share of big honest movers and payment agents, decoy count, money scale of schemes, hop speeds, smurfing lower bound and camouflage are drawn from ranges every round.
- **Private validator ranges:** `--knob_ranges private.json` lets a validator use ranges miners never see.

## Results (benchmark.py, 20 rounds per setting, test seeds never used in training)
Mean average precision (standard deviation over rounds). "Unseen settings" = every generator range moved outside the public ranges.

| Setting | Difficulty | Learned | Rule-based | Flag all | Random | Biggest amount | Most transfers |
|---|---|---|---|---|---|---|---|
| Public | 0.2 | 0.620 (0.125) | 0.152 | 0.026 | 0.055 | 0.097 | 0.083 |
| Public | 0.5 | 0.624 (0.173) | 0.121 | 0.019 | 0.043 | 0.073 | 0.070 |
| Public | 0.8 | 0.555 (0.171) | 0.117 | 0.015 | 0.036 | 0.058 | 0.061 |
| Unseen | 0.2 | 0.520 (0.124) | 0.124 | 0.027 | 0.056 | 0.092 | 0.083 |
| Unseen | 0.5 | 0.436 (0.145) | 0.112 | 0.023 | 0.052 | 0.082 | 0.077 |
| Unseen | 0.8 | 0.422 (0.156) | 0.086 | 0.016 | 0.042 | 0.060 | 0.068 |

`offline_network_test.py` (6 rounds, alpha 0.3), 3 runs: weights learned 0.805–0.825, rule-based 0.150–0.175, flag-all 0.019–0.037, copycat 0 (caught every time).

Timing on 4 CPU cores: 1,000 accounts generate in ≤0.5 s and the learned detector runs in ≤0.3 s; the timeout is 30 s.

## Anti-gaming
| Attack | Defence | Evidence |
|---|---|---|
| Flag everyone, random scores, pick biggest accounts | Average precision; ties broken against the miner | All ≤ 0.10 above |
| Memorise answers | New graph, ids and system randomness every round | — |
| Memorise the generator's constants | Per-round randomised settings; private validator ranges | Learned miner keeps 0.42–0.52 on unseen settings |
| Relay another miner's answer, or one model on many hotkeys | Top-100 flagged-account overlap (Jaccard) ≥ 0.85 = same answer; only the fastest responder keeps the score (a relay is always slower) | Independently trained models overlap 0.52–0.63; relay + small noise 0.89–0.96; copycat weight 0 in the network test |
| Add noise to evade the overlap check | Noise large enough to get under 0.85 also lowers the score | Noise sd 0.1: average precision 0.63 → 0.49 |
| Validators copying weights | `set_weights` in SDK 10.5.0 switches to commit-reveal when the subnet enables it | Enable `commit_reveal` on the subnet |

## Run on testnet
    pip install -r requirements.txt
    BT_NO_PARSE_CLI_ARGS=0 python miner.py --wallet.name miner --wallet.hotkey default --netuid 741 --subtensor.network test --axon.port 8901 --detector learned --logging.info
    BT_NO_PARSE_CLI_ARGS=0 python validator.py --wallet.name validator --wallet.hotkey default --netuid 741 --subtensor.network test --logging.info

- `BT_NO_PARSE_CLI_ARGS=0` is required: by default SDK 10.5.0 ignores command-line arguments (`bittensor/core/settings.py`), which leaves netuid empty and the network on finney.
- The miner's axon port must be reachable from outside; add `--axon.external_ip <public IP>` if needed.
- In production add `--blacklist.force_validator_permit` to the miner so only permitted validators can query it.
- The validator logs every round (scores, moving averages, duplicate groups) to `rounds.jsonl` in its logging directory.

Offline checks (no chain needed):

    python benchmark.py 20
    python offline_network_test.py

## Known limits and roadmap
- **Synthetic data ceiling:** miners learn this generator's version of laundering. Randomised and private settings stop them memorising constants, but real value needs evidence on real data. Next: validators mix in re-anonymised subgraphs from external labelled datasets (e.g. IBM AMLworld, Elliptic), and partner institutions provide private test sets.
- **Per-round noise:** a round has only 30–50 illicit accounts (sd 0.12–0.17); the moving average (alpha 0.1, ~20 rounds) smooths it, and miners of near-equal skill may swap ranks.
- **Converging strong miners:** if all miners approach perfect scores their top-100 lists will grow similar; the 0.85 overlap threshold needs monitoring.

## Go-to-market (short)
- **Customers:** AML vendors and bank compliance teams that need benchmarked, continuously improving detection models without sharing customer data.
- **Product:** API access to the top-ranked detectors, plus a private evaluation service where an institution submits its own labelled test set for validators to score miners on.
- **Path to mainnet:** external-data rounds on testnet → pilot with one compliance partner → mainnet registration.

## License
MIT, see `LICENSE`.
