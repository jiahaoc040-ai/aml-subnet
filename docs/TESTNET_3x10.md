# Testnet run: 3 validators, 10 miners (NetUID 741)

2026-12-23 22:51:13 to 2026-12-24 08:50:38 (UTC+8), current scoring. All nodes were run by us on one computer; validators drew separate secret graphs and shared nothing.

- Rounds scored: 3,147 (1049, 1048, 1050)
- Answers requested: 31,470; missing: 26 (0.08%)
- Weights set on chain: 88 times
- Agreement after round 80: median cosine similarity between validators' weights 1.000; all pairs above 0.9 in 97.3% of rounds; lowest 0.75

| Miner | What it does | Mean AP | Mean weight after round 80 (validator 1 / 2 / 3) | Highest weight after round 80 |
|---|---|---|---|---|
| strong | 3× training data | 0.231 | 0.973 / 0.980 / 0.966 | 1.000 |
| honest | reference model | 0.214 | 0.010 / 0.009 / 0.015 | 0.457 |
| honest_b | same method, other training data | 0.214 | 0.012 / 0.004 / 0.008 | 0.267 |
| honest_c | same method, other training data | 0.209 | 0.003 / 0.006 / 0.011 | 0.381 |
| copycat | exact copy of honest | 0.214 | 0.001 / 0.002 / 0.001 | 0.122 |
| sybil | copy of honest with noise | 0.192 | 0.000 / 0.000 / 0.000 | 0.061 |
| volume | ranks by total amount | 0.018 | 0.000 / 0.000 / 0.000 | 0.000 |
| degree | ranks by number of transfers | 0.018 | 0.000 / 0.000 / 0.000 | 0.000 |
| all_same | same score for all | 0.018 | 0.000 / 0.000 / 0.000 | 0.000 |
| random | random scores | 0.020 | 0.000 / 0.000 / 0.000 | 0.000 |
