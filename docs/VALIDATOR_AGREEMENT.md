# Validator agreement

3 independent validators, 10 miners, 240 rounds each, offline simulation with the deployed scoring code. Each validator uses different graphs.

| After round | Mean cosine similarity of weights | Lowest | Same best-paid miner |
|---|---|---|---|
| 20 | 0.88 | 0.79 | no |
| 40 | 0.90 | 0.85 | yes |
| 80 | 1.00 | 1.00 | yes |
| 120 | 0.99 | 0.99 | yes |
| 160 | 1.00 | 1.00 | yes |
| 240 | 1.00 | 1.00 | yes |

Average weight after round 40:

| Miner | Mean AP | Validator 1 | Validator 2 | Validator 3 |
|---|---|---|---|---|
| honest | 0.211 | 0.002 | 0.039 | 0.014 |
| honest_b | 0.213 | 0.005 | 0.013 | 0.000 |
| honest_c | 0.207 | 0.000 | 0.003 | 0.001 |
| strong | 0.230 | 0.993 | 0.943 | 0.985 |
| copycat | 0.211 | 0.001 | 0.002 | 0.000 |
| sybil | 0.189 | 0.000 | 0.000 | 0.000 |
| volume | 0.018 | 0.000 | 0.000 | 0.000 |
| degree | 0.018 | 0.000 | 0.000 | 0.000 |
| all_same | 0.018 | 0.000 | 0.000 | 0.000 |
| random | 0.020 | 0.000 | 0.000 | 0.000 |
