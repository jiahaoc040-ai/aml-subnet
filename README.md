# AML Transaction-Graph Subnet

A Bittensor subnet where miners rank accounts in a transaction graph by how
likely they are to be laundering money. Validators generate a fresh synthetic
graph every round, keep the labels private, and pay miners only for the
part of their skill that beats simple, public heuristics.

Built on [latent-to/subnet-template](https://github.com/latent-to/subnet-template)
(Bittensor SDK 10.x).

## How a round works

1. The validator draws an unpredictable seed and generates a graph
   (2,000–8,000 accounts, 30 days, about 60k–120k transfers).
2. It sends the graph to every serving miner (`protocol.AMLGraph`,
   compressed numpy arrays, about 1–1.5 MB).
3. Each miner returns one suspicion score per account. Only the ranking matters.
4. The validator scores each answer against the hidden labels, works out what each
   miner adds to the combined answer, and sets weights on chain.

## Incentive design

```
bar      = max(AP of 4 public baselines) + 0.5 × prevalence
level    = EMA_hotkey(AP(miner) − bar)               # decides the order in which miners are considered
admitted = improves the combined AP of the admitted miners ahead of it by > 0.002 (EMA)
reward   = EMA_hotkey(Shapley value among admitted miners), alpha = 0.1
weight   = reward ** 3, normalised
```

- **AP** is `sklearn.metrics.average_precision_score`. Tied scores count as one
  threshold, so reporting every account as suspicious scores exactly the
  prevalence (about 1–3%), which is also what a random ranking scores.
- **Public baselines**, computed by the validator without labels: total amount,
  number of transfers, amount-weighted PageRank, number of distinct senders.
  A miner that only reproduces one of these earns nothing.
- **Noise margin** of half the prevalence stops random answers collecting weight
  when they beat the baselines by luck.
- **Paid for contribution, not for the score alone**: a copy, exact or disguised with
  noise, adds nothing to an answer that already contains its source, so it is not
  admitted and earns nothing. Being copied does not hurt the original.
- **Shapley value** splits the reward among admitted miners by the average improvement
  each brings over every joining order, so equally good miners earn about the same
  whoever registered first. The cube then favours better models.
- **A challenger must lead by 0.01 AP** to pass a miner ahead of it, so copies cannot
  take their source's place by luck. New hotkeys start with no history.
- **Per-miner shuffled ids**: every miner receives its own copy of the graph
  with permuted account ids; answers are mapped back before scoring. This stops
  naive answer pasting only: amounts and timestamps are identical, so a determined
  attacker can re-match accounts. The real defence against copying is paying
  for contribution, above.
- **Committed seeds**: each epoch's secret is put on chain with a timelocked
  commitment before its rounds run; rounds derive their seeds from it. The
  commitment also carries a hash of `aml/generator.py`, so the question rules
  cannot change silently. After the reveal block (100 blocks, about 20 min)
  anyone can regenerate the graphs and check the labels (`scripts/verify_rounds.py`).
  Rounds stop about 90 s before a secret becomes public, because from then on
  anyone could compute the answers. The chain keeps one pending commitment per
  hotkey, so the next epoch is committed only once the previous secret is visible
  on chain; this leaves a pause of a few minutes per epoch. A restarted validator
  resumes its saved epoch.
- **EMA keyed by hotkey**, not UID, because UIDs get recycled.

### Attacks and what stops them

| Attack | What happens |
|---|---|
| Report every account as suspicious | AP = prevalence, below the bar → 0 |
| Rank by volume, degree, PageRank or fan-in | That *is* a baseline → gain 0 |
| Random scores | Below bar + noise margin → 0 |
| Copy another miner | Shuffled ids stop plain pasting; a re-matched copy adds nothing → 0 |
| Run one model on many hotkeys (exact or noisy copies) | 19 extra hotkeys: 0.96–1.09× the reward of one on average, 1.23× in the worst case tested |
| Run several separately trained models | Pays more (2 models 1.46×, 3 models 1.99× on average): each does add something. Known limit |
| Look up answers after the seed is revealed | Rounds stop about 90 s before the secret becomes public |
| Validator changes labels after seeing answers | Seeds committed on chain before each epoch; verifiable after reveal |
| Memorise the open-source generator | Parameters re-drawn every round; no per-edge fingerprint (leak audit below) |
| Time out or send garbage | 0 for the round |

`scripts/arena.py` runs all of these against two honest models without a chain.

## Generator (`aml/generator.py`)

Normal economy first, laundering second:

- **Accounts**: 85% individuals, 10% merchants, 4% employers, 1% platforms;
  stochastic-block communities; per-account income scale (log-normal).
- **Normal flows**: payroll every 14 ± 1 days (benign fan-out), purchases at
  heavy-tailed merchants (benign fan-in), refunds (benign short cycles), rent
  to individual landlords, P2P and occasional large family transfers (some
  passed on within days), supplier payments, platform deposits and withdrawals.
  All timestamps follow a daily rhythm; 10–20% of amounts are rounded the way people round.
- **Laundering, injected parasitically** into individuals that already have
  normal history (with a mild preference for quieter accounts so final
  degrees stay normal). Amounts scale with each account's own income.
  Three typologies:
  - *scatter-gather*: one source → 3–8 mules → one collector, value conserved minus fees
  - *peel chain*: 4–8 hops, each hop peels 5–15% to an exit account
  - *pass-through*: a mule receives from 2–5 payers and forwards 95–99% within hours
- **Benign twins** for every laundering instance (1–2 per instance): same
  topology, but with days of dwell time and no value conservation.
- **Observation noise**: up to 5% of edges dropped, ±2 h time jitter.
- **Anonymised**: account ids are shuffled every round and edges sorted by time.
- **Every round re-draws** all parameters from the public ranges in `PARAM_RANGES`.

### Leak audit (`tests/test_generator.py`)

A gradient-boosted classifier sees only each person-to-person edge's own
marginal features (amount, hour, roundness, size relative to the sender's
usual size, endpoint degrees) and tries to tell laundering edges apart. The test
requires ROC-AUC < 0.60.

The first generator failed with **AUC 0.99**: laundering amounts were far above
each account's normal size, forwards happened at night, and receivers had
unusually low degree. After the fixes listed above it passes at **AUC 0.585**.

## Results so far (offline arena, 40 rounds, `docs/arena.png`)

Current scoring:

| Miner | Mean AP | Final weight |
|---|---|---|
| honest_a (reference model) | 0.21 | 0.49 |
| honest_b (same family, different training seeds) | 0.20 | 0.51 |
| copycat (honest_a + tiny noise, other hotkey) | 0.21 | 0.00 |
| all_same / volume / degree / random | 0.02 | 0.00 |
| bar (best public baseline + margin) | 0.03 | – |

Full attack results: `docs/ATTACK_MATRIX.md`. Baselines, precision@K, generalisation
and cost: `docs/BENCHMARK.md`.

### Do independent validators agree?

Offline, 3 validators with separate secret graphs and no communication reach a
cosine similarity of 0.90 between their weights after 40 rounds and 0.99 or more
from 80 rounds (`docs/VALIDATOR_AGREEMENT.md`).

Known trade-off, visible in the same table: rewards are close to winner-take-all when
one model is better and the others have nothing different to add. The model trained on
three times the data (AP 0.230 vs about 0.21) took 94–99% of the weight.

### How the scoring got here

1. Linear reward with copy groups (Spearman > 0.98): a copy with slight noise escaped.
2. Threshold 0.75 and cubic reward: one noisy copy gained little, but 19 of them
   raised the owner's reward to about 2.5× (`docs/SYBIL_SCALING.md`).
3. Contribution in line order: copies stopped paying, but three equal miners earned
   72% / 19% / 9%, so grabbing the first place paid instead.
4. Current: contribution decides who is admitted, Shapley value decides the split.
   The three equal miners earn 41% / 32% / 28%.

## Live on testnet

**Bittensor testnet NetUID 741.** One validator and four miners (honest,
copycat, volume, all_same) have run on it since 2026-12-19. The first weights
were committed on chain at 22:00 (UTC+8). The same pattern as on the local chain:
honest and copycat share 0.5 / 0.5, volume and all_same get 0.

**3 validators and 10 miners, 2026-12-23/24.** All 13 nodes were run by us.

![Weights set by three validators](docs/testnet_3x10.png)

- 3,147 scored rounds in 10 hours; 26 of 31,470 answers missing; weights set 88 times.
- After round 80 the three validators' weights had a cosine similarity above 0.9 in
  97.3% of rounds, although each drew its own secret graphs.
- On chain, the best model (`strong`) holds incentive 1.000; the exact copy, the noisy
  copy and four lazy strategies hold 0 (`docs/chain_status_2026-12-24.txt`).
- Per-miner table: `docs/TESTNET_3x10.md`.

**First run with the current scoring, 2026-12-23** (1 validator, 4 miners): 144 rounds, no timeouts.
Mean AP 0.223 for honest and for copycat (same model), 0.019 for volume and
all_same. The validator gave honest weight 1 and the other three weight 0 in
every round. All 144 rounds were regenerated from the secrets revealed on chain:
0 mismatches, and all 144 finished before their secret became public. This check
covers the questions and labels, not the scores the validator computed.

**Full line-up**: `bash scripts/testnet.sh --grow` registers 3 validators and 10
miners (4 differently trained models, an exact copy, a noisy copy, 4 lazy strategies).
`python scripts/chain_status.py --netuid 741` prints what the chain itself records.

Earlier runs used earlier scoring rules. First overnight run (threshold 0.98, linear reward; `docs/testnet_weights.png`): 1,040 rounds, weights
committed 26 times, honest/copycat mean AP 0.213 vs 0.018 for both cheaters,
mean bar 0.029. The chain's own incentive for the honest miner rose from 0 to 0.50.

```bash
btcli subnets show --netuid 741 --network test
```

## Results on a local chain (`docs/localnet_weights.png`)

Earlier scoring (threshold 0.98, linear reward), real chain (subtensor localnet), one validator and four miners,
29 rounds, weights committed on chain 15 times (the rest were held back by
the subnet's weights rate limit):

| uid | Miner | Mean AP | Copy group | Weight on chain |
|---|---|---|---|---|
| 2 | honest (reference model) | 0.204 | 2 | 0.50 |
| 3 | copycat (same model, second hotkey) | 0.204 | 2 | 0.50 |
| 4 | volume | 0.016 | 1 | 0.00 |
| 5 | all_same | 0.016 | 1 | 0.00 |

Mean bar (best baseline + margin): 0.026. An earlier 58-round run gave the same picture.

The reference miner (`aml/model.py`) is deliberately simple: account features
(windowed value conservation, fast forwarding, matched in/out amounts,
burstiness) plus one round of neighbour aggregation, fed to a gradient-boosted
tree trained on the open generator. There is a lot of room above it.

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests -q                  # includes the leak audit
python scripts/arena.py --rounds 40        # writes arena/arena.csv and arena/arena.png
```

One command for a full local demo (starts the chain in Docker, creates a
subnet, registers 1 validator + 4 miners, runs them in the background, logs in `logs/`):

```bash
bash scripts/localnet.sh
python scripts/plot_validator_log.py logs/validator.log   # chart of what happened on chain
bash scripts/localnet_stop.sh
```

Testnet (uses the `owner` wallet; check costs first, read-only):

```bash
python scripts/testnet_setup.py --check
bash scripts/testnet.sh          # create subnet, register, start nodes
bash scripts/testnet_stop.sh
```

Manual start, local chain or testnet:

```bash
# miner (first start trains the reference model, about 20 s, cached in ~/.aml_subnet/)
BT_NO_PARSE_CLI_ARGS=0 python miner.py --wallet.name miner --wallet.hotkey default \
  --netuid <NETUID> --axon.port 8901 --axon.external_ip <YOUR_IP> \
  --subtensor.network <local|test> --logging.info

# cheating miners for the demo: --strategy all_same | volume | degree | random
# a second honest miner: --train_seed_base 10500000

# validator
BT_NO_PARSE_CLI_ARGS=0 python validator.py --wallet.name validator --wallet.hotkey default \
  --netuid <NETUID> --subtensor.network <local|test> --logging.info
```

The validator writes `rounds.csv` (per round, per miner: AP, group size,
contribution, weight) and `state.json` (EMA, survives restarts) into its logging
directory, `~/.bittensor/miners/<wallet>/<hotkey>/netuid<N>/validator/`.

## Project structure

```
protocol.py          AMLGraph synapse
miner.py             serves the reference model or a demo strategy
validator.py         generate → query → score → set weights
aml/generator.py     synthetic economy, laundering and benign twins
aml/features.py      public baselines and account features
aml/scoring.py       AP, baseline bar, contribution and Shapley reward
aml/encoding.py      wire format
aml/commitment.py    seed commitments and per-miner id shuffling
aml/model.py         reference model and demo strategies
scripts/arena.py     offline cheater arena
scripts/attack_matrix.py  attack matrix (writes docs/ATTACK_MATRIX.md)
scripts/verify_rounds.py  checks past rounds against revealed on-chain seeds
scripts/localnet.sh  one-command local chain demo (setup in localnet_setup.py)
scripts/testnet.sh   testnet deploy (setup in testnet_setup.py)
scripts/run_nodes.sh starts 1 validator + 4 miners in the background
scripts/plot_validator_log.py  on-chain chart from a validator log
docs/                charts, go-to-market summary, demo script
tests/               leak audit and scoring tests
```

## Roadmap

1. Public-chain holdout: score the same interface on a 1-hop neighbourhood
   of publicly attributed / sanctioned addresses, labels partly hidden.
3. More typologies from the parameter table (dormant reactivation, two-sided
   mixing layers, delayed round-tripping), each with a benign twin.
4. Optional explanation fields (typology, evidence edges) for investigators.

Scores rank accounts for human review; they are not accusations.
