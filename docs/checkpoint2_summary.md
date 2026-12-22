# Checkpoint #2 – Working Prototype (draft for SS to review)

> Draft prepared 2026-12-20. Items marked [SS] need your input before you submit.
> The event page (UTC+8) lists Checkpoint #2 for Dec 13 16:00 – Dec 22 15:59 but does not say what to submit or where, so this follows the Track 1 final requirements.

**Project name:** [SS: final name, e.g. "AML Graph Subnet"]
**Track:** Track 1 – Build a Subnet
**Testnet NetUID:** 741 (Bittensor testnet) [SS: confirm miner and validator are running on it]
**Repository:** [SS: public GitHub URL]

## One-line description
A Bittensor subnet where miners compete to detect money laundering in transaction graphs. Validators generate a fresh synthetic graph with hidden laundering schemes every round and score each miner on how well it ranks the illicit accounts.

## How it works
- **Task:** each round the validator sends a 30-day graph of ~1,000 accounts and ~10,000 transfers. About 3–5% of accounts take part in hidden laundering schemes: fan-in/fan-out, cycles, smurfing (deposits just under the reporting threshold) and layering chains. Honest look-alikes (payment agents, big honest movers, bill-splitting loops) are mixed in.
- **Miner:** returns a suspicion score for every account.
- **Validator:** scores the answer with average precision (area under the precision-recall curve), keeps a moving average per miner, and sets weights once per tempo.
- **Anti-gaming:**
  - every round has a new seed, new account ids and newly randomised generator settings, and a validator can keep its own setting ranges private;
  - miners whose top-100 flagged accounts overlap ≥ 85% are treated as one answer, and only the fastest keeps the score, so relaying or running one model on many hotkeys earns nothing extra;
  - weights use commit-reveal when it is enabled on the subnet.

## Prototype results (offline, 2026-12-18)
| Strategy | Average precision, difficulty 0.5, 20 rounds |
|---|---|
| Learned miner (gradient-boosted trees) | 0.624 |
| Rule-based miner | 0.121 |
| Random scores | 0.043 |
| Flag every account | 0.019 |

- **Unseen settings:** on generator settings outside the training ranges, the learned miner still scores 0.42–0.52, against 0.09–0.12 for the rule-based miner.
- **End-to-end test:** the real validator against 4 miners over HTTP, 3 runs. Weights came out as learned 0.81–0.83, rules 0.15–0.18, lazy 0.02–0.04, copycat 0.

## Next steps to the final submission
- Validators mix in held-out external labelled data so that rewards track real-world detection, not just this generator.
- Demo video of a live testnet round on NetUID 741.
- Go-to-market summary: target users are compliance teams that cannot share data, plus AML vendors that need benchmarked models.
