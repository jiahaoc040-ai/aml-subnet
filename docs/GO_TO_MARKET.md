# Go-to-market summary

## The problem

Money laundering is an adversarial game: launderers change their patterns as
soon as a detector catches up. Rule engines and single-vendor models age; the
people who pay for them (compliance teams) mostly pay for *investigator time*,
and every false alert costs it.

Crypto makes the problem public and urgent. In 2024 a supply-chain attack on
Bittensor itself was reported to have taken about $28M from 32 TAO holders
([Protos](https://protos.com/?p=106489)); the single July 2024 incident was
about $8M ([The Block](https://www.theblock.co/post/303547/bittensor-exploit)).
An on-chain investigator later traced part of the proceeds: about $4.94M moved
through the Railgun mixer, and less than $1M was laundered through wash-traded
anime NFTs ([Crypto Times](https://www.cryptotimes.io/2025/10/16/zachxbt-unmasks-28m-bittensor-hacker-via-anime-nft-trail/),
[BeInCrypto](https://beincrypto.com/anime-nfts-to-launder-28-million-bittensor-hack)).
The tracing relied on exactly the signals this subnet scores: timing and
amount matching across hops.

## What the subnet sells

**A ranked list of accounts to look at first**, for a transaction graph the
customer sends in. The commodity is "the ranking that currently beats the
public baselines": miners compete every round on fresh, adversarial graphs, so
the best available model keeps changing as laundering patterns change.

It is decision support for investigators, not an automated accusation or a
freeze button.

## Who pays, in order

| Stage | Customer | Why they buy | What they send |
|---|---|---|---|
| 1 | Small and mid-size exchanges, OTC desks, payment start-ups | Must monitor transactions; enterprise analytics contracts are expensive | Public-chain address neighbourhoods (no privacy issue: the data is already public) |
| 2 | Wallets, bridges, DeFi front-ends | Screen counterparties before a transfer | Address + 1–2 hop neighbourhood, per request |
| 3 | Compliance-tech vendors, bank model-validation teams | Need a moving benchmark and stronger challenger models | Synthetic graphs from our generator; anonymised graphs from their own environment |

Established blockchain-intelligence firms already treat Bittensor as a chain
worth covering: TRM Labs made Bittensor (TAO) generally available in May 2026,
with wallet screening and transaction monitoring
([TRM release notes](https://www.trmlabs.com/blockchain-intelligence-platform/blockchain-intelligence-releases-may-2026)).
We do not compete with their attribution data; we supply a continuously
re-trained *ranking layer* that can sit next to it.

## Pricing (planned)

- Per-query API: priced per 1,000 addresses scored.
- Monthly plan for exchanges with a fixed query volume.
- Emissions fund the network during cold start only; they are not the business model.

## From simulation to real data

1. **Now (hackathon):** synthetic graphs, labels known only to the validator.
2. **Public-chain holdout:** score neighbourhoods of publicly sanctioned or
   publicly attributed addresses, with part of the labels hidden from miners.
   Same scoring interface, so nothing in the API is tied to the simulator.
3. **Delayed ground truth:** miners score live addresses; the validator grades
   them weeks later against labels that appear afterwards (sanctions lists,
   published exploit reports, stablecoin blacklists).
4. **Customer-run validators:** an exchange runs its own validator, keeps its
   labels, and sends miners only anonymised graph structure (hashed ids,
   scaled amounts, relative times). This is the only design under which a
   regulated institution's data could ever touch the network.

## Why Bittensor

- The task is cheap to verify and expensive to solve: the validator knows the
  answer for its own graphs, miners must actually model flows.
- The adversary keeps moving, so open competition with continuous rewards fits
  better than a one-off model purchase.
- The incentive design is built so that shortcuts earn nothing: reporting
  everyone, ranking by volume or degree, random answers and copying another
  miner all score zero (see README and `docs/localnet_weights.png`).

## Risks we are honest about

- Synthetic data is not real data; stage 2 exists to measure the gap.
- Real-world labels are sparse and delayed; stage 3 accepts that delay instead of hiding it.
- Scores rank accounts for human review. Any customer-facing product must keep
  a person in the loop.
