# The Sybil False-Positive Audit

Measuring how often agent-economy Sybil detectors wrongly accuse **legitimate AI
agent fleets**.

> The heuristic that flags a Sybil ring — many addresses funded from one
> source — is *the defining structural signature of a legitimate agent fleet*.

## The argument in six sentences

1. Sybil detectors flag groups of wallets that share a funding source, appear
   together, and behave uniformly.
2. Legitimate AI agent fleets share a funding source, appear together, and behave
   uniformly.
3. Therefore the detectors cannot distinguish them.
4. We prove this by testing the detectors against agent fleets that are publicly
   registered, financially bonded, and verifiably operational.
5. A large share of provably-legitimate agents are flagged as fraudulent.
6. Economic features — bonded capital, earned revenue, delivered work — separate
   them where structural features cannot.

## Why the ground truth is credible

The [Olas](https://olas.network) service registry is a public, on-chain company
register for autonomous agent services. For every service it records the
operator, the exact list of agent wallet addresses, and a bond the operator
locked up. That gives a publicly declared, financially backed, independently
verifiable statement that a set of wallets shares one owner and does declared
work — so every one of those wallets a detector flags is a provable false
positive. A skeptical reviewer can check the registry themselves.

## Try it in thirty seconds, without an API key

```bash
pip install -e .
sybilfpr --base /tmp/demo synth      # synthetic fixtures, same schema as real data
sybilfpr --base /tmp/demo offline    # benign -> analyze -> features -> figures
```

`synth` writes a synthetic world with the same schema and roughly the same shape
as the real Gnosis deployment. **Its numbers are not results** and must never
appear in the paper — it exists so the analysis path can be exercised, and
tested, before spending a day of API budget.

## The real run

```bash
cp config.example.yaml config.yaml     # then fill in your keys
export ETHERSCAN_KEY=...  GITHUB_TOKEN=...

sybilfpr registry        # Olas services, agent instances, operators, owners, bonds
sybilfpr benign          # fleet definition and the solo negative control
sybilfpr funding         # first funder + behaviour for every benign address
sybilfpr hop             # adjudicated Sybil labels from GitHub issues
sybilfpr hop-funding     # first funder for the malicious set, across L1 + rollups
sybilfpr analyze         # taxonomy, heuristics, FPR, controls        <- headline
sybilfpr features        # legitimacy features, grouped CV, ablation
sybilfpr figures         # the five figures

sybilfpr doctor          # what is configured, what has been collected
```

Every collection stage is resumable: re-run the same command and it picks up
where it stopped. `sybilfpr registry` and `sybilfpr funding` are the slow ones
(~20 minutes each at 3 calls/sec); `hop-funding` is ~3 hours across three chains.

The [notebooks](notebooks/) run the same stages step by step, with the
checkpoints and go/no-go decisions from the guide inline. They are generated from
`scripts/make_notebooks.py`, so the logic stays in the tested package.

## Two things in the code that carry the result

**Internal transactions.** Olas services fund their agents from Gnosis Safes,
which are smart contracts, so those transfers are *internal* and never appear in
the `txlist` endpoint. Querying only `txlist` makes Olas agents look unfunded and
silently inverts the paper's central finding. `Explorer.first_inbound` queries
both endpoints and takes whichever came first. This is the single most likely
way for the project to go wrong, and `tests/test_explorer.py` pins it.

**Fleets are operators, not services.** Olas services are usually
single-instance while one operator runs many of them, so a service-level filter
(`n_instances >= 2`) keeps only 32 of 1,862 addresses. The operator is the
economic actor whose agents share a treasury, a deployment moment and a codebase —
so that is the unit a shared-funder heuristic actually collapses. Nothing is
discarded: single-agent operators become the `solo` negative control.

## What gets measured

Five heuristics, implemented faithfully rather than in weakened form, with
thresholds swept rather than fixed:

| # | Heuristic | Why an honest fleet trips it |
|---|---|---|
| 1 | Shared first funder | One treasury funds the whole fleet |
| 2 | Co-funding time window | A deployment funds every agent at once |
| 3 | Behavioural similarity | Same binary, same schedule |
| 4 | Classic airdrop rules | Young, purpose-built, running on a timer — all by design |
| 5 | TraceRank-style reputation | A new fleet inherits no reputation |

Reported for each: address-level FPR with a **clustered bootstrap** interval,
operator-level FPR, TPR against the adjudicated Sybil set, and FPR split by
funding regime.

## Statistics that survive review

- **Two FPRs, not one.** *Fleet collapse* (one operator's own agents) and
  *infrastructure merge* (a faucet or exchange funding unrelated parties) are
  different failure modes. Only the first is the new finding; a single blended
  number invites the objection that the result is an exchange-wallet artefact.
  `funders.build_funder_taxonomy` separates them by operators-per-address.
- **Clustered bootstrap, not Wilson.** 648 fleet addresses are ~70 independent
  observations — fleet members share a funder and a codebase, so they flag as a
  block. Resampling operators rather than addresses widens the interval several
  fold, and per-address binomial intervals would be far too narrow.
- **Operator-level FPR.** In deployment one flagged wallet taints the whole
  operator; that is the number a company actually experiences.
- **Controls.** Solo agents are the negative control. Exclusion arms drop the
  largest fleet and the infrastructure-funded addresses.
- **Operator-grouped CV folds.** Fleet members are near-identical, so a random
  split puts siblings in both train and test and inflates every score.

## Honest limits, stated up front

- We cannot prove no registered service is malicious. Contamination biases the
  FPR *downward*, so the estimates are conservative — the true effect is at
  least as large as reported.
- The largest operator holds hundreds of single-instance services, and Olas pays
  rewards per service, so it could be reward farming. `sybilfpr analyze` audits
  it explicitly and reaches one of three verdicts; headline results are reported
  with and without it either way.
- `is_registered`, `has_bond` and `bond_amount` are partly circular: the benign
  set is defined by registry membership. They are reported separately from the
  headline comparison, which rests on the economic features alone.
- The positive class is airdrop farmers, not agent-economy Sybils, because no
  labelled agent-economy Sybil set exists. That domain shift is the argument, not
  an accident — see [docs/METHODS.md](docs/METHODS.md).

## Layout

```
src/sybilfpr/
  config.py       paths, chain ids, credentials
  ratelimit.py    the brake, written before the engine
  storage.py      resumable collection with atomic checkpoints
  explorer.py     Etherscan V2 client — internal transactions, throttle handling
  registry.py     Olas registry, with ABI-driven function and field resolution
  benign.py       ground truth, operator-level fleets, filter log
  funders.py      funder taxonomy, sanity checks, largest-fleet audit
  hop.py          adjudicated Sybil labels from GitHub issues
  heuristics.py   the five detectors under audit
  evaluation.py   FPR, clustered bootstrap, controls, threshold sweep
  legitimacy.py   the fix: economic features and grouped CV
  figures.py      the five figures
  pipeline.py     stages
  synthetic.py    offline fixtures (never results)
notebooks/        the six-notebook workflow
docs/METHODS.md   decisions, deviations, and the objections they answer
DATASHEET.md      collection window, filters, counts, known gaps
```

## Development

```bash
pip install -e ".[dev,chain]"
pytest -q
```

The suite runs offline in well under a minute. `tests/test_pipeline.py` drives
every stage end to end over the synthetic world and asserts the properties the
paper depends on.

## License

MIT — see [LICENSE](LICENSE).
