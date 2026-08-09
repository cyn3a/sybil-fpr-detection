# Methods and decisions

Every non-obvious choice in this repository, why it was made, and the objection
it answers. Written to be lifted into the paper's methods section and to be
checkable by a reviewer who does not trust us.

---

## 1. Ground truth

### 1.1 Why the Olas registry

A benign control set has to be *provably* benign, not plausibly benign. The Olas
service registry gives four independent reasons to believe a set of addresses is
a legitimate fleet:

1. **Public declaration.** The operator registered on-chain under a persistent
   identity — the opposite of what a Sybil attacker wants.
2. **Financial bond.** Real money is locked per service. Sybil economics depend
   on near-zero cost per identity; bonding destroys that business model.
3. **Declared, verifiable purpose.** The service states what it does, and the
   chain shows it doing it.
4. **Persistence.** These services run continuously rather than bursting around
   a reward event.

**The limit, stated rather than hidden:** we cannot prove no registered service
is malicious. Any contamination biases the measured FPR *downward*, so the
estimate is conservative and the true effect is at least as large as reported.
Section 4 audits the one cluster where contamination is most plausible.

### 1.2 A fleet is an operator, not a service

The original design filtered services with `n_instances >= 2`. On Gnosis that
keeps 32 of 1,862 addresses, because Olas services are typically single-instance
while one operator runs many of them.

That filter measures the wrong thing. The heuristic under audit clusters by
*funding source*, and the funding source is the operator's treasury — not the
service. An operator running 40 single-instance services funds all 40 agents from
one wallet, and the heuristic collapses all 40 into one accused ring. Defining
fleets by service makes that entire population invisible.

So: `fleet_size` is the number of agents an operator runs chain-wide, and
`is_fleet` is `fleet_size >= 2`. `service_size` is retained separately, and the
service-level filter is reported as a sensitivity arm.

**Nothing is discarded.** Single-agent operators become the `solo` set, the
negative control described in §5.4.

### 1.3 ABI-driven field resolution

Registry function names and output field order differ between contract versions.
Rather than hard-coding names or counting tuple positions by eye, `registry.py`
resolves each logical call against the ABI it fetched from the explorer, and
labels outputs using the ABI's own output names. A missing function raises
`RegistryFunctionMissing` listing what the deployment actually has, instead of
silently returning a wrong field.

---

## 2. Funding data

### 2.1 Internal transactions — the one that would sink the paper

Native value moves two ways: normal transactions (`txlist`) and internal
transactions moved by a contract (`txlistinternal`).

Olas services fund their agent instances from Gnosis Safes. **A Safe is a smart
contract**, so those transfers are internal and appear in `txlistinternal` only.
Querying `txlist` alone reports Olas agents as unfunded, breaks every fleet
cluster, and produces a near-zero FPR — the exact opposite of the true result,
with no error to alert you.

`Explorer.first_inbound` queries both endpoints and takes whichever came first.
`tests/test_explorer.py::test_first_funder_comes_from_internal_transactions`
pins this: it supplies an agent whose only inbound value is internal, exactly as
a real Olas agent's would be.

**Verification before believing any result:** the
`share_multiagent_operators_single_funder` statistic printed by
`sybilfpr funding`. If it is near zero, this is the first thing to check.

### 2.2 A throttled response is not an empty one

Etherscan returns `status: "0"` both for "no transactions found" and for "max
rate limit reached". Treating them alike records live addresses as unfunded,
shrinks every cluster, and biases the FPR downward — again silently.

`Explorer._get` distinguishes them by message, retries throttles with exponential
backoff, and raises `RateLimitedError` rather than returning a wrong answer if
retries are exhausted. Throttle counts are reported in each stage's summary so
the paper can state how much retrying happened.

### 2.3 Excluded transfers

Two kinds of inbound record are not funding and are skipped: zero-value calls
(they deliver nothing) and internal transfers with `isError == "1"` (they
reverted). Counting either would attribute funding to a transfer that never
happened.

### 2.4 Multi-chain search for the malicious set

Hop sybils operated on Ethereum and its rollups in 2021–22. An address unfunded
on L1 may well have been funded on Arbitrum or Optimism, so
`first_inbound_multichain` searches L1, Arbitrum and Optimism, keeps the
globally earliest funding event, and records which chain it came from — so
per-chain coverage can be reported rather than assumed.

---

## 3. The malicious set

### 3.1 Two-stage adjudication

The labels are not a published CSV; they are in the `hop-protocol/hop-airdrop`
issue tracker under the *Valid Report* label.

1. Extract every address mentioned in a validated report — bodies and comments,
   with the issue number kept as provenance.
2. Keep only addresses **subsequently removed from the eligibility list**.

Stage 1 over-collects: reports also mention contract addresses, exchange
wallets, and the reporters' own addresses. Stage 2 is what makes the label
strong — reported *and* removed means a human reviewer accepted the report and
the project acted on it financially. Addresses still eligible are dropped, and
the drop count is reported.

### 3.2 Domain shift is the argument, not a flaw

The benign set is AI agent fleets; the positive class is airdrop farmers. A
reviewer will notice immediately. The answer:

> Labeled Sybil data for agent economies does not exist. We therefore use
> airdrop-farming Sybils as the positive class, matching the source domain of the
> heuristics under audit — these heuristics were themselves developed on airdrop
> data and are now being applied to agent economies. Our contribution is precisely
> to show that this transfer is unsafe.

Two rules follow, and the code enforces both:

1. **The two funding graphs are never merged.** `build_detectors` is called once
   per population, and `build_feature_matrix` looks each address's cluster size
   up in its own population's map. A cluster spanning both would be an artefact
   of concatenation.
2. **Sample sizes are matched** before cluster-size distributions are compared,
   because cluster size scales with population size — 5,700 against 648 is not a
   fair comparison. `hop.matched_sample` does this with a fixed seed.

---

## 4. The largest-fleet audit

One operator holds hundreds of single-instance services — around 16% of the
benign set. Olas pays staking rewards **per service**, so this shape is exactly
what reward farming would produce. If those agents are dormant they are Sybils,
they do not belong in a benign set, and leaving them in would inflate the
headline FPR with addresses that are not actually legitimate.

`funders.verify_large_fleet` compares the cluster's median activity and dormancy
against the rest of the population and returns one of three verdicts:

| Verdict | Condition | Action |
|---|---|---|
| `legitimate` | activity comparable, dormancy no worse | Keep. This is Figure 1. |
| `reward_farming` | at least half dormant, and markedly more so than the rest | Exclude, and document the exclusion as a finding. |
| `ambiguous` | neither | Report both ways. |

Either outcome is publishable. A dormant verdict means a Sybil was found inside
the benign set, and the filter that removes it becomes a legitimacy feature.

**Headline results are reported with and without this fleet regardless of the
verdict** — `control_panel` always includes the `fleet, excl. largest` arm.

---

## 5. Evaluation

### 5.1 Two false-positive rates

Two mechanisms produce a large shared-funder cluster, and cluster size alone
cannot distinguish them:

| Regime | Mechanism | Status |
|---|---|---|
| `fleet` | one operator funding its own agents | the new finding |
| `infrastructure` | a faucet, exchange or deployment tool funding unrelated operators | a known artefact, partially filtered by deployed systems |
| `mixed` | neither cleanly | reported, and audited by hand |

`build_funder_taxonomy` classifies funders by **operators per funded address**:
near 1 means many unrelated parties (infrastructure), near 0 means one party's
own agents (a fleet). Defaults are `op_ratio > 0.8` with at least 5 operators;
both are parameters, both are recorded in the results manifest, and
`audit_mixed_bucket` lists the largest `mixed` funders for manual inspection so
the cutoff can be tuned and reported rather than assumed.

Reporting a single blended FPR would invite the objection that the whole result
is an exchange-wallet artefact. Splitting it pre-empts that.

### 5.2 Clustered bootstrap replaces the Wilson interval

648 fleet addresses are **not** 648 independent observations. Fleet members share
a funder, a deployment moment and a codebase, so they flag as a block — the
effective sample size is the ~70 operators.

`clustered_bootstrap_fpr` resamples whole operators with replacement. Addresses
with no operator form their own singleton cluster, which is the right handling
for solo agents. A per-address binomial interval on the same data is several
times too narrow, and
`tests/test_evaluation.py::test_clustered_bootstrap_is_wider_than_a_naive_address_interval`
demonstrates the gap.

### 5.3 Operator-level FPR

In deployment, one flagged wallet taints the whole operator: the company is
excluded, not the wallet. `operator_fpr` reports the fraction of operators with
at least one flagged instance. Both levels are reported everywhere, because they
answer different questions and can differ by an order of magnitude — 4 flagged
addresses out of 200 is 2% address-level and 40% operator-level.

### 5.4 Controls

| Arm | What it isolates |
|---|---|
| `fleet (primary)` | the headline |
| `solo (negative control)` | whether fleet *structure* is the cause |
| `fleet, excl. largest` | robustness to the audited large fleet |
| `fleet, excl. infra` | robustness to infrastructure merge |
| `fleet, fleet-funded only` | fleet collapse in isolation |

Reading the negative control: fleets flagged heavily while solo agents are
spared isolates fleet structure — the clean result. Solo agents flagged just as
heavily means infrastructure merge dominates and the paper should lead with that
framing instead. `pipeline._read_controls` states which of these the data
supports rather than leaving it to the writer's optimism.

### 5.5 Threshold sweep

Deployed systems use different cluster-size thresholds, so `k` is swept from 2 to
50 rather than fixed. If no `k` gives low FPR *and* high TPR, the heuristic
cannot separate benign fleets from Sybils at any tuning — a clean, strong result
that no single number could establish.

### 5.6 Precision is reported but not claimed

Precision depends on the sampled class balance, which is a design choice here and
not any real prevalence. It is reported as `precision_sampled` and should not be
quoted as a deployment number.

---

## 6. The proposed fix, and why this data cannot validate it

### 6.0 The confound, stated first

**Class label and domain label are the same partition.** Every benign address is
an Olas agent on Gnosis in 2024-25; every malicious one is a Hop farmer on
Ethereum in 2021-22. Nothing in the data distinguishes "this model detects
Sybils" from "this model detects which chain and year this is", and no
re-weighting inside the dataset repairs it - the two labels are collinear by
construction.

On the collected data a structural-only classifier reaches ~0.99 AUC. That is
not evidence that structural features detect fraud. `per_feature_auc` shows
where it comes from: `lifespan_days` alone separates the classes almost
perfectly, because the two populations were collected from different chains
three years apart, while `cluster_size` - the only feature that encodes the
Sybil hypothesis - sits near chance.

`domain_confound_report` runs this check on every `sybilfpr features` invocation
and prints a verdict before the comparison it qualifies.

**What this means for the paper.** The supervised before/after comparison cannot
support a causal claim about legitimacy features, and is not reported as one.
Part 7's heuristic audit is unaffected: it measures how deployed heuristics
behave on a provably-legitimate population, which needs no positive class at
all. That audit is the contribution. The economic features are presented as a
*proposal*, with the reason they cannot be validated here stated plainly - and
that reason is itself a methodological finding about Sybil-detection benchmarks:
any cross-domain evaluation of this shape measures the domain gap first.

Validating the proposal needs a positive class from the same chain and window as
the benign set. No such labelled set exists today; constructing one is the
obvious follow-on work.

### 6.1 Why economic features

The audited heuristics all measure structure, and structure is identical for
honest fleets and Sybil rings — that is the paper's finding. So the fix has to
measure something else: signals cheap for honest fleets and expensive for Sybils.

| Feature | Why a Sybil cannot fake it cheaply |
|---|---|
| Bonded capital | Sybil economics require near-zero cost per identity |
| Earned revenue | Farmers only spend to qualify; real services get paid |
| Counterparty growth | Farmers work a fixed target list |
| Persistence | The defining farmer behaviour is vanishing after the reward |

These remain the right features to reach for. What changed is the claim
attached to them: they are motivated by Sybil economics, not demonstrated to
work by the comparison in this repository.

### 6.2 Circular features are quarantined

`is_registered` is close to circular: the benign set is *defined* by registry
membership. `has_bond` and `bond_amount` inherit the same problem, since only
registered services can bond — this repository puts all three in `CIRCULAR_COLS`
and excludes them from the headline comparison, which is the
`structural + legitimacy` row. The circular row is reported too, clearly marked,
so the gap between them is visible.

The generalisable claim — the one that would transfer to fleets outside Olas —
rests on earned revenue, counterparty growth and persistence alone.

### 6.3 Operator-grouped cross-validation

Fleet members are near-identical by construction. `StratifiedKFold` puts siblings
in both train and test, and the model scores well by memorising a fleet rather
than learning anything. `GroupKFold` on operator (with solo agents and Hop
addresses grouping alone) removes that leak. Reported scores are lower and
honest.

---

## 7. Deviations from published heuristic specifications

Documented so a reviewer can judge whether any weakened a detector:

- **Cluster size basis.** `build_funding_clusters` counts every node in the
  connected component, funder nodes included — the literal reading. A `funded`
  basis counting only funded addresses is available and shifts sizes by about one
  node; no conclusion depends on the choice, and both can be reported.
- **TraceRank.** Run over the funding graph rather than a full payment graph,
  since the funding graph is the edge set this project collects. This is a
  substitution, and it is stated in the results rather than passed off as the
  original method.
- **Behavioural clustering.** DBSCAN over standardised transaction count,
  lifespan, counterparty count and gap CV, with the published default of
  `eps=0.5, min_samples=5`. Sensitivity to `eps` should be reported alongside the
  `k` sweep.

Nothing here was tuned to make the heuristics look worse. Where a choice existed,
the more conservative option — the one *less* likely to flag a benign address —
was taken.

---

## 8. Reproducibility

- Every random operation takes an explicit seed; `stage_analyze` run twice on the
  same inputs produces identical output, and a test asserts it.
- Secrets are redacted from every results manifest.
- Collection is resumable and checkpointed atomically, so a partial run is never
  a corrupt run.
- `sybilfpr doctor` reports what is configured and what has been collected.
- The synthetic fixtures let a reader execute the entire analysis path in
  seconds. They are stamped `synthetic: true` and are never results.
