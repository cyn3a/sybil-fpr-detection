# Reading the output

Every number `sybilfpr analyze`, `features` and `figures` print, what it means,
and what value should worry you.

Convention below: **[PAPER]** marks a number that belongs in the write-up,
**[CHECK]** one that exists to catch a mistake, and **[DIAGNOSTIC]** one that is
only there to explain another number.

---

# `sybilfpr analyze`

## 1. `=== funder taxonomy ===`

One row per funding *regime*. Two different mechanisms produce a large
shared-funder cluster, and cluster size alone cannot tell them apart — this is
the table that separates them.

| Column | Meaning |
|---|---|
| `kind` | The regime. See below. |
| `funders` | How many distinct funding addresses fall in this regime |
| `addresses` | How many agent addresses they funded between them |
| `max_cluster` | Largest single cluster in the regime |
| `median_op_ratio` | Median distinct-operators-per-funded-address |

The regimes:

- **`fleet`** — one operator funding its own agents (`op_ratio` near 0). Flagging
  these is the paper's finding. **[PAPER]**
- **`infrastructure`** — a faucet, exchange or deployment tool funding many
  *unrelated* operators (`op_ratio` near 1, ≥5 operators). Flagging these is a
  long-known artefact that deployed systems already partly filter. Reported
  separately so nobody can dismiss the result as an exchange-wallet artefact.
- **`mixed`** — neither cleanly. **[CHECK]** If this bucket is large, the
  thresholds need tuning; inspect `results/mixed_bucket_audit.csv` by hand and
  report whatever cutoff you settle on.
- **`singleton`** — funded exactly one address. Cannot form a cluster.

`median_op_ratio` is the discriminator: near 0 means one party's own agents, near
1 means many unrelated parties.

## 2. `=== shared-funder checks ===`

**[CHECK]** — the sanity block. If these are wrong, everything downstream is
wrong.

| Field | Meaning |
|---|---|
| `n_funded_addresses` | Benign addresses with a resolved first funder |
| `share_services_single_funder` | Fraction of services whose agents all trace to one funder |
| `share_multiagent_services_single_funder` | Same, restricted to services with >1 agent |
| `share_operators_single_funder` | Fraction of operators whose agents all trace to one funder |
| **`share_multiagent_operators_single_funder`** | **Same, restricted to operators running >1 agent — the number that matters** |
| `n_multiagent_operators` | How many operators that last figure is computed over |

The single-agent cases are trivially "one funder", which is why the multi-agent
variants are the meaningful ones. Under the operator fleet definition,
`share_multiagent_operators_single_funder` is the load-bearing statistic: if an
operator's agents all trace to one funder, the shared-funder heuristic collapses
that operator into a single accused ring and every member becomes a false
positive.

**If this is near zero, stop.** That is a bug, not a finding — almost certainly
internal transactions were not queried. Do not reframe around it.

## 3. `=== largest-fleet audit (Change 3) ===`

**[CHECK]** — runs before any result is reported, because its verdict can move
addresses out of the benign set.

One operator holds a large share of the benign set. Olas pays staking rewards
*per service*, so a party holding hundreds of single-instance services is exactly
what reward farming looks like. If those agents are dormant they are Sybils, and
leaving them in would inflate the FPR with addresses that are not legitimate.

The comparison table shows median `n_tx`, `n_counterparties` and `lifespan_days`
for the big fleet against everyone else, plus the dormancy rate in each.

| Verdict | Meaning | What to do |
|---|---|---|
| `legitimate` | Activity comparable, dormancy no worse | Keep. This is Figure 1. |
| `reward_farming` | At least half dormant, and markedly more than the rest | Exclude, and document the exclusion as a finding |
| `ambiguous` | Neither | Report both ways |

Headline results carry a `fleet, excl. largest` arm regardless of the verdict.

> **`n_tx` is censored.** `activity_summary` caps at `max_tx=1000`, so a median
> reading exactly `1000.000000` means "≥1000", not 1000. Fine for concluding the
> fleet is active; do not quote it as a measurement.

## 4. `=== FPR per heuristic (fleet addresses) ===`

**[PAPER]** — the main results table. One row per audited detector.

| Column | Meaning |
|---|---|
| `heuristic` | Which detector |
| `params` | Its exact parameterisation, for reproducibility |
| `coverage_conditional` | `True` if it reads the funding graph, so unresolvable addresses were excluded rather than scored as clean |
| `n_benign_excluded` | Benign addresses dropped for having no resolved funder |
| `n_malicious_excluded` | Same for the Sybil set |
| `n_benign` | Benign addresses actually evaluated — the FPR denominator |
| `n_benign_flagged` | How many were flagged — the FPR numerator |
| **`FPR`** | **False-positive rate: fraction of provably-legitimate agents accused** |
| `n_malicious` / `n_malicious_flagged` | Same counts for the Sybil set |
| `TPR` | Recall: fraction of known Sybils caught |
| `precision_sampled` | TP/(TP+FP) at *this sampled class balance* |
| `ci_lo` / `ci_hi` | 95% clustered-bootstrap interval on FPR |
| `n_clusters` | Operator clusters the interval was resampled over — the effective sample size |
| `operator_fpr` | Fraction of operators with ≥1 flagged agent |
| `n_operators_flagged` / `n_operators` | Counts behind that fraction |

Three things to notice.

**Why exclusions exist.** A funding-graph heuristic cannot judge an address whose
funder was never resolved; that address is unclassifiable, not innocent. Because
coverage is asymmetric between the two populations, counting the unresolved as
clean deflates TPR far more than FPR — in the direction that flatters the thesis.
The excluded counts are printed so the restriction is visible.

**Do not quote `precision_sampled`.** It is a function of how many of each class
were collected, not of any real prevalence. It is reported for completeness only.

**`n_clusters`, not `n_benign`, is your sample size.** Fleet members share a
funder, a deployment moment and a codebase, so they flag as a block. 648
addresses across 70 operators is ~70 independent observations, which is why the
interval is wide. A narrow interval here would mean the statistics are wrong.

**Comparing FPR to TPR row by row is the sharpest reading.** A detector whose FPR
exceeds its TPR flags legitimate fleets more readily than it catches known fraud.
One whose FPR ≈ TPR has no discriminative power at all.

## 5. `=== FPR by funding regime (Change 8a) ===`

**[PAPER]** — the two-FPR split, per regime defined in §1, plus `unfunded`
(addresses with no resolved funder; necessarily 0% flagged).

Report `fleet` and `infrastructure` separately and never blend them. `fleet` is
the new finding; `infrastructure` is the known artefact. A single combined number
invites the objection that the whole result is an exchange-wallet effect.

`singleton` near 0% is a **[CHECK]**: an address funded by a source that funded
nothing else cannot be in a large cluster, so a non-trivial rate here means
something is wrong with the clustering.

## 6. The clustered-bootstrap line

```
FPR = 68.2%  (95% CI: 27.4% - 88.6%; 648 addresses in 70 operator clusters)
```

**[PAPER]** — the headline, for the shared-funder heuristic at the configured
`k`. The interval comes from resampling whole *operators* with replacement, not
individual addresses.

A wide interval is honest, not a defect. If one operator holds a large share of
the addresses, bootstrap draws that include or exclude it move the estimate a
long way — which is exactly the uncertainty a per-address binomial interval would
hide. Report the `fleet, excl. largest` arm alongside it.

## 7. The operator-level line

```
operator-level FPR = 38.6% (27/70 operators)
```

**[PAPER]** — the business-relevant number. In deployment one flagged wallet
taints the whole operator: the company is excluded, not the wallet. This can
differ from the address-level FPR by a lot in either direction, and both belong
in the paper.

## 8. `=== controls and sensitivity (Change 8d) ===`

**[PAPER]** — the arm that turns a number into a causal claim.

| Row | What it isolates |
|---|---|
| `fleet (primary)` | The headline |
| `solo (negative control)` | Whether *fleet structure* is the cause |
| `fleet, excl. largest` | Robustness to the audited large fleet |
| `fleet, excl. infra` | Robustness to infrastructure merge |
| `fleet, fleet-funded only` | Fleet collapse in isolation |

Columns are `n`, `flagged`, `fpr`, `ci_lo`, `ci_hi`, `n_clusters`.

`solo` is the control that matters. Solo agents are single-agent operators — same
registry, same chain, same period, no fleet structure. If fleets are flagged
heavily and solo agents are spared, fleet structure specifically is the cause.
If both are flagged equally, infrastructure merge dominates and the paper should
lead with that framing instead.

## 9. The `->` verdict line

**[DIAGNOSTIC]** — states in plain English which framing the control panel
supports, so the reading is not left to the writer's optimism. One of:

- fleets flagged far above solo → *lead with fleet collapse*
- solo flagged comparably → *lead with infrastructure merge*
- neither clean → *report both, treat the difference as the effect size*

## Files `analyze` writes

| File | Contents |
|---|---|
| `results/analysis.json` | Everything above, machine-readable, with the config (secrets redacted) |
| `results/per_heuristic.csv` | §4 |
| `results/fpr_by_regime.csv` | §5 |
| `results/controls.csv` | §8 |
| `results/funder_taxonomy_summary.csv` | §1 |
| `results/mixed_bucket_audit.csv` | Largest `mixed` funders, for manual inspection |
| `results/threshold_sweep.csv` | FPR and TPR at every `k` from 2 to 50 — Figure 2 |
| `processed/funder_taxonomy.parquet` | Per-funder profile with `op_ratio` and `kind` |
| `processed/malicious_matched.parquet` | Size-matched Sybil sample, for fair cluster-size comparisons |

`analysis.json` also carries `no_safe_threshold`: `true` means no `k` in 2–50
achieved both low FPR and high TPR — i.e. the heuristic cannot separate benign
fleets from Sybils at any tuning. That is a strong, clean result no single number
could establish.

---

# `sybilfpr features`

## 1. `=== what actually separates the classes (single-feature AUC) ===`

**[PAPER]** — read this *before* the comparison below it. Columns: `feature`,
`auc`, `family`.

`auc` is how well that feature alone separates benign from Sybil, expressed as
distance from chance (0.5 = useless, 1.0 = perfect), direction ignored.

`family` says what kind of signal it is:

| Family | Meaning |
|---|---|
| `domain-driven` | Set by which chain and year the address lived on: `lifespan_days`, `n_tx`, `gap_median`, `gap_cv`, `n_counterparties` |
| `structure-of-interest` | `cluster_size` — the only feature encoding the Sybil hypothesis |
| `economic` | The proposed legitimacy signals |
| `circular` | `is_registered`, `has_bond`, `bond_amount` — partly definitional, since the benign set *is* the registry |

**Why this table exists.** In this design the class label and the domain label are
the same partition: every benign address is an Olas agent on Gnosis in 2024–25,
every malicious one a Hop farmer on Ethereum in 2021–22. A supervised score
cannot separate "detects Sybils" from "detects which chain and year this is", and
no re-weighting inside the dataset repairs collinear labels.

So the honest move is to show *where* the separation comes from. A high AUC on
`lifespan_days` is a statement about the collection window. A near-chance AUC on
`cluster_size` is the paper's actual finding: the structural signature the
heuristics rely on does not separate the classes.

## 2. The verdict line

**[PAPER]** — `CONFOUNDED` when a domain-driven feature exceeds 0.85 AUC on its
own. That means the classifier's headline score is an artefact of the domain gap,
and the Part 8 comparison cannot support a causal claim about legitimacy
features.

This is not a failure. It is a methodological finding about Sybil-detection
benchmarks: any cross-domain evaluation of this shape measures the domain gap
before it measures fraud, and most published ones do not check.

## 3. `=== structural vs legitimacy features (operator-grouped CV) ===`

Columns: `feature_set`, `n_features`, `FPR`, `TPR`, `AUC`, `n_folds`,
`circular_features`.

Three rows: structural only; structural + legitimacy; and the same plus the
circular registry features.

**When the verdict above says `CONFOUNDED`, these scores are not evidence about
legitimacy** and the stage prints a warning saying so. They are retained because
the *gap* between rows is still informative about the feature sets, and because
suppressing them would be worse than labelling them.

`n_folds` reflects `GroupKFold` grouped by operator: every one of an operator's
agents stays inside a single fold, so a model cannot score well by memorising a
fleet's siblings. Hop addresses group individually.

`circular_features` marks the row that includes registry membership and bonding.
Those are definitional for the benign set — only registered services can bond —
so the generalisable claim never rests on that row.

## 4. `=== ablation ===`

Columns: `removed`, `FPR`, `TPR`, `delta_FPR`. One legitimacy feature dropped per
row; `delta_FPR` is the change against the `(none)` baseline.

A large positive `delta_FPR` means that feature was carrying the work. All-zero
deltas mean the signals are redundant with each other, not that they are useless.

Same caveat as §3: interpretable only if the verdict is not `CONFOUNDED`.

## Files `features` writes

| File | Contents |
|---|---|
| `results/per_feature_auc.csv` | §1 |
| `results/feature_set_comparison.csv` | §3 |
| `results/ablation.csv` | §4 |
| `results/features.json` | All of it, plus `domain_confound` and an `interpretation` field stating the collinearity in full |
| `features/feature_matrix.parquet` | Per-address features with `y` and `operator`, for your own analysis |

---

# `sybilfpr figures`

Prints a dict of what rendered. `fig1` reports which operator was drawn and how
many agents it has; the rest report `ok` or a skip reason.

| File | What it shows | The point |
|---|---|---|
| `fig1_fleet_star.png` | One operator's agents around their shared funder | *This legitimate fleet looks exactly like a Sybil ring* — the most persuasive object in the paper |
| `fig2_sweep.png` | FPR and TPR against threshold `k` | No threshold separates them |
| `fig3_per_heuristic.png` | FPR (with clustered CI) and TPR per heuristic | All of them fail, not just one |
| `fig4_features.png` | Feature distributions, benign vs Sybil | Structural features overlap; economic ones separate |
| `fig5_before_after.png` | FPR/TPR per feature set | The proposed fix, subject to the confound caveat |

Figure 1's caption is the paper:

> Operator X: N agent instances funded from one treasury wallet. Every heuristic
> we audit classifies this as a Sybil ring. It is a registered, bonded,
> actively-operating agent service.

A figure reports `skipped:` with a reason when its input is missing — usually a
stage that has not run yet.

---

# The five numbers that go in the abstract

1. `share_multiagent_operators_single_funder` — that fleets *are* single-funder,
   which is what makes the collision real rather than hypothetical.
2. Address-level FPR with its clustered CI, for the shared-funder heuristic.
3. Operator-level FPR — the number a excluded company experiences.
4. The `fleet` vs `solo` contrast — what makes it causal rather than correlational.
5. `fleet, excl. largest` — what makes it robust.

---

# Robustness tables written by `sybilfpr analyze`

All use the same `--n-boot` as the main table and seed 42, the detectors fitted
for the main table, and the operator-clustered bootstrap on the control side.

| File | What it holds |
|---|---|
| `balanced_accuracy.csv` | **[PAPER]** Balanced accuracy and `FPR - TPR` per heuristic with 95% intervals. Operators and Hop reports are resampled independently. A heuristic is significantly below chance only if `ba_ci_hi < 0.5`. |
| `per_heuristic_excl_largest.csv` | **[PAPER]** The per-heuristic table with the largest operator removed, same denominators, plus balanced accuracy. If a conclusion flips here it rests on one operator. |
| `activity_conditional.csv` | **[PAPER]** H3 and H4 on addresses with at least one recorded transaction. `existing_flags` re-uses the main fit; `refit_active` re-fits on active addresses only. |
| `cluster_size_auc.csv` | **[PAPER]** Cluster-size AUC for three population choices. `auc_raw` keeps the direction (below 0.5: control clusters are larger); `auc_folded` is the distance from chance. |
| `solo_h1.csv` | **[PAPER]** The negative control's H1 rate over all single-agent addresses and over resolved ones, with intervals clustered by operator and by first funder. |
| `h1_excl_largest_seeds.csv` | **[CHECK]** The excl.-largest H1 interval at seeds 0, 1, 2, 3, 42. A claim about where a bound falls should hold at every seed. |
| `threshold_sweep_resolved.csv` | **[PAPER]** The H1 sweep on the resolved-funding basis, with and without the largest operator, next to the all-address sweep. |
| `regime_by_population.csv` | **[DIAGNOSTIC]** H1 flags by funding regime, separately for fleet and single-agent addresses. |

`analysis.json` also gains `largest_operator`, `activity_coverage`,
`operator_level_h1`, `sweep_summary`, `fig1_operator`, `registry_facts`,
`funding_profile` and `unresolved_addresses_in_funding_graph`.

`sybilfpr hop --offline` re-extracts the malicious set from the saved
`hop_issues.json` and `hop_issue_comments.json` without touching the network.
It can only shrink the set: a candidate with no earlier eligibility verdict is
counted in `hop_summary.json` (`n_unadjudicated_candidates_ignored`) and left out.
