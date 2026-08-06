# Datasheet — Legitimate Agent Fleet Benign Set

A datasheet for the released dataset, in the spirit of Gebru et al.,
*Datasheets for Datasets*.

**Status: template.** Every field marked `[fill in]` is populated by a real
collection run — the counts come from `results/*.json` and `results/*.csv`, and
`scripts/fill_datasheet.py` prints them in this document's order. Nothing here is
filled from the synthetic fixtures.

---

## Motivation

**Why was this dataset created?**
To provide the first labelled benign control set of legitimate multi-address AI
agent fleets, so that the false-positive rate of deployed Sybil-detection
heuristics can be measured rather than assumed. No such set existed; Sybil
detection research has had labelled *positives* and no verifiable negatives of
this shape.

**Who created it, and who funded the work?**
`[fill in]`

---

## Composition

**What does each instance represent?**
One agent wallet address registered to an Olas service, with its service id,
operator, service owner, fleet membership, first funder, first funding
timestamp, and behavioural summary.

**How many instances are there?**

| Quantity | Count |
|---|---|
| Services on chain | `[fill in]` |
| Services successfully read | `[fill in]` |
| Agent instance addresses | `[fill in]` |
| Distinct operators | `[fill in]` |
| Fleet addresses (operator runs ≥2) | `[fill in]` |
| Fleet operators | `[fill in]` |
| Solo addresses (negative control) | `[fill in]` |
| Largest single operator | `[fill in]` |
| Adjudicated Sybil addresses (positive class) | `[fill in]` |

**Is any information missing?**
Yes, and it is reported rather than imputed:

- Addresses with no resolvable first funder — funded outside the queried chains,
  or never funded. Coverage is reported in `results/funding_summary.json`.
- Agent instances with no recorded operator fall back to the service owner; the
  count is in `results/registry_summary.json`.
- Bond amounts are unavailable for registry versions that expose no bond
  function; those rows are zero, not null, and the affected version is named.

**Are the two classes disjoint?**
Checked explicitly. The overlap must be zero, and
`tests/test_pipeline.py::test_the_benign_and_malicious_sets_are_disjoint`
asserts it on every run.

---

## Collection

**Benign set.** Read directly from the Olas service registry contract via RPC,
with the ABI fetched from the block explorer so it matches deployed code.

| Field | Value |
|---|---|
| Chain | `[fill in]` (Gnosis = 100, Base = 8453) |
| Registry contract | `[fill in]` |
| Collection window | `[fill in]` |
| Block height at collection | `[fill in]` |
| RPC endpoint | `[fill in]` |

**Funding and behavioural data.** Etherscan V2 multichain API, `account` module.
Both `txlist` **and** `txlistinternal` are queried for every address and the
earliest inbound value transfer is taken — Olas funds agents from Gnosis Safes,
whose transfers are internal and invisible to `txlist` alone. Zero-value and
reverted transfers are excluded.

**Malicious set.** Issues labelled *Valid Report* in `hop-protocol/hop-airdrop`,
addresses extracted from bodies and comments with the issue number retained as
provenance, then filtered to those removed from the published eligibility list.

| Field | Value |
|---|---|
| Repository | `hop-protocol/hop-airdrop` |
| Label | `Valid Report` |
| Reports retrieved | `[fill in]` |
| Addresses mentioned | `[fill in]` |
| Removed from eligibility (labelled) | `[fill in]` |
| Still eligible (dropped) | `[fill in]` |
| Chains searched for funding | Ethereum (1), Arbitrum (42161), Optimism (10) |
| Funding coverage, per chain | `[fill in]` |

**Rate limiting.** All requests pass through a limiter set below the documented
free-tier ceiling. Throttled responses are retried with exponential backoff and
counted; the counts appear in each stage summary. A throttle is never recorded as
an absence of data.

---

## Preprocessing and filtering

Every filter, with the number of addresses it removed, is written to
`results/filter_log.csv` during the run.

| Filter | Applied by default | Removed |
|---|---|---|
| Deduplicate addresses, lowercase | yes | `[fill in]` |
| Service state must be `Deployed` | no (sensitivity arm) | `[fill in]` |
| Minimum service id (drops early test deployments) | no (sensitivity arm) | `[fill in]` |
| At least one on-chain transaction | no (sensitivity arm) | `[fill in]` |
| Largest-fleet exclusion | depends on the audit verdict | `[fill in]` |

**The largest-fleet audit.** One operator holds a large share of the benign set.
Because Olas pays rewards per service, this could be reward farming rather than a
real deployment, so it is audited explicitly before any result is reported.

| Field | Value |
|---|---|
| Funder | `[fill in]` |
| Addresses | `[fill in]` |
| Verdict | `[fill in]` (`legitimate` / `reward_farming` / `ambiguous`) |
| Dormant fraction, this fleet vs rest | `[fill in]` |

Headline results are reported with and without this fleet regardless of verdict.

---

## Uses

**What is it for?**
Measuring false-positive rates of Sybil-detection heuristics against
legitimate multi-address agent fleets; studying the structural collision between
fleet architecture and Sybil signatures; developing legitimacy features that
separate the two.

**What should it not be used for?**

- **Not a purity guarantee.** These addresses are *credibly* benign — publicly
  declared, bonded, persistent, verifiably operating — not *provably* benign. Any
  contamination biases measured FPR downward, so estimates are conservative.
- **Not a general Sybil benchmark.** The positive class is airdrop farmers from a
  different chain and era. That domain shift is the object of study, not a
  property to be ignored; see `docs/METHODS.md` §3.2.
- **Not a deployment blocklist.** Nothing here should be used to exclude any
  address from anything. The paper's entire point is that such exclusions are
  currently wrong.

---

## Distribution and maintenance

**What is released?**
The benign address set with service ids, operators and fleet labels; the
adjudicated malicious address list with issue provenance; all filtering criteria
as executable code; this datasheet; pinned dependency versions.

All of it derives from public chain data and public GitHub issues.

**Ethics.** The benign addresses are those of businesses that *chose* to register
publicly, on-chain, under a persistent identity. The malicious addresses were
published by the Hop project itself as part of its airdrop adjudication. No
private information is collected, and no attempt is made to deanonymise any
operator.

**Maintenance.** `[fill in — contact, versioning policy, update cadence]`

---

## Known gaps

- Single-chain primary collection. A second chain would strengthen external
  validity; the pipeline is chain-parameterised for exactly that.
- Behavioural summaries cap at 1,000 transactions per address, so very active
  addresses are truncated. This affects `n_tx` and `gap_cv` for a small
  minority — the affected count is `[fill in]`.
- Bond amounts are per (operator, service) pair; where one operator runs many
  services the per-address attribution takes the maximum over the address's
  service.
- The funder taxonomy thresholds (`op_ratio > 0.8`, ≥5 operators) are judgement
  calls. They are parameters, recorded in `results/analysis.json`, and the
  `mixed` bucket is listed in `results/mixed_bucket_audit.csv` for manual review.
