"""Generate the six notebooks from a single source of truth.

The notebooks are thin drivers over ``sybilfpr`` rather than copies of the
analysis. Keeping the logic in the package means the tests cover what the
notebooks run; keeping the notebooks means the workflow stays inspectable step
by step, and Colab sessions can be restarted without losing work.

Run: ``python scripts/make_notebooks.py``
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks"

BOILERPLATE = '''\
# --- Colab setup (skip locally) -------------------------------------------
# from google.colab import drive; drive.mount('/content/drive')
# !pip install -q git+https://github.com/cyn3a/sybil-fpr-detection

import os
from sybilfpr.config import Config

# On Colab, point BASE at Drive so a disconnect never loses collected data:
#   BASE = '/content/drive/MyDrive/sybil_fpr_paper'
BASE = os.environ.get("SYBILFPR_BASE", "data")

config = Config.load(base=BASE).ensure_dirs()
print(config.chain_name, config.base)
'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.rstrip().splitlines(True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS: dict[str, list[dict]] = {}

# ---------------------------------------------------------------- 01
NOTEBOOKS["01_find_registry.ipynb"] = [
    md(
        """# 01 — Locate the registry and pick a chain

**Goal:** find the Olas service registry contract, fetch its ABI from the
explorer, and choose the chain with the most agent instances.

**Do not trust a registry address anyone hands you, including this notebook.**
Verify it two ways:

1. Open a service on `registry.olas.network` and follow the link to the block
   explorer. The contract it points at is the registry.
2. Cross-check against the deployment addresses in the
   `valory-xyz/autonolas-registries` repository.

Then confirm on the explorer that it is a verified contract named something
like `ServiceRegistry` or `ServiceRegistryL2`.
"""
    ),
    code(BOILERPLATE),
    code(
        '''\
from sybilfpr.explorer import Explorer
from sybilfpr.registry import ServiceRegistry

config.registry_address = "0xPASTE_THE_ADDRESS_YOU_VERIFIED"
explorer = Explorer(config)

abi = explorer.get_abi(config.registry_address)
print(sorted(f["name"] for f in abi if f.get("type") == "function"))
'''
    ),
    md(
        """Look at that list carefully. You are hunting for `totalSupply`,
`getService`, `getAgentInstances`, `mapAgentInstanceOperators`, `ownerOf` and
something bond-shaped. Names differ between contract versions — the package
resolves them against the ABI it actually fetched rather than hard-coding any,
and the next cell prints what it chose."""
    ),
    code(
        '''\
registry = ServiceRegistry(config.registry_address, abi, config.rpc_url, explorer.limiter)

for role in ("total", "service", "instances", "operator", "owner", "bond"):
    print(f"{role:10s} -> {registry.resolve(role).name}")

print("\\ntotal services:", registry.total_services())
'''
    ),
    md(
        """## Go/no-go checkpoint

| Services | What to do |
|---|---|
| Several hundred+ | Proceed |
| ~100–300 | Proceed, and collect a second chain |
| Under ~50 | Try another chain |

Run the cell below on Gnosis (100), Base (8453) and Ethereum (1), and pick the
biggest. If two are close, do the larger as primary and the other as a
replication study — a replication makes the paper stronger."""
    ),
    code(
        '''\
from sybilfpr.config import GNOSIS, BASE_CHAIN, ETHEREUM, DEFAULT_RPCS

for chain_id in (GNOSIS, BASE_CHAIN, ETHEREUM):
    print(chain_id, "-> set config.chain_id / config.rpc_url and re-run the cells above")
    print("   default rpc:", DEFAULT_RPCS.get(chain_id, "(supply your own)"))
'''
    ),
    md(
        """Before looping over every service, print one raw record and compare it
to the ABI. Ten minutes here saves a day of confusion."""
    ),
    code(
        '''\
print(registry.get_service(1))
print(registry.get_agent_instances(1))
'''
    ),
]

# ---------------------------------------------------------------- 02
NOTEBOOKS["02_benign_set.ipynb"] = [
    md(
        """# 02 — Build the benign set

Pull every service, its agent instances, the operator behind each instance, and
the service owner. Then define fleets **by operator**.

## Why operator, not service

A service-level filter (`n_instances >= 2`) keeps only 32 of 1,862 addresses,
because Olas services are typically single-instance while one operator runs many
of them. The operator is the economic actor whose agents share a treasury, a
deployment moment and a codebase — so the operator is the unit a shared-funder
heuristic actually collapses.

Nothing is discarded. Single-agent operators become the `solo` **negative
control**.
"""
    ),
    code(BOILERPLATE),
    code(
        '''\
from sybilfpr import pipeline

# Collect from chain (resumable — just re-run if the session drops).
pipeline.stage_registry(config)
'''
    ),
    code(
        '''\
summary = pipeline.stage_benign(config)
summary
'''
    ),
    md(
        """## Checkpoint

| Benign addresses | Verdict |
|---|---|
| 300+ | Strong |
| 100–300 | Usable — report confidence intervals, consider a second chain |
| Under 100 | Too weak for percentage claims |

## Rehearse the defence now

*"How do you know these are legitimate?"*

1. **Public declaration** — registered on-chain with a persistent identity, the
   opposite of what a Sybil attacker wants.
2. **Financial bond** — real money locked. Sybil economics need near-zero cost
   per identity; bonding destroys that.
3. **Declared, verifiable purpose** — and you can watch it happen on-chain.
4. **Persistence** — continuous operation, not a burst around a reward event.

And the honest limit: we cannot prove no registered service is malicious. We can
show these fleets have properties structurally opposite to Sybil economics, and
we report every filter we applied."""
    ),
    code(
        '''\
import pandas as pd

benign = pd.read_parquet(config.processed("benign_set.parquet"))
print(benign.groupby("is_fleet").size())
print(benign[benign.is_fleet].groupby("operator").size().sort_values(ascending=False).head(10))
'''
    ),
]

# ---------------------------------------------------------------- 03
NOTEBOOKS["03_malicious_set.ipynb"] = [
    md(
        """# 03 — Build the malicious set

There is no CSV. The labels live in the `hop-protocol/hop-airdrop` issue
tracker, in issues a reviewer tagged **Valid Report**.

Two stages, and the second is what makes the label strong:

1. Extract every address mentioned in a validated report. This over-collects —
   bodies also contain contract addresses, exchange wallets and reporters' own
   wallets.
2. Keep only those **subsequently removed from the eligibility list**. Reported
   *and* removed means a human accepted the report and the project acted on it
   financially.

Get a fine-grained GitHub token first (no scopes needed for a public repo). It
lifts the limit from 60 to 5,000 requests an hour.
"""
    ),
    code(BOILERPLATE),
    code(
        '''\
from sybilfpr import pipeline

# export GITHUB_TOKEN=... before starting, or set config.github_token here
summary = pipeline.stage_hop(config)
summary
'''
    ),
    md(
        """## The domain-shift objection, handled head-on

Your Sybils are airdrop farmers; your benign set is AI agent fleets. A reviewer
will spot that immediately. Say this:

> Labeled Sybil data for agent economies does not exist. We therefore use
> airdrop-farming Sybils as the positive class, matching the source domain of the
> heuristics under audit — these heuristics were developed on airdrop data and
> are now applied to agent economies. Our contribution is precisely to show that
> this transfer is unsafe.

The domain shift stops being a weakness and becomes the argument.

Two rules follow, and the package enforces both:

1. **Never merge the two funding graphs.** Cluster within each population.
2. **Match sample sizes** before comparing cluster-size distributions."""
    ),
    code(
        '''\
import pandas as pd
from sybilfpr.benign import check_overlap

benign = pd.read_parquet(config.processed("benign_set.parquet"))
malicious = pd.read_parquet(config.processed("malicious_set.parquet"))
print("overlap:", len(check_overlap(benign, malicious)))   # must be 0
'''
    ),
]

# ---------------------------------------------------------------- 04
NOTEBOOKS["04_funding_data.ipynb"] = [
    md(
        """# 04 — Collect the funding data ⚠️

The slow stage, and the one where a mistake is most expensive.

## The mistake everyone makes

Blockchains move money two ways:

| Type | What it is | Endpoint |
|---|---|---|
| Normal transaction | a wallet sends directly | `txlist` |
| Internal transaction | a **contract** moves money | `txlistinternal` |

**Olas services fund their agents from Gnosis Safes, which are contracts.** Query
only `txlist` and you miss the funding entirely, conclude that Olas agents have
no common funder, and silently invert the paper's result.

`Explorer.first_inbound` queries both and takes whichever came first. It also
distinguishes a throttled response from a genuinely empty one — both arrive as
`status: "0"`, and conflating them records live addresses as unfunded.

## Budget

Two calls per address, ~3/sec. 1,862 benign addresses ≈ 21 minutes; 5,700 Hop
addresses across three chains ≈ 3 hours. Everything is resumable: if the session
drops, re-run the cell.
"""
    ),
    code(BOILERPLATE),
    code(
        '''\
from sybilfpr import pipeline

pipeline.stage_funding(config)          # all 1,862 — solo agents are the control
'''
    ),
    code(
        '''\
pipeline.stage_hop_funding(config)      # multi-chain: L1, then Arbitrum, Optimism
'''
    ),
    md(
        """## The check the whole paper rests on

`share_multiagent_operators_single_funder` — the fraction of multi-agent
operators whose agents all trace back to one funder. If that number is high, the
shared-funder heuristic collapses each operator into one accused ring, and every
member is a false positive waiting to happen.

**If it comes out near zero, stop.** Most likely you missed internal
transactions. Second most likely, the agent-instance field positions were
misread. Investigate before proceeding — do not reframe around a bug."""
    ),
    code(
        '''\
import json
print(json.loads((config.results("funding_summary.json")).read_text()))
'''
    ),
]

# ---------------------------------------------------------------- 05
NOTEBOOKS["05_heuristics_and_fpr.ipynb"] = [
    md(
        """# 05 — Run the detectors and measure the FPR ⭐

The headline. Everything before this was setup.

|  | Detector says Sybil | Detector says clean |
|---|---|---|
| **Actually benign (Olas)** | **False Positive** ← the harm | True Negative |
| **Actually Sybil** | True Positive | False Negative |

Four things this stage does that a naive evaluation does not:

1. **Two FPRs** — fleet collapse and infrastructure merge reported apart.
2. **Clustered bootstrap** — 648 addresses are ~70 independent observations.
3. **Operator-level FPR** — one flagged wallet taints a whole operator.
4. **Controls** — solo agents as the negative control, plus exclusion arms.

It also runs the **largest-fleet audit** first, because that result can move
addresses out of the benign set and it blocks everything downstream.
"""
    ),
    code(BOILERPLATE),
    code(
        '''\
from sybilfpr import pipeline

results = pipeline.stage_analyze(config, k=5, n_boot=10000)
'''
    ),
    md(
        """## Reading the largest-fleet audit

One operator holds hundreds of single-instance services. Olas pays staking
rewards *per service*, so this could be reward farming rather than a real
deployment.

| Observation | Verdict | Action |
|---|---|---|
| Activity comparable to the rest | legitimate | Keep. This is Figure 1. |
| Mostly dormant | reward_farming | Exclude, and document as a finding. |
| In between | ambiguous | Sensitivity analysis. |

Either outcome is publishable — a dormant fleet means you found a Sybil inside
your own benign set, and the filter that removes it becomes a legitimacy
feature. **Report headline results with and without this fleet regardless.**

## Reading the controls

Fleets flagged heavily while solo agents are spared isolates fleet structure as
the cause — the clean result. Solo agents flagged just as heavily means
infrastructure merge dominates, and the paper should lead with that framing.
`results["control_reading"]` states which of these the data supports."""
    ),
    code(
        '''\
import pandas as pd

print(results["control_reading"])
display(pd.read_csv(config.results("per_heuristic.csv")))
display(pd.read_csv(config.results("fpr_by_regime.csv")))
display(pd.read_csv(config.results("controls.csv")))
'''
    ),
    md(
        """## If the FPR comes out LOW

Don't panic, and don't massage the data.

1. **Bug check first** — internal transactions again. Re-run notebook 04's check.
2. Maybe Olas funding really is more decentralised than expected. That is itself
   a finding: *agent fleets are structurally more diverse than assumed*.
3. Then pivot to a conditional framing: *under what fleet architectures do these
   heuristics fail?*

Genuine negative results are fine. Fabricated positive ones end careers."""
    ),
]

# ---------------------------------------------------------------- 06
NOTEBOOKS["06_legitimacy_features.ipynb"] = [
    md(
        """# 06 — The fix, and the figures

You have shown the problem. Now show it is fixable — that turns a complaint into
a contribution.

**Design principle:** the audited heuristics all measure *structure*, and
structure is identical for honest fleets and Sybil rings. So measure **economics
and outcomes** instead — signals that are cheap for honest fleets and expensive
for Sybils.

| Feature | Why a Sybil cannot fake it cheaply |
|---|---|
| Bonded capital | Sybil economics need near-zero cost per identity |
| Earned revenue | Farmers only spend to qualify; services get paid |
| Counterparty growth | Farmers work a fixed target list |
| Persistence | The defining farmer behaviour is vanishing |

**Two cautions.** `is_registered`, `has_bond` and `bond_amount` are partly
circular — the benign set is *defined* by registry membership, and only
registered services can bond. They are reported separately, and the generalisable
claim rests on the economic features alone.

Cross-validation folds are grouped by **operator**: fleet members are
near-identical, and a random split puts siblings in both train and test.
"""
    ),
    code(BOILERPLATE),
    code(
        '''\
from sybilfpr import pipeline

features = pipeline.stage_features(config)
'''
    ),
    code(
        '''\
import pandas as pd

display(pd.read_csv(config.results("feature_set_comparison.csv")))
display(pd.read_csv(config.results("ablation.csv")))
'''
    ),
    md(
        """## The five figures

1. A real fleet's funding star — *"this legitimate fleet looks exactly like a
   Sybil ring"*. Make this Figure 1; it does the most persuasive work.
2. FPR and TPR vs threshold `k` — no threshold separates them.
3. FPR per heuristic — all of them fail, not just one.
4. Feature distributions — structural overlap, economic separation.
5. Before/after FPR — the fix works.

Figure 1's caption is the paper:

> Operator X: N agent instances funded from one treasury wallet. Every heuristic
> we audit classifies this as a Sybil ring. It is a registered, bonded,
> actively-operating agent service."""
    ),
    code(
        '''\
from sybilfpr import figures

figures.build_all(config)
'''
    ),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        path = OUT / name
        path.write_text(json.dumps(notebook(cells), indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}  ({len(cells)} cells)")


if __name__ == "__main__":
    main()
