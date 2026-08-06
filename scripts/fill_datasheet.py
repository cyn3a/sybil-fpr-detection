"""Print the datasheet's `[fill in]` values from a completed run.

    python scripts/fill_datasheet.py --base data

Reads the JSON and CSV artefacts the pipeline stages write and prints them in
DATASHEET.md's order, so the document can be filled in without hand-copying
numbers out of notebook output. Refuses to read a synthetic run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MISSING = "(not collected — run the stage that produces it)"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def get(data: dict, *keys, default=MISSING):
    for key in keys:
        if key in data:
            return data[key]
    return default


def section(title: str) -> None:
    print(f"\n## {title}\n")


def row(label: str, value) -> None:
    print(f"  {label:52s} {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="data", help="data directory")
    args = parser.parse_args()

    base = Path(args.base)
    results = base / "results"
    if not results.exists():
        print(f"no results in {results} — run the pipeline first")
        return 1

    if (base / "raw" / "synthetic_manifest.json").exists():
        print(
            "REFUSING: this run contains synthetic fixtures. The datasheet "
            "documents real collected data only.\n"
            "Point --base at a directory built by the real collection stages."
        )
        return 2

    registry = load_json(results / "registry_summary.json")
    benign = load_json(results / "benign_summary.json")
    funding = load_json(results / "funding_summary.json")
    hop = load_json(results / "hop_summary.json")
    hop_funding = load_json(results / "hop_funding_summary.json")
    analysis = load_json(results / "analysis.json")

    section("Composition")
    row("Services on chain", get(registry, "total_services"))
    row("Services successfully read", get(registry, "services_collected"))
    row("Agent instance addresses", get(benign, "n_addresses"))
    row("Distinct operators", get(benign, "n_operators"))
    row("Fleet addresses (operator runs >=2)", get(benign, "n_fleet_addresses"))
    row("Fleet operators", get(benign, "n_fleet_operators"))
    row("Solo addresses (negative control)", get(benign, "n_solo_addresses"))
    row("Largest single operator", get(benign, "fleet_size_max"))
    row("Adjudicated Sybil addresses", get(hop, "n_malicious"))

    section("Collection")
    row("Chain", get(analysis.get("config", {}), "chain_id"))
    row("Registry contract", get(registry, "registry"))
    row("Explorer calls (registry stage)", get(registry, "explorer_stats"))
    row("Explorer calls (funding stage)", get(funding, "explorer_stats"))
    row("First-funder coverage", get(funding, "coverage"))
    row("Multi-agent operators sharing one funder",
        get(funding, "share_multiagent_operators_single_funder"))

    section("Malicious set")
    row("Reports retrieved", get(hop, "n_reports"))
    row("Addresses mentioned", get(hop, "n_addresses_mentioned"))
    row("Removed from eligibility (labelled)", get(hop, "n_removed_from_eligibility"))
    row("Still eligible (dropped)", get(hop, "n_still_eligible_dropped"))
    row("Funding coverage", get(hop_funding, "coverage"))
    row("Coverage per chain", get(hop_funding, "per_chain"))

    section("Filtering")
    filter_log = results / "filter_log.csv"
    if filter_log.exists():
        print(pd.read_csv(filter_log).to_string(index=False))
    else:
        print(f"  {MISSING}")

    section("Largest-fleet audit")
    audit = analysis.get("large_fleet_audit", {})
    row("Funder", get(audit, "funder"))
    row("Addresses", get(audit, "n_addresses"))
    row("Verdict", get(audit, "verdict"))
    row("Dormant fraction, this fleet", get(audit, "zero_activity_in_fleet"))
    row("Dormant fraction, rest", get(audit, "zero_activity_elsewhere"))

    section("Taxonomy thresholds")
    row("op_ratio cutoff", get(analysis.get("taxonomy_thresholds", {}), "op_ratio_infra"))
    row("minimum operators", get(analysis.get("taxonomy_thresholds", {}),
                                 "min_operators_infra"))

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
