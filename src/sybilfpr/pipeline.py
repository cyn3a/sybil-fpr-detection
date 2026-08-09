"""Pipeline stages, in the order the guide runs them.

Collection stages touch the network and are resumable; analysis stages are pure
functions of what is on disk and can be re-run freely.

    registry      chain    services, agent instances, operators, owners, bonds
    funding       chain    first funder + activity for every benign address
    hop           github   validated Sybil reports -> adjudicated malicious set
    hop-funding   chain    first funder for the malicious set, multi-chain
    benign        offline  fleet definition, filters, negative control
    analyze       offline  taxonomy, heuristics, FPR, controls        <- headline
    features      offline  legitimacy features, grouped CV, ablation
    figures       offline  the five figures
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

import pandas as pd
from tqdm import tqdm

from . import benign as benign_mod
from . import evaluation, funders, heuristics, hop, legitimacy, registry as registry_mod
from .config import Config
from .explorer import Explorer
from .storage import (
    describe_failure,
    load_progress,
    read_parquet_or_die,
    resumable_map,
    save_progress,
    write_json,
)


def _bar(desc: str) -> Callable[[Iterable], Iterable]:
    return lambda it: tqdm(it, desc=desc)


def _usable_funding(frame: pd.DataFrame, stage: str) -> bool:
    """Is this funding table good enough to cluster on?

    A stage whose fetches all failed leaves a table of ``(key, error)`` rows.
    Downstream that has to become a loud, actionable warning and a reduced
    analysis - not a stack trace after the expensive stages have already run.
    """
    if not len(frame):
        print(f"\nNOTE: no data from `sybilfpr {stage}` — continuing without it.")
        return False
    if "first_funder" not in frame.columns:
        print(
            f"\nWARNING: `sybilfpr {stage}` produced no usable funding data — every "
            f"fetch failed.\n  {describe_failure(frame)}\n"
            f"  Continuing with false-positive rates only; TPR and the Sybil-recall "
            f"columns will be absent.\n"
            f"  Fix the cause and re-run `sybilfpr {stage}` — failed rows are "
            f"retried automatically."
        )
        return False
    covered = frame.first_funder.notna().mean()
    if covered == 0:
        print(
            f"\nWARNING: `sybilfpr {stage}` resolved a funder for 0 addresses. "
            f"Continuing without it."
        )
        return False
    return True


# ------------------------------------------------------------------ registry


def stage_registry(config: Config, limit: int | None = None) -> dict[str, Any]:
    """Pull the registry: services, instances, operators, owners, bonds."""
    config.ensure_dirs()
    explorer = Explorer(config)
    reg = registry_mod.ServiceRegistry.from_config(config, explorer)

    total = reg.total_services()
    print(f"registry {config.registry_address} on chain {config.chain_name}: "
          f"{total} services")
    print("resolved ABI functions:")
    for role in ("total", "service", "instances", "operator", "owner", "bond"):
        try:
            print(f"  {role:10s} -> {reg.resolve(role).name}")
        except registry_mod.RegistryFunctionMissing as exc:
            print(f"  {role:10s} -> MISSING ({exc})")

    services = registry_mod.collect_services(
        reg, total=limit or total, progress=_bar("services")
    )
    save_progress(services, config.raw("olas_services.parquet"))

    addresses = sorted(
        {a for row in services.dropna(subset=["instances"]).instances for a in row}
    )
    operators = resumable_map(
        addresses,
        lambda a: {"address": a, "operator": reg.get_operator(a)},
        config.raw("operators.parquet"),
        progress=_bar("operators"),
    )

    service_ids = sorted(services.service_id.unique().tolist())
    resumable_map(
        service_ids,
        lambda s: {"service_id": int(s), "service_owner": reg.get_owner(int(s))},
        config.raw("service_owners.parquet"),
        key="service_id",
        progress=_bar("owners"),
    )

    pairs = (
        operators.merge(
            _address_service_map(services), on="address", how="left"
        )
        .dropna(subset=["operator", "service_id"])[["operator", "service_id"]]
        .drop_duplicates()
    )
    bonds = registry_mod.collect_bonds(
        reg,
        list(pairs.itertuples(index=False, name=None)),
        progress=_bar("bonds"),
    )
    save_progress(bonds, config.raw("bonds.parquet"))

    summary = {
        "chain": config.chain_name,
        "registry": config.registry_address,
        "total_services": total,
        "services_collected": int(len(services)),
        "service_errors": int(services.get("error", pd.Series(dtype=object)).notna().sum()),
        "agent_addresses": len(addresses),
        "operators_resolved": int(operators.operator.notna().sum()),
        "explorer_stats": explorer.stats.as_dict(),
    }
    write_json(summary, config.results("registry_summary.json"))
    print(json.dumps(summary, indent=2))
    return summary


def _address_service_map(services: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in services.dropna(subset=["instances"]).itertuples():
        for address in r.instances:
            rows.append({"address": str(address).lower(), "service_id": int(r.service_id)})
    return pd.DataFrame(rows).drop_duplicates("address")


# -------------------------------------------------------------------- benign


def stage_benign(config: Config, min_fleet_size: int = 2) -> dict[str, Any]:
    """Assemble the benign set and split fleet vs solo (Changes 1-2)."""
    services = read_parquet_or_die(config.raw("olas_services.parquet"), "registry")
    operators = load_progress(config.raw("operators.parquet"))
    owners = load_progress(config.raw("service_owners.parquet"))

    flat = benign_mod.flatten_services(services)
    with_ops = benign_mod.attach_operators(flat, operators, owners)
    benign = benign_mod.define_fleets(with_ops, min_fleet_size=min_fleet_size)

    log = benign_mod.FilterLog()
    log.record("all registry agent instances", len(flat), len(benign), "no rows dropped")
    save_progress(benign, config.processed("benign_set.parquet"))
    log.to_frame().to_csv(config.results("filter_log.csv"), index=False)

    summary = benign_mod.fleet_summary(benign)
    write_json(summary, config.results("benign_summary.json"))
    print(json.dumps(summary, indent=2))

    if summary["n_addresses"] < 100:
        print("\nWARNING: fewer than 100 benign addresses. Guide 3.7 — too weak "
              "for percentage claims. Add another chain or reframe as a case study.")
    return summary


# ------------------------------------------------------------------- funding


def stage_funding(
    config: Config, include_activity: bool = True, workers: int = 1
) -> dict[str, Any]:
    """First funder and behaviour for every benign address (Part 4).

    All 1,862 registry addresses, not just the fleet ones — the solo agents are
    the negative control and need the same data.
    """
    config.require("etherscan_key")
    benign = read_parquet_or_die(config.processed("benign_set.parquet"), "benign")
    explorer = Explorer(config)
    addresses = sorted(set(benign.address))

    def fetch_funder(address: str) -> dict[str, Any]:
        funder, ts = explorer.first_inbound(address)
        return {"address": address, "first_funder": funder, "first_funded_ts": ts}

    first_funders = resumable_map(
        addresses,
        fetch_funder,
        config.raw("first_funders.parquet"),
        progress=_bar("first funders"),
        workers=workers,
    )

    if include_activity:
        resumable_map(
            addresses,
            explorer.activity_summary,
            config.raw("activity.parquet"),
            progress=_bar("activity"),
            workers=workers,
        )

    coverage = funders.coverage_report(first_funders)
    merged = benign.merge(first_funders, on="address", how="left")
    checks = funders.shared_funder_checks(merged)
    summary = {**coverage, **checks, "explorer_stats": explorer.stats.as_dict()}
    write_json(summary, config.results("funding_summary.json"))
    print(json.dumps(summary, indent=2))

    single = checks.get("share_multiagent_operators_single_funder")
    if single is not None and single == single and single < 0.2:
        print(
            "\nWARNING: multi-agent operators rarely share a funder. Before "
            "believing this, check that internal transactions were queried "
            "(guide 4.3) — Olas funds agents from Gnosis Safes, which are "
            "contracts, so their transfers never appear in txlist."
        )
    return summary


# ----------------------------------------------------------------------- hop


def stage_hop(config: Config) -> dict[str, Any]:
    """Extract and adjudicate the malicious set from GitHub (Change 6)."""
    config.ensure_dirs()
    client = hop.GitHubClient(config.github_token)
    if not config.github_token:
        print("no GITHUB_TOKEN set — unauthenticated limit is 60 requests/hour")

    issues = hop.fetch_validated_reports(client)
    print(f"{len(issues)} validated reports")
    write_json(issues, config.raw("hop_issues.json"))

    reported = hop.extract_reported_addresses(
        client, issues, progress=_bar("reports")
    )
    save_progress(reported, config.raw("hop_reported_addresses.parquet"))

    eligible = hop.load_eligible_addresses()
    adjudicated = hop.adjudicate(reported, eligible)
    save_progress(adjudicated, config.raw("hop_adjudicated.parquet"))

    malicious = hop.build_malicious_set(adjudicated)
    save_progress(malicious, config.processed("malicious_set.parquet"))

    summary = hop.adjudication_summary(adjudicated)
    summary["n_eligible_list"] = len(eligible)
    summary["n_malicious"] = int(len(malicious))
    write_json(summary, config.results("hop_summary.json"))
    print(json.dumps(summary, indent=2))
    return summary


def stage_hop_funding(
    config: Config, include_activity: bool = True, workers: int = 1
) -> dict[str, Any]:
    """First funder for the malicious set, across L1 and rollups (Change 7)."""
    config.require("etherscan_key")
    malicious = read_parquet_or_die(config.processed("malicious_set.parquet"), "hop")
    explorer = Explorer(config)
    chains = config.hop_chains

    rows = resumable_map(
        sorted(set(malicious.address)),
        lambda a: explorer.first_inbound_multichain(a, chains),
        config.raw("hop_first_funders.parquet"),
        progress=_bar("hop funders"),
        workers=workers,
    )

    if include_activity:
        primary = chains[0]
        resumable_map(
            sorted(set(malicious.address)),
            lambda a: explorer.activity_summary(a, chain_id=primary),
            config.raw("hop_activity.parquet"),
            progress=_bar("hop activity"),
            workers=workers,
        )

    summary = funders.coverage_report(rows)
    # Report the chains the *data* came from, not the chains this invocation was
    # configured for. The checkpoint accumulates across runs, so a config edited
    # between runs would otherwise misreport provenance - and per-chain coverage
    # is exactly what the datasheet has to state.
    summary["chains_configured_this_run"] = list(chains)
    if "chains_searched" in rows.columns:
        searched = set()
        for value in rows.chains_searched.dropna():
            searched.update(int(c) for c in str(value).split(",") if c)
        summary["chains_searched_in_data"] = sorted(searched)
    summary["explorer_stats"] = explorer.stats.as_dict()
    write_json(summary, config.results("hop_funding_summary.json"))
    print(json.dumps(summary, indent=2))

    if summary["coverage"] < 0.8:
        print("\nWARNING: coverage below 80% even across rollups. Document which "
              "chains were queried and the coverage from each.")
    return summary


# ----------------------------------------------------------------- analysis


def load_analysis_inputs(config: Config) -> dict[str, pd.DataFrame]:
    """Everything the analysis stages read, in one place."""
    benign = read_parquet_or_die(config.processed("benign_set.parquet"), "benign")
    first_funders = read_parquet_or_die(config.raw("first_funders.parquet"), "funding")
    activity = load_progress(config.raw("activity.parquet"))
    malicious = load_progress(config.processed("malicious_set.parquet"))
    hop_ff = load_progress(config.raw("hop_first_funders.parquet"))
    hop_act = load_progress(config.raw("hop_activity.parquet"))
    return {
        "benign": benign,
        "first_funders": first_funders,
        "activity": activity,
        "malicious": malicious,
        "hop_first_funders": hop_ff,
        "hop_activity": hop_act,
    }


def build_merged(config: Config, data: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Benign set joined to its funding data and tagged with funder regime."""
    data = data or load_analysis_inputs(config)
    merged = data["benign"].merge(data["first_funders"], on="address", how="left")
    profile = funders.build_funder_taxonomy(merged)
    save_progress(profile, config.processed("funder_taxonomy.parquet"))
    return funders.tag_addresses(merged, profile)


def stage_analyze(
    config: Config, k: int = 5, n_boot: int = 10000, size_basis: str = "component"
) -> dict[str, Any]:
    """The headline: taxonomy, fleet audit, heuristics, FPR, controls."""
    data = load_analysis_inputs(config)
    merged = build_merged(config, data)
    profile = pd.read_parquet(config.processed("funder_taxonomy.parquet"))

    results: dict[str, Any] = {"config": config.redacted(), "k": k}

    # --- Change 5: funder taxonomy
    summary = funders.taxonomy_summary(profile)
    summary.to_csv(config.results("funder_taxonomy_summary.csv"), index=False)
    results["taxonomy"] = summary.to_dict("records")
    results["taxonomy_thresholds"] = {
        "op_ratio_infra": profile.attrs.get("op_ratio_infra"),
        "min_operators_infra": profile.attrs.get("min_operators_infra"),
    }
    mixed = funders.audit_mixed_bucket(profile)
    mixed.to_csv(config.results("mixed_bucket_audit.csv"), index=False)
    print("\n=== funder taxonomy ===")
    print(summary.to_string(index=False))

    # --- 4.7 sanity checks
    results["shared_funder_checks"] = funders.shared_funder_checks(merged)
    print("\n=== shared-funder checks ===")
    print(json.dumps(results["shared_funder_checks"], indent=2))

    # --- Change 3: verify the largest fleet before writing anything
    big_funder = None
    if len(data["activity"]):
        try:
            verdict = funders.verify_large_fleet(merged, data["activity"])
            big_funder = verdict.funder
            results["large_fleet_audit"] = {
                "funder": verdict.funder,
                "n_addresses": verdict.n_addresses,
                "verdict": verdict.verdict,
                "zero_activity_in_fleet": verdict.zero_activity_in_fleet,
                "zero_activity_elsewhere": verdict.zero_activity_elsewhere,
                "comparison": verdict.comparison.to_dict(),
                **verdict.detail,
            }
            print("\n=== largest-fleet audit (Change 3) ===")
            print(verdict)
            if verdict.verdict == "reward_farming":
                print(
                    "\nVERDICT: reward farming. These addresses are Sybils inside "
                    "the benign set — exclude them, document the exclusion as a "
                    "finding, and use the filter as a legitimacy feature."
                )
        except ValueError as exc:
            results["large_fleet_audit"] = {"error": str(exc)}

    # --- detectors, one per population (never a merged funding graph)
    benign_detectors = heuristics.build_detectors(
        merged, data["activity"], k=k, size_basis=size_basis
    )
    malicious_detectors = None
    malicious = data["malicious"]
    if len(malicious) and _usable_funding(data["hop_first_funders"], "hop-funding"):
        hop_merged = malicious.merge(data["hop_first_funders"], on="address", how="left")
        malicious_detectors = heuristics.build_detectors(
            hop_merged, data["hop_activity"], k=k, size_basis=size_basis
        )
        # Evaluate against the funding-joined frame, not the bare label list:
        # per_heuristic_table needs first_funder to tell "clean" from
        # "unresolvable" (see its docstring).
        malicious = hop_merged
        # Cluster size scales with population size, so compare like with like.
        matched = hop.matched_sample(malicious, n=int(merged.is_fleet.sum()))
        save_progress(matched, config.processed("malicious_matched.parquet"))
        results["matched_sample_n"] = int(len(matched))

    fleet, solo = benign_mod.split_fleet_solo(merged)
    results["fleet_summary"] = benign_mod.fleet_summary(merged)

    # --- per-heuristic FPR, with clustered CIs and operator-level rates
    table = evaluation.per_heuristic_table(
        benign_detectors, fleet, malicious_detectors, malicious, n_boot=n_boot // 5
    )
    table.to_csv(config.results("per_heuristic.csv"), index=False)
    results["per_heuristic"] = table.to_dict("records")
    print("\n=== FPR per heuristic (fleet addresses) ===")
    print(table.to_string(index=False))

    # --- Change 8a: FPR split by funding regime
    shared = benign_detectors["shared_funder"]
    regime = evaluation.fpr_by_regime(shared.flag_fn(), merged)
    regime.to_csv(config.results("fpr_by_regime.csv"), index=False)
    results["fpr_by_regime"] = regime.to_dict("records")
    print("\n=== FPR by funding regime (Change 8a) ===")
    print(regime.to_string(index=False))

    # --- Change 8b/8c: clustered bootstrap and operator-level FPR
    # Two defensible denominators, so both are reported and labelled. Over all
    # fleet addresses, the 102 with no resolved funder are counted as
    # un-accused, which makes that figure a lower bound on the true rate. Over
    # only the addresses the detector could evaluate, it is the rate among
    # judgeable agents. The per-heuristic table above uses the latter.
    fleet_eval = fleet[fleet.first_funder.notna()] if "first_funder" in fleet else fleet
    boot = evaluation.bootstrap_from_frame(shared.flag_fn(), fleet, n_boot=n_boot)
    boot_eval = evaluation.bootstrap_from_frame(
        shared.flag_fn(), fleet_eval, n_boot=n_boot
    )
    results["clustered_bootstrap"] = boot
    results["clustered_bootstrap_evaluable"] = boot_eval
    results["fpr_denominators"] = {
        "all_fleet_addresses": int(len(fleet)),
        "evaluable_addresses": int(len(fleet_eval)),
        "unevaluable_excluded": int(len(fleet) - len(fleet_eval)),
        "note": (
            "The all-addresses figure counts agents with no resolved funder as "
            "un-accused, so it is a lower bound. The evaluable figure is the "
            "rate among agents the detector could actually judge."
        ),
    }
    print(
        f"\nFPR = {boot['point']:.1%}  (95% CI: {boot['lo']:.1%} - {boot['hi']:.1%}; "
        f"{boot['n_addresses']} addresses in {boot['n_clusters']} operator "
        f"clusters)  LOWER BOUND — counts unevaluable agents as un-accused"
    )
    print(
        f"FPR = {boot_eval['point']:.1%}  (95% CI: {boot_eval['lo']:.1%} - "
        f"{boot_eval['hi']:.1%})  among the {boot_eval['n_addresses']} agents the "
        f"detector could evaluate"
    )
    results["operator_fpr"] = evaluation.operator_fpr(shared.flag_fn(), fleet)
    print(
        f"operator-level FPR = {results['operator_fpr']['operator_fpr']:.1%} "
        f"({results['operator_fpr']['n_operators_flagged']}/"
        f"{results['operator_fpr']['n_operators']} operators)"
    )

    # --- Change 8d: controls
    controls = evaluation.control_panel(
        shared.flag_fn(), fleet, solo, big_funder=big_funder, n_boot=n_boot // 5
    )
    controls.to_csv(config.results("controls.csv"), index=False)
    results["controls"] = controls.to_dict("records")
    print("\n=== controls and sensitivity (Change 8d) ===")
    print(controls.to_string(index=False))
    results["control_reading"] = _read_controls(controls)
    print(f"\n-> {results['control_reading']}")

    # --- threshold sweep. Each population keeps its own cluster map; re-using
    # one across both would fabricate cross-domain clusters.
    def flag_factory(clusters: dict):
        def make(kk: int):
            return heuristics.SharedFunderHeuristic(
                merged, k=kk, clusters=clusters
            ).flag_fn()

        return make

    make_benign_flag = flag_factory(shared.clusters)
    make_malicious_flag = (
        flag_factory(malicious_detectors["shared_funder"].clusters)
        if malicious_detectors is not None
        else None
    )

    sweep = evaluation.threshold_sweep(
        make_benign_flag, fleet, make_malicious_flag, malicious, ks=range(2, 51)
    )
    sweep.to_csv(config.results("threshold_sweep.csv"), index=False)
    results["sweep_rows"] = int(len(sweep))
    if "TPR" in sweep.columns:
        results["no_safe_threshold"] = bool(
            ((sweep.FPR > 0.2) | (sweep.TPR < 0.5)).all()
        )

    write_json(results, config.results("analysis.json"))
    return results


def _read_controls(controls: pd.DataFrame) -> str:
    """State plainly which framing the control panel supports."""
    def get(name: str) -> float | None:
        row = controls[controls.analysis == name]
        return float(row.fpr.iloc[0]) if len(row) else None

    fleet_fpr, solo_fpr = get("fleet (primary)"), get("solo (negative control)")
    if fleet_fpr is None or solo_fpr is None:
        return "control panel incomplete"
    if fleet_fpr >= 2 * max(solo_fpr, 1e-9) and fleet_fpr > 0.2:
        return (
            f"fleets flagged at {fleet_fpr:.1%} vs solo at {solo_fpr:.1%} — fleet "
            "structure specifically is the cause. Lead with fleet collapse."
        )
    if solo_fpr >= fleet_fpr * 0.8 and solo_fpr > 0.2:
        return (
            f"solo agents flagged at {solo_fpr:.1%}, close to fleets at "
            f"{fleet_fpr:.1%} — infrastructure merge dominates. Lead with that "
            "framing instead (Change 8d)."
        )
    return (
        f"fleet {fleet_fpr:.1%} vs solo {solo_fpr:.1%} — neither pattern is clean; "
        "report both and treat the difference as the effect size."
    )


# ----------------------------------------------------------------- features


def stage_features(config: Config, k: int = 5) -> dict[str, Any]:
    """Legitimacy features, operator-grouped CV, and the ablation (Part 8)."""
    data = load_analysis_inputs(config)
    merged = build_merged(config, data)

    activity = pd.concat(
        [df for df in (data["activity"], data["hop_activity"]) if len(df)],
        ignore_index=True,
    )
    if not len(activity):
        raise RuntimeError("no activity data — run `sybilfpr funding` first")

    benign_clusters = heuristics.build_funding_clusters(merged)
    malicious_clusters = (
        heuristics.build_funding_clusters(data["hop_first_funders"])
        if _usable_funding(data["hop_first_funders"], "hop-funding")
        else {}
    )

    bonds = load_progress(config.raw("bonds.parquet"))
    registry_info: dict[str, dict[str, Any]] = {}
    if len(bonds):
        by_service = bonds.groupby("service_id").bond.max()
        for row in merged.itertuples():
            registry_info[row.address] = {
                "bond": float(by_service.get(row.service_id, 0) or 0)
            }
    else:
        registry_info = {a: {"bond": 0.0} for a in merged.address}

    X, y, meta = legitimacy.build_feature_matrix(
        merged,
        data["malicious"],
        activity,
        benign_clusters,
        malicious_clusters,
        registry_info,
    )
    save_progress(pd.concat([meta, X], axis=1), config.features("feature_matrix.parquet"))

    # --- domain-confound diagnostic, printed BEFORE the comparison it qualifies
    confound = legitimacy.domain_confound_report(X, y)
    pd.DataFrame(confound["per_feature_auc"]).to_csv(
        config.results("per_feature_auc.csv"), index=False
    )
    print("\n=== what actually separates the classes (single-feature AUC) ===")
    print(pd.DataFrame(confound["per_feature_auc"]).to_string(index=False))
    print(f"\n{confound['verdict']}\n")

    comparison = legitimacy.compare_feature_sets(X, y, meta)
    comparison.to_csv(config.results("feature_set_comparison.csv"), index=False)
    print("=== structural vs legitimacy features (operator-grouped CV) ===")
    if confound["confounded"]:
        print("   [interpret with the verdict above - these scores are not "
              "evidence about legitimacy]")
    print(comparison.to_string(index=False))

    table = legitimacy.ablation(X, y, meta)
    table.to_csv(config.results("ablation.csv"), index=False)
    print("\n=== ablation ===")
    print(table.to_string(index=False))

    out = {
        "n_rows": int(len(X)),
        "n_benign": int((y == 0).sum()),
        "n_malicious": int((y == 1).sum()),
        "comparison": comparison.to_dict("records"),
        "ablation": table.to_dict("records"),
        "domain_confound": confound,
        "note": (
            "is_registered, has_bond and bond_amount are partly circular: the "
            "benign set is defined by registry membership and only registered "
            "services can bond, so they are excluded from the headline row."
        ),
        "interpretation": (
            "Class label and domain label are the same partition here - every "
            "benign address is an Olas agent on Gnosis in 2024-25, every "
            "malicious one a Hop farmer on Ethereum in 2021-22. A supervised "
            "score therefore cannot separate 'detects Sybils' from 'detects "
            "which chain and year this is', and no re-weighting inside this "
            "dataset repairs that. See domain_confound.per_feature_auc for "
            "which features carry the separation."
        ),
    }
    write_json(out, config.results("features.json"))
    return out
