"""Pipeline stages, in the order the guide runs them.

Collection stages touch the network and are resumable; analysis stages are pure
functions of what is on disk and can be re-run freely.

    registry      chain    services, agent instances, operators, owners, bonds
    funding       chain    first funder + activity for every benign address
    hop           github   validated Sybil reports -> adjudicated malicious set
    hop --offline offline  re-extract that set from the saved issues and comments
    hop-funding   chain    first funder for the malicious set, multi-chain
    benign        offline  fleet definition, filters, negative control
    analyze       offline  taxonomy, heuristics, FPR, controls        <- headline
    features      offline  legitimacy features, grouped CV, ablation
    figures       offline  the five figures
"""

from __future__ import annotations

import json
from pathlib import Path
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

    listed = benign_mod.flatten_services(services, drop_reserved=False)
    flat = benign_mod.flatten_services(services)
    with_ops = benign_mod.attach_operators(flat, operators, owners)
    benign = benign_mod.define_fleets(with_ops, min_fleet_size=min_fleet_size)

    log = benign_mod.FilterLog()
    log.record(
        "not the zero address or a precompile",
        len(listed),
        len(flat),
        "listed as a service instance in the registry, but not an agent",
    )
    log.record("all registry agent instances", len(flat), len(benign), "no rows dropped")
    save_progress(benign, config.processed("benign_set.parquet"))
    log.to_frame().to_csv(config.results("filter_log.csv"), index=False)

    summary = benign_mod.fleet_summary(benign)
    write_json(summary, config.results("benign_summary.json"))
    print(json.dumps(summary, indent=2))

    if summary["n_addresses"] < 100:
        print("\nWARNING: fewer than 100 benign addresses. Guide 3.7 — too weak "
              "for percentage claims. Add another chain or reframe as a case study.")

    # If funding was already collected, its summary describes the set as it was
    # then. Re-state it for the set just built; nothing is fetched.
    first_funders = load_progress(config.raw("first_funders.parquet"))
    if len(first_funders) and "first_funder" in first_funders.columns:
        _write_funding_summary(
            config, "funding_summary.json", _control_funding_summary(benign, first_funders)
        )
    return summary


def _members_only(table: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """Rows of a collected table that belong to the current set.

    Collection checkpoints accumulate: an address that has since been removed
    from a set (a precompile, a mis-extracted fragment) still has its funder
    and activity rows on disk. Left in, those rows would join the funding graph
    and the behavioural clustering of a population they are not part of.
    """
    if not len(table) or "address" not in table.columns or not len(population):
        return table
    return table[table.address.isin(set(population.address))].reset_index(drop=True)


def _control_funding_summary(
    benign: pd.DataFrame, first_funders: pd.DataFrame
) -> dict[str, Any]:
    rows = _members_only(first_funders, benign)
    merged = benign.merge(rows, on="address", how="left")
    return {**funders.coverage_report(rows), **funders.shared_funder_checks(merged)}


def _hop_funding_summary(rows: pd.DataFrame) -> dict[str, Any]:
    summary = funders.coverage_report(rows)
    # Report the chains the *data* came from, not the chains one invocation was
    # configured for. The checkpoint accumulates across runs, so a config edited
    # between runs would otherwise misreport provenance - and per-chain coverage
    # is exactly what the datasheet has to state.
    if "chains_searched" in rows.columns:
        searched = set()
        for value in rows.chains_searched.dropna():
            searched.update(int(c) for c in str(value).split(",") if c)
        summary["chains_searched_in_data"] = sorted(searched)
    return summary


def _write_funding_summary(
    config: Config, name: str, summary: dict[str, Any], run: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Write a funding summary; ``run`` holds what only a collection run knows.

    When the summary is re-stated offline there is no run, so the API-call
    statistics of the run that collected the data are carried over and labelled
    as such rather than dropped or reset to zero.
    """
    path = Path(config.results(name))
    if run is None:
        previous: dict[str, Any] = {}
        if path.exists():
            try:
                previous = json.loads(path.read_text())
            except ValueError:
                previous = {}
        run = {
            k: previous[k]
            for k in ("chains_configured_this_run", "explorer_stats")
            if k in previous
        }
        run["restated_offline"] = (
            "counts recomputed for the current set without collection; "
            "explorer_stats and chains_configured_this_run describe the last "
            "collection run"
        )
    summary = {**summary, **run}
    write_json(summary, path)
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

    summary = _write_funding_summary(
        config,
        "funding_summary.json",
        _control_funding_summary(benign, first_funders),
        run={"explorer_stats": explorer.stats.as_dict()},
    )
    print(json.dumps(summary, indent=2))

    single = summary.get("share_multiagent_operators_single_funder")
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

    # Comment threads are saved next to the issue bodies, so the extraction can
    # be repeated offline (`sybilfpr hop --offline`) from exactly the text it
    # was run on. A thread that cannot be fetched stops the stage: addresses
    # that only appear in a comment would otherwise vanish without a trace.
    comments, failures = hop.fetch_issue_comments(client, issues, progress=_bar("comments"))
    write_json(hop.slim_comments(comments), config.raw("hop_issue_comments.json"))
    if failures:
        raise RuntimeError(
            f"could not fetch the comment thread of {len(failures)} report(s) "
            f"(first: {next(iter(failures.items()))}). Fetched threads are saved; "
            "fix the cause and re-run."
        )

    reported = hop.extract_reported_addresses(None, issues, comments=comments)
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


def stage_hop_offline(config: Config) -> dict[str, Any]:
    """Re-extract the malicious set from what is already on disk. No network.

    Reads the saved issue bodies (``hop_issues.json``) and comment threads
    (``hop_issue_comments.json``), applies the current extraction, and keeps
    the eligibility verdict each address already has in
    ``hop_adjudicated.parquet``.

    This can only ever *shrink* the set. A candidate address with no earlier
    verdict cannot be adjudicated here (the eligibility list is not stored),
    and no funding or activity was collected for it, so it is counted and left
    out rather than guessed at. Funding and activity rows of addresses that
    are no longer in the set are pruned from the collection checkpoints.
    """
    issues_path = Path(config.raw("hop_issues.json"))
    if not issues_path.exists():
        raise FileNotFoundError(f"{issues_path} not found — run `sybilfpr hop` first.")
    issues = json.loads(issues_path.read_text(encoding="utf-8"))
    comments_path = Path(config.raw("hop_issue_comments.json"))
    comments = (
        json.loads(comments_path.read_text(encoding="utf-8"))
        if comments_path.exists()
        else {}
    )
    previous = read_parquet_or_die(config.raw("hop_adjudicated.parquet"), "hop")
    previous_malicious = load_progress(config.processed("malicious_set.parquet"))
    verdicts = previous.drop_duplicates("address").set_index("address").still_eligible

    with_thread = [i["number"] for i in issues if i.get("comments", 0)]
    missing_threads = [n for n in with_thread if str(n) not in comments]

    reported = hop.extract_reported_addresses(None, issues, comments=comments)
    known = reported.address.isin(verdicts.index)
    unadjudicated = sorted(set(reported.address[~known]))
    reported = reported[known].reset_index(drop=True)

    adjudicated = reported.drop_duplicates(subset=["address", "issue"]).copy()
    adjudicated["still_eligible"] = adjudicated.address.map(verdicts).astype(bool)
    malicious = hop.build_malicious_set(adjudicated)
    if len(previous_malicious):
        # Never larger than the set the on-chain data was collected for.
        malicious = malicious[
            malicious.address.isin(set(previous_malicious.address))
        ].reset_index(drop=True)

    save_progress(reported, config.raw("hop_reported_addresses.parquet"))
    save_progress(adjudicated, config.raw("hop_adjudicated.parquet"))
    save_progress(malicious, config.processed("malicious_set.parquet"))

    pruned: dict[str, int] = {}
    for name in ("hop_first_funders.parquet", "hop_activity.parquet"):
        table = load_progress(config.raw(name))
        if len(table) and "address" in table.columns:
            kept = _members_only(table, malicious)
            pruned[name] = int(len(table) - len(kept))
            if pruned[name]:
                save_progress(kept, config.raw(name))
            if name == "hop_first_funders.parquet" and "first_funder" in kept.columns:
                _write_funding_summary(
                    config, "hop_funding_summary.json", _hop_funding_summary(kept)
                )

    in_body = set(adjudicated[adjudicated.in_body].address)
    summary = hop.adjudication_summary(adjudicated)
    summary.update(
        {
            "n_candidate_mentions": int(len(reported)),
            "n_malicious": int(len(malicious)),
            "n_malicious_before": int(len(previous_malicious)),
            "n_malicious_found_in_a_body": int(malicious.address.isin(in_body).sum()),
            "n_malicious_found_only_in_comments": int((~malicious.address.isin(in_body)).sum()),
            "n_unadjudicated_candidates_ignored": len(unadjudicated),
            "n_reports_with_comments": len(with_thread),
            "n_comment_threads_saved": len(with_thread) - len(missing_threads),
            "reports_with_comment_thread_not_saved": missing_threads,
            "rows_pruned": pruned,
            "extraction": "offline, from hop_issues.json and hop_issue_comments.json",
        }
    )
    summary_path = Path(config.results("hop_summary.json"))
    if summary_path.exists():
        try:
            old = json.loads(summary_path.read_text())
            if "n_eligible_list" in old:
                summary["n_eligible_list"] = old["n_eligible_list"]
        except ValueError:
            pass
    write_json(summary, summary_path)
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

    summary = _write_funding_summary(
        config,
        "hop_funding_summary.json",
        _hop_funding_summary(_members_only(rows, malicious)),
        run={
            "chains_configured_this_run": list(chains),
            "explorer_stats": explorer.stats.as_dict(),
        },
    )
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
    # Each population's funding graph and behavioural clustering are built from
    # its own members only; see _members_only.
    return {
        "benign": benign,
        "first_funders": _members_only(first_funders, benign),
        "activity": _members_only(activity, benign),
        "malicious": malicious,
        "hop_first_funders": _members_only(hop_ff, malicious),
        "hop_activity": _members_only(hop_act, malicious),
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
        benign_detectors, fleet, malicious_detectors, malicious, n_boot=n_boot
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
        shared.flag_fn(), fleet, solo, big_funder=big_funder, n_boot=n_boot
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

    _extended_analysis(
        config,
        results,
        data=data,
        merged=merged,
        fleet=fleet,
        solo=solo,
        malicious=malicious,
        benign_detectors=benign_detectors,
        malicious_detectors=malicious_detectors,
        make_benign_flag=make_benign_flag,
        make_malicious_flag=make_malicious_flag,
        sweep=sweep,
        n_boot=n_boot,
    )

    write_json(results, config.results("analysis.json"))
    return results


SEED = 42
SENSITIVITY_SEEDS = (0, 1, 2, 3, 42)


def _extended_analysis(
    config: Config,
    results: dict[str, Any],
    *,
    data: dict[str, pd.DataFrame],
    merged: pd.DataFrame,
    fleet: pd.DataFrame,
    solo: pd.DataFrame,
    malicious: pd.DataFrame,
    benign_detectors: dict[str, Any],
    malicious_detectors: dict[str, Any] | None,
    make_benign_flag: Callable[[int], Callable[[str], bool]],
    make_malicious_flag: Callable[[int], Callable[[str], bool]] | None,
    sweep: pd.DataFrame,
    n_boot: int,
) -> None:
    """Robustness and denominator tables that qualify the headline.

    Everything here uses the detectors already fitted for the main table, the
    same ``n_boot``, and seed 42 unless a table is explicitly about seeds.
    Each block writes one CSV and records what a reader needs in ``results``.
    """
    shared = benign_detectors["shared_funder"]
    h1 = shared.flag_fn()
    funded = evaluation._funded
    fleet_eval = funded(fleet)
    have_malicious = malicious_detectors is not None and len(malicious) > 0
    malicious_eval = funded(malicious) if have_malicious else None

    # --- the largest operator, by number of fleet instances
    sizes = fleet.groupby("operator").size()
    largest = sizes.idxmax() if len(sizes) else None
    fleet_excl = fleet[fleet.operator != largest] if largest is not None else fleet
    results["largest_operator"] = {
        "operator": largest,
        "n_instances": int(sizes.max()) if len(sizes) else 0,
        "n_resolved_instances": int((fleet_eval.operator == largest).sum()),
        "share_of_fleet_addresses": float(sizes.max() / len(fleet)) if len(fleet) else None,
        "share_of_all_addresses": float(sizes.max() / len(merged)) if len(merged) else None,
    }

    # --- (a) balanced accuracy and FPR - TPR, with two-population intervals
    if have_malicious:
        ba = evaluation.balanced_accuracy_table(
            benign_detectors, fleet, malicious_detectors, malicious,
            n_boot=n_boot, seed=SEED,
        )
        ba["significantly_below_chance"] = ba.ba_ci_hi < 0.5
        ba["significantly_above_chance"] = ba.ba_ci_lo > 0.5
        ba.to_csv(config.results("balanced_accuracy.csv"), index=False)
        results["balanced_accuracy"] = ba.to_dict("records")
        print("\n=== balanced accuracy, 95% interval (operators x reports) ===")
        print(ba[["heuristic", "FPR", "TPR", "balanced_accuracy", "ba_ci_lo",
                  "ba_ci_hi", "fpr_minus_tpr", "diff_ci_lo", "diff_ci_hi"]]
              .to_string(index=False))

    # --- (b) every heuristic without the largest operator, same denominators
    excl = evaluation.per_heuristic_table(
        benign_detectors, fleet_excl,
        malicious_detectors if have_malicious else None,
        malicious if have_malicious else None,
        n_boot=n_boot,
    )
    if have_malicious:
        excl_ba = evaluation.balanced_accuracy_table(
            benign_detectors, fleet_excl, malicious_detectors, malicious,
            n_boot=n_boot, seed=SEED,
        )
        excl = excl.merge(
            excl_ba[["heuristic", "balanced_accuracy", "ba_ci_lo", "ba_ci_hi"]],
            on="heuristic", how="left",
        )
    excl.to_csv(config.results("per_heuristic_excl_largest.csv"), index=False)
    results["per_heuristic_excl_largest"] = excl.to_dict("records")
    print("\n=== FPR per heuristic, largest operator excluded ===")
    print(excl.to_string(index=False))

    # --- (c) H3 and H4 where behaviour was actually recorded
    def n_zero(frame: pd.DataFrame, activity: pd.DataFrame) -> dict[str, int]:
        if not len(activity) or "n_tx" not in activity.columns:
            return {"n": int(len(frame))}
        act = activity.drop_duplicates("address").set_index("address").n_tx
        n_tx = frame.address.map(act)
        return {
            "n": int(len(frame)),
            "n_zero_recorded_transactions": int((n_tx == 0).sum()),
            "n_without_activity_row": int(n_tx.isna().sum()),
            "n_active": int((n_tx > 0).sum()),
        }

    results["activity_coverage"] = {
        "fleet": n_zero(fleet, data["activity"]),
        "solo": n_zero(solo, data["activity"]),
    }
    if have_malicious:
        results["activity_coverage"]["adversarial"] = n_zero(malicious, data["hop_activity"])
    if have_malicious and len(data["activity"]) and len(data["hop_activity"]):
        behavioural = benign_detectors["behavioural"]
        classic = benign_detectors["classic_rules"]
        conditional = evaluation.activity_conditional_table(
            fleet, malicious, data["activity"], data["hop_activity"],
            benign_detectors, malicious_detectors,
            refit={
                "behavioural": lambda act: heuristics.BehaviouralSimilarityHeuristic(
                    act, eps=behavioural.eps, min_samples=behavioural.min_samples
                ),
                "classic_rules": lambda act: heuristics.ClassicRulesHeuristic(
                    act, **classic.params
                ),
            },
            n_boot=n_boot, seed=SEED,
        )
        conditional.to_csv(config.results("activity_conditional.csv"), index=False)
        results["activity_conditional"] = conditional.to_dict("records")
        print("\n=== H3 / H4 on addresses with recorded activity ===")
        print(conditional.to_string(index=False))

    # --- (d) cluster-size AUC under three choices of population
    if have_malicious:
        m_shared = malicious_detectors["shared_funder"]
        comparisons = {
            "all control vs all adversarial": (merged, malicious),
            "fleet instances vs all adversarial": (fleet, malicious),
            "resolved fleet vs resolved adversarial": (fleet_eval, malicious_eval),
        }
        rows = []
        for name, (b, m) in comparisons.items():
            rows.append(
                {
                    "comparison": name,
                    **evaluation.cluster_size_auc(
                        shared.cluster_sizes(b.address), m_shared.cluster_sizes(m.address)
                    ),
                }
            )
        auc = pd.DataFrame(rows)
        auc.to_csv(config.results("cluster_size_auc.csv"), index=False)
        results["cluster_size_auc"] = auc.to_dict("records")
        # An unresolved address still has a cluster if it funded someone else.
        results["unresolved_addresses_in_funding_graph"] = {
            "control": int(sum(
                a in shared.clusters for a in merged[merged.first_funder.isna()].address
            )),
            "adversarial": int(sum(
                a in m_shared.clusters
                for a in malicious[malicious.first_funder.isna()].address
            )),
        }
        print("\n=== cluster-size AUC ===")
        print(auc.to_string(index=False))

    # --- (e) the negative control on both denominators, clustered by funder
    solo_table = evaluation.solo_rate_table(h1, solo, n_boot=n_boot, seed=SEED)
    solo_table.to_csv(config.results("solo_h1.csv"), index=False)
    results["solo_h1"] = solo_table.to_dict("records")
    print("\n=== single-agent H1 rate ===")
    print(solo_table.to_string(index=False))

    # --- (f) does the excl.-largest interval depend on the seed?
    seeds = evaluation.seed_sensitivity(
        h1,
        {
            "fleet excl. largest operator, all addresses": fleet_excl,
            "fleet excl. largest operator, resolved funder only": funded(fleet_excl),
        },
        seeds=SENSITIVITY_SEEDS,
        n_boot=n_boot,
    )
    seeds.to_csv(config.results("h1_excl_largest_seeds.csv"), index=False)
    results["h1_excl_largest_seeds"] = seeds.to_dict("records")
    print("\n=== H1 excl. largest operator, by seed ===")
    print(seeds.to_string(index=False))

    # --- threshold sweep on the resolved basis, with and without the largest
    ks_swept = [int(k) for k in sweep.k]
    resolved = evaluation.threshold_sweep(
        make_benign_flag, fleet_eval,
        make_malicious_flag if have_malicious else None,
        malicious_eval, ks=ks_swept,
    )
    resolved_excl = evaluation.threshold_sweep(
        make_benign_flag, funded(fleet_excl), ks=ks_swept
    )
    all_excl = evaluation.threshold_sweep(make_benign_flag, fleet_excl, ks=ks_swept)
    table = pd.DataFrame(
        {
            "k": resolved.k,
            "n_benign": resolved.n_benign,
            "n_benign_flagged": resolved.n_benign_flagged,
            "FPR": resolved.FPR,
            "n_benign_excl_largest": resolved_excl.n_benign,
            "n_benign_flagged_excl_largest": resolved_excl.n_benign_flagged,
            "FPR_excl_largest": resolved_excl.FPR,
            "n_benign_all": sweep.n_benign,
            "n_benign_flagged_all": sweep.n_benign_flagged,
            "FPR_all": sweep.FPR,
            "n_benign_all_excl_largest": all_excl.n_benign,
            "n_benign_flagged_all_excl_largest": all_excl.n_benign_flagged,
            "FPR_all_excl_largest": all_excl.FPR,
        }
    )
    sweep_summary: dict[str, Any] = {
        "min_FPR_excl_largest_resolved": float(table.FPR_excl_largest.min()),
        "k_at_min_FPR_excl_largest_resolved": [
            int(k) for k in table.k[table.FPR_excl_largest == table.FPR_excl_largest.min()]
        ],
        "min_FPR_resolved": float(table.FPR.min()),
    }
    if "TPR" in resolved.columns:
        table["n_malicious"] = resolved.n_malicious
        table["n_malicious_flagged"] = resolved.n_malicious_flagged
        table["TPR"] = resolved.TPR
        table["n_malicious_all"] = sweep.n_malicious
        table["n_malicious_flagged_all"] = sweep.n_malicious_flagged
        table["TPR_all"] = sweep.TPR
        table["balanced_accuracy"] = (table.TPR + 1 - table.FPR) / 2
        table["balanced_accuracy_excl_largest"] = (table.TPR + 1 - table.FPR_excl_largest) / 2
        table["balanced_accuracy_all"] = (table.TPR_all + 1 - table.FPR_all) / 2

        def ks(mask: pd.Series) -> list[int]:
            return [int(k) for k in table.k[mask]]

        sweep_summary.update(
            {
                "k_where_FPR_below_TPR_resolved": ks(table.FPR < table.TPR),
                "k_where_FPR_below_TPR_excl_largest_resolved": ks(
                    table.FPR_excl_largest < table.TPR
                ),
                "k_where_balanced_accuracy_above_half_resolved": ks(
                    table.balanced_accuracy > 0.5
                ),
                "k_where_balanced_accuracy_above_half_all_addresses": ks(
                    table.balanced_accuracy_all > 0.5
                ),
                "max_balanced_accuracy_resolved": float(table.balanced_accuracy.max()),
                "max_balanced_accuracy_excl_largest_resolved": float(
                    table.balanced_accuracy_excl_largest.max()
                ),
            }
        )
    table.to_csv(config.results("threshold_sweep_resolved.csv"), index=False)
    results["sweep_summary"] = sweep_summary

    # --- operator-level H1 on both operator denominators
    results["operator_level_h1"] = {
        "all_fleet_operators": evaluation.operator_fpr(h1, fleet),
        "operators_with_resolved_instance": evaluation.operator_fpr(h1, fleet_eval),
        "excl_largest_all_fleet_operators": evaluation.operator_fpr(h1, fleet_excl),
    }

    # --- who is infrastructure-funded, and which flags come from where
    rows = []
    for name, frame in (("fleet", fleet), ("solo", solo)):
        for kind, part in frame.groupby("kind"):
            flagged, n = evaluation.flag_rate(h1, part.address)
            rows.append(
                {
                    "population": name,
                    "regime": kind,
                    "n": n,
                    "share_of_population": n / len(frame),
                    "flagged": flagged,
                    "fpr": flagged / n if n else float("nan"),
                }
            )
    by_population = pd.DataFrame(rows)
    by_population.to_csv(config.results("regime_by_population.csv"), index=False)
    results["regime_by_population"] = by_population.to_dict("records")

    # --- the Figure 1 fleet, and what each heuristic says about it
    star = None
    try:
        star = funders.representative_fleet_operator(merged)
        members = merged[merged.operator == star]
        drawn = members[members.first_funder.notna()]
        results["fig1_operator"] = {
            "operator": star,
            "n_instances": int(len(members)),
            "n_resolved_instances": int(len(drawn)),
            "n_funders": int(drawn.first_funder.nunique()),
            "flagged": {
                name: int(sum(detector.flag_fn()(a) for a in members.address))
                for name, detector in benign_detectors.items()
            },
        }
    except ValueError as exc:
        results["fig1_operator"] = {"error": str(exc)}

    # --- registry and funding provenance facts quoted in the data sections
    services = load_progress(config.raw("olas_services.parquet"))
    if len(services):
        of_interest = {"largest_operator": largest} if largest is not None else {}
        if star is not None:
            of_interest["fig1_operator"] = star
        results["registry_facts"] = benign_mod.registry_facts(
            services, load_progress(config.raw("bonds.parquet")), merged, of_interest
        )
    results["funding_profile"] = {
        "control": funders.funding_profile(data["first_funders"], data["activity"]),
        "control_fleet": funders.funding_profile(
            _members_only(data["first_funders"], fleet), data["activity"]
        ),
    }
    if len(malicious) and len(data["hop_first_funders"]):
        results["funding_profile"]["adversarial"] = funders.funding_profile(
            data["hop_first_funders"], data["hop_activity"]
        )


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
