"""Measuring the false-positive rate — the headline (Part 7, rewritten).

Four things differ from a naive evaluation, and each one exists to survive a
specific reviewer objection:

1. **Two FPRs, not one.** Fleet collapse and infrastructure merge are different
   failure modes. A single blended number invites "your result is just an
   exchange-wallet artefact".
2. **Clustered bootstrap, not a Wilson interval.** 648 fleet addresses are ~70
   independent observations, because fleet members share a funder, a deployment
   moment, and a codebase, and therefore flag as a block. Per-address binomial
   intervals would be far too narrow.
3. **Operator-level FPR alongside address-level.** In deployment one flagged
   wallet taints the whole operator, so that is the business-relevant number.
4. **Controls.** Solo agents are the negative control; the largest fleet and the
   infrastructure funders each get an exclusion arm.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FlagFn = Callable[[str], bool]


# ------------------------------------------------------------ basic metrics


def flag_rate(flag_fn: FlagFn, addresses: Iterable[str]) -> tuple[int, int]:
    addresses = list(addresses)
    flagged = sum(1 for a in addresses if flag_fn(a))
    return flagged, len(addresses)


def evaluate(
    benign_flag: FlagFn,
    benign: pd.DataFrame,
    malicious_flag: FlagFn | None = None,
    malicious: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """FPR, and where a positive class is supplied, TPR and precision.

    ``benign_flag`` and ``malicious_flag`` are separate on purpose: each
    population has its own detector fitted to its own funding graph.

    If ``malicious_flag`` is None, TPR and precision are **omitted rather than
    approximated**. Falling back to the benign detector would score Hop
    addresses against a cluster map that does not contain them, yielding a
    confident TPR of zero that is an artefact of the missing data.

    Precision is reported but is a function of the *sampled* class balance, not
    of any real prevalence, and should not be quoted as a deployment number.
    """
    fp, n_benign = flag_rate(benign_flag, benign.address)
    out: dict[str, Any] = {
        "n_benign": n_benign,
        "n_benign_flagged": fp,
        "FPR": fp / n_benign if n_benign else float("nan"),
    }

    if malicious is not None and len(malicious) and malicious_flag is not None:
        tp, n_mal = flag_rate(malicious_flag, malicious.address)
        out.update(
            {
                "n_malicious": n_mal,
                "n_malicious_flagged": tp,
                "TPR": tp / n_mal if n_mal else float("nan"),
                "precision_sampled": tp / (tp + fp) if (tp + fp) else float("nan"),
            }
        )
    return out


def threshold_sweep(
    make_benign_flag: Callable[[int], FlagFn],
    benign: pd.DataFrame,
    make_malicious_flag: Callable[[int], FlagFn] | None = None,
    malicious: pd.DataFrame | None = None,
    ks: Sequence[int] = range(2, 51),
) -> pd.DataFrame:
    """FPR and TPR at every cluster-size threshold (the main figure).

    If no ``k`` gives low FPR *and* high TPR, the heuristic cannot separate
    benign fleets from Sybils at all — a strong, clean, publishable result.
    """
    rows = []
    for k in ks:
        benign_flag = make_benign_flag(k)
        malicious_flag = make_malicious_flag(k) if make_malicious_flag else None
        row = evaluate(benign_flag, benign, malicious_flag, malicious)
        row["k"] = k
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------ 8a: FPR by regime


def fpr_by_regime(
    flag_fn: FlagFn,
    merged: pd.DataFrame,
    regimes: Sequence[str] = ("fleet", "infrastructure", "mixed", "singleton", "unfunded"),
) -> pd.DataFrame:
    """Separate fleet collapse from infrastructure merge (Change 8a).

    ``fleet`` is the new finding. ``infrastructure`` is a known artefact that
    deployed systems partially filter. Report them apart, always.
    """
    if "kind" not in merged.columns:
        raise ValueError("merged frame has no 'kind' column — run funders.tag_addresses")

    rows = []
    for regime in regimes:
        subset = merged[merged.kind == regime]
        if not len(subset):
            continue
        flagged, n = flag_rate(flag_fn, subset.address)
        rows.append(
            {
                "regime": regime,
                "n": n,
                "flagged": flagged,
                "fpr": flagged / n if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------- 8b: clustered bootstrap CI


def _is_missing(group: Any) -> bool:
    if group is None:
        return True
    try:
        return bool(pd.isna(group))
    except (TypeError, ValueError):
        return False


def _cluster_sums(
    addr_flags: Mapping[str, int | bool], addr_to_group: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster flag sums and sizes, clusters in order of first appearance.

    An address with no group is its own singleton cluster.
    """
    by_group: dict[Any, list[str]] = defaultdict(list)
    for address in addr_flags:
        group = addr_to_group.get(address)
        if _is_missing(group):
            group = f"__solo__{address}"
        by_group[group].append(address)
    sums = np.array(
        [sum(float(addr_flags[a]) for a in members) for members in by_group.values()]
    )
    counts = np.array([len(members) for members in by_group.values()], dtype=float)
    return sums, counts


def _bootstrap_rates(
    sums: np.ndarray, counts: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Flag rate in each of ``n_boot`` resamples of whole clusters.

    Precomputed per-cluster sums and counts make each draw O(n_clusters). A
    resample with no addresses in it is NaN.
    """
    group_index = np.arange(len(sums))
    draws = rng.choice(group_index, size=(n_boot, len(sums)), replace=True)
    boot_sums = sums[draws].sum(axis=1)
    boot_counts = counts[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(boot_counts > 0, boot_sums / boot_counts, np.nan)


def clustered_bootstrap_fpr(
    addr_flags: Mapping[str, int | bool],
    addr_to_group: Mapping[str, Any],
    n_boot: int = 10000,
    seed: int = 42,
    ci: tuple[float, float] = (2.5, 97.5),
) -> dict[str, float]:
    """Resample whole operators, not individual addresses (Change 8b).

    Fleet members are not independent observations. Resampling addresses would
    treat 648 correlated draws as 648 independent ones and produce an interval
    several times too narrow.

    Addresses with no group are treated as their own singleton cluster, which is
    the correct handling for solo agents.
    """
    sums, counts = _cluster_sums(addr_flags, addr_to_group)
    values = np.array([float(addr_flags[a]) for a in addr_flags])
    point = float(values.mean()) if len(values) else float("nan")

    if not len(sums):
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_clusters": 0}

    rng = np.random.default_rng(seed)
    stats = _bootstrap_rates(sums, counts, n_boot, rng)
    stats = stats[~np.isnan(stats)]

    lo, hi = np.percentile(stats, list(ci)) if len(stats) else (np.nan, np.nan)
    return {
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
        "n_addresses": int(len(values)),
        "n_clusters": int(len(sums)),
        "n_boot": int(n_boot),
    }


def bootstrap_from_frame(
    flag_fn: FlagFn,
    df: pd.DataFrame,
    group_col: str = "operator",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Convenience wrapper: clustered bootstrap straight off a population frame."""
    addr_flags = {a: int(flag_fn(a)) for a in df.address}
    groups = df[group_col] if group_col in df.columns else pd.Series(index=df.index, dtype=object)
    addr_to_group = dict(zip(df.address, groups))
    return clustered_bootstrap_fpr(addr_flags, addr_to_group, n_boot=n_boot, seed=seed)


# ------------------------------------------------ 8c: operator-level FPR


def operator_fpr(
    flag_fn: FlagFn, fleet: pd.DataFrame, group_col: str = "operator"
) -> dict[str, Any]:
    """Fraction of operators with at least one flagged instance (Change 8c).

    In deployment, one flagged wallet taints the whole operator — this is the
    number a company being excluded from an airdrop actually experiences.
    """
    if group_col not in fleet.columns:
        raise ValueError(f"no {group_col!r} column")
    hit = fleet.groupby(group_col).address.apply(lambda s: any(flag_fn(a) for a in s))
    return {
        "operator_fpr": float(hit.mean()) if len(hit) else float("nan"),
        "n_operators_flagged": int(hit.sum()),
        "n_operators": int(len(hit)),
    }


# ------------------------------------------- 8d: controls and sensitivity


def control_panel(
    flag_fn: FlagFn,
    fleet: pd.DataFrame,
    solo: pd.DataFrame,
    big_funder: str | None = None,
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Primary analysis, negative control, and two exclusion arms (Change 8d).

    Reading it: fleets flagged heavily while solo agents are spared isolates
    fleet structure as the cause — the clean result. Solo agents flagged just as
    heavily means infrastructure merge dominates, and the paper should lead with
    that framing instead.
    """
    analyses: dict[str, pd.DataFrame] = {
        "fleet (primary)": fleet,
        "solo (negative control)": solo,
    }
    if big_funder is not None and "first_funder" in fleet.columns:
        analyses["fleet, excl. largest"] = fleet[fleet.first_funder != big_funder]
    if "kind" in fleet.columns:
        analyses["fleet, excl. infra"] = fleet[fleet.kind != "infrastructure"]
        analyses["fleet, fleet-funded only"] = fleet[fleet.kind == "fleet"]

    rows = []
    for name, df in analyses.items():
        if not len(df):
            continue
        flagged, n = flag_rate(flag_fn, df.address)
        boot = bootstrap_from_frame(flag_fn, df, n_boot=n_boot)
        rows.append(
            {
                "analysis": name,
                "n": n,
                "flagged": flagged,
                "fpr": flagged / n if n else float("nan"),
                "ci_lo": boot["lo"],
                "ci_hi": boot["hi"],
                "n_clusters": boot["n_clusters"],
            }
        )
    return pd.DataFrame(rows)


def _funded(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose first funder was actually resolved.

    A frame with no ``first_funder`` column has no funding data at all, so
    nothing is evaluable against a funding-graph heuristic.
    """
    if df is None or not len(df):
        return df
    if "first_funder" not in df.columns:
        return df.iloc[0:0]
    return df[df.first_funder.notna()]


def per_heuristic_table(
    benign_detectors: Mapping[str, Any],
    benign: pd.DataFrame,
    malicious_detectors: Mapping[str, Any] | None = None,
    malicious: pd.DataFrame | None = None,
    group_col: str = "operator",
    n_boot: int = 2000,
) -> pd.DataFrame:
    """FPR (address and operator level), TPR, and CI for every heuristic.

    **Coverage-conditional evaluation.** A funding-graph heuristic cannot judge
    an address whose first funder was never resolved; such an address is
    unclassifiable, not innocent. Counting it as "not flagged" silently deflates
    whichever rate its population feeds.

    That matters here because coverage is asymmetric: the Olas set resolves at
    over 90% while the Hop set, spread across chains an API plan may not cover,
    can sit near 60%. Scoring the unresolved as clean would depress TPR far more
    than FPR - flattering the paper's thesis by making the heuristic look worse
    at catching real Sybils than it is. A reviewer would find that immediately.

    So for ``requires_funding`` detectors both populations are restricted to
    addresses with resolved funding, and the excluded counts are reported.
    """
    benign_funded = _funded(benign)
    malicious_funded = _funded(malicious) if malicious is not None else None

    rows = []
    for name, detector in benign_detectors.items():
        benign_flag = detector.flag_fn()
        malicious_flag = (
            malicious_detectors[name].flag_fn()
            if malicious_detectors and name in malicious_detectors
            else None
        )

        needs_funding = getattr(detector, "requires_funding", False)
        benign_eval = benign_funded if needs_funding else benign
        malicious_eval = malicious_funded if needs_funding else malicious

        row = {"heuristic": name, "params": detector.describe()}
        row["coverage_conditional"] = bool(needs_funding)
        row["n_benign_excluded"] = int(len(benign) - len(benign_eval))
        if malicious is not None:
            row["n_malicious_excluded"] = int(len(malicious) - len(malicious_eval))
        row.update(evaluate(benign_flag, benign_eval, malicious_flag, malicious_eval))
        boot = bootstrap_from_frame(
            benign_flag, benign_eval, group_col=group_col, n_boot=n_boot
        )
        row["ci_lo"], row["ci_hi"] = boot["lo"], boot["hi"]
        row["n_clusters"] = boot["n_clusters"]
        if group_col in benign_eval.columns:
            row.update(operator_fpr(benign_flag, benign_eval, group_col=group_col))
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------- two-population (paired) inference


def paired_bootstrap(
    benign_flag: FlagFn,
    benign: pd.DataFrame,
    malicious_flag: FlagFn,
    malicious: pd.DataFrame,
    group_col: str = "operator",
    malicious_group_col: str = "issue",
    n_boot: int = 10000,
    seed: int = 42,
    ci: tuple[float, float] = (2.5, 97.5),
) -> dict[str, Any]:
    """Intervals for quantities that depend on **both** populations.

    Balanced accuracy, ``(TPR + 1 - FPR) / 2``, and the difference
    ``FPR - TPR`` each need the uncertainty of two rates. The two populations
    are resampled independently: the control side by whole operators, exactly
    as :func:`clustered_bootstrap_fpr` does, and the adversarial side by whole
    Hop reports (``malicious_group_col``), because the addresses of one report
    were found by one method and share a funding tree, so they are flagged or
    spared together just as fleet members are. An adversarial frame without
    that column is resampled per address.

    The control draws are made first from the seeded generator, so the FPR
    interval returned here is identical to the one ``clustered_bootstrap_fpr``
    reports at the same seed and ``n_boot``.
    """
    b_flags = {a: int(benign_flag(a)) for a in benign.address}
    m_flags = {a: int(malicious_flag(a)) for a in malicious.address}
    b_groups = (
        dict(zip(benign.address, benign[group_col])) if group_col in benign.columns else {}
    )
    m_groups = (
        dict(zip(malicious.address, malicious[malicious_group_col]))
        if malicious_group_col in malicious.columns
        else {}
    )
    b_sums, b_counts = _cluster_sums(b_flags, b_groups)
    m_sums, m_counts = _cluster_sums(m_flags, m_groups)

    nan = float("nan")
    fpr = float(b_sums.sum() / b_counts.sum()) if len(b_sums) else nan
    tpr = float(m_sums.sum() / m_counts.sum()) if len(m_sums) else nan
    out: dict[str, Any] = {
        "n_benign": int(len(b_flags)),
        "n_malicious": int(len(m_flags)),
        "FPR": fpr,
        "TPR": tpr,
        "balanced_accuracy": (tpr + 1 - fpr) / 2,
        "fpr_minus_tpr": fpr - tpr,
        "n_control_clusters": int(len(b_sums)),
        "n_adversarial_clusters": int(len(m_sums)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    keys = ("fpr_ci", "tpr_ci", "ba_ci", "diff_ci")
    if not len(b_sums) or not len(m_sums):
        for key in keys:
            out[f"{key}_lo"], out[f"{key}_hi"] = nan, nan
        return out

    rng = np.random.default_rng(seed)
    fpr_draws = _bootstrap_rates(b_sums, b_counts, n_boot, rng)
    tpr_draws = _bootstrap_rates(m_sums, m_counts, n_boot, rng)

    def interval(values: np.ndarray) -> tuple[float, float]:
        values = values[~np.isnan(values)]
        if not len(values):
            return nan, nan
        lo, hi = np.percentile(values, list(ci))
        return float(lo), float(hi)

    for key, values in zip(
        keys,
        (
            fpr_draws,
            tpr_draws,
            (tpr_draws + 1 - fpr_draws) / 2,
            fpr_draws - tpr_draws,
        ),
    ):
        out[f"{key}_lo"], out[f"{key}_hi"] = interval(values)
    return out


def balanced_accuracy_table(
    benign_detectors: Mapping[str, Any],
    benign: pd.DataFrame,
    malicious_detectors: Mapping[str, Any],
    malicious: pd.DataFrame,
    group_col: str = "operator",
    malicious_group_col: str = "issue",
    n_boot: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Balanced accuracy and ``FPR - TPR`` per heuristic, with intervals.

    Uses the denominators of :func:`per_heuristic_table`: funding-graph
    detectors are scored on addresses with resolved funding, the rest on all.
    A heuristic is *significantly* below chance only when ``ba_ci_hi < 0.5``.
    """
    benign_funded, malicious_funded = _funded(benign), _funded(malicious)
    rows = []
    for name, detector in benign_detectors.items():
        if name not in malicious_detectors:
            continue
        needs_funding = getattr(detector, "requires_funding", False)
        row = {"heuristic": name, "coverage_conditional": bool(needs_funding)}
        row.update(
            paired_bootstrap(
                detector.flag_fn(),
                benign_funded if needs_funding else benign,
                malicious_detectors[name].flag_fn(),
                malicious_funded if needs_funding else malicious,
                group_col=group_col,
                malicious_group_col=malicious_group_col,
                n_boot=n_boot,
                seed=seed,
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


# -------------------------------------------- activity-conditional H3 / H4


def activity_conditional_table(
    fleet: pd.DataFrame,
    malicious: pd.DataFrame,
    activity: pd.DataFrame,
    malicious_activity: pd.DataFrame,
    benign_detectors: Mapping[str, Any],
    malicious_detectors: Mapping[str, Any],
    refit: Mapping[str, Callable[[pd.DataFrame], Any]] | None = None,
    group_col: str = "operator",
    malicious_group_col: str = "issue",
    n_boot: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Behaviour-reading heuristics, scored only where behaviour was recorded.

    An address with no recorded transaction gives a behavioural detector
    nothing to read, in the same way an unresolved funder gives a funding
    detector nothing to read. Both populations are restricted to addresses
    with at least one recorded transaction, and two variants are reported:

    ``existing_flags``
        The detectors as fitted for the main table (on every address of the
        population), evaluated on the active subset.
    ``refit_active``
        Detectors rebuilt by ``refit[name](active_activity)`` on the active
        addresses of each population only, so that zero-activity rows do not
        shape the clusters either. For a row-wise rule this gives the same
        flags; for a clustering detector it need not.
    """
    def active_rows(table: pd.DataFrame) -> pd.DataFrame:
        if not len(table) or "n_tx" not in table.columns:
            return table.iloc[0:0]
        return table[table.n_tx.fillna(0) > 0]

    act_b, act_m = active_rows(activity), active_rows(malicious_activity)
    fleet_active = fleet[fleet.address.isin(set(act_b.address))]
    malicious_active = malicious[malicious.address.isin(set(act_m.address))]

    variants: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "existing_flags": (
            {n: benign_detectors[n] for n in (refit or benign_detectors) if n in benign_detectors},
            dict(malicious_detectors),
        )
    }
    if refit:
        variants["refit_active"] = (
            {n: make(act_b) for n, make in refit.items()},
            {n: make(act_m) for n, make in refit.items()},
        )

    rows = []
    for variant, (b_det, m_det) in variants.items():
        for name, detector in b_det.items():
            if name not in m_det:
                continue
            b_flag, m_flag = detector.flag_fn(), m_det[name].flag_fn()
            row: dict[str, Any] = {"variant": variant, "heuristic": name}
            row.update(evaluate(b_flag, fleet_active, m_flag, malicious_active))
            row.pop("precision_sampled", None)
            pair = paired_bootstrap(
                b_flag, fleet_active, m_flag, malicious_active,
                group_col=group_col, malicious_group_col=malicious_group_col,
                n_boot=n_boot, seed=seed,
            )
            row["ci_lo"], row["ci_hi"] = pair["fpr_ci_lo"], pair["fpr_ci_hi"]
            row["n_clusters"] = pair["n_control_clusters"]
            if group_col in fleet_active.columns:
                row.update(operator_fpr(b_flag, fleet_active, group_col=group_col))
            for key in ("balanced_accuracy", "ba_ci_lo", "ba_ci_hi",
                        "n_adversarial_clusters", "n_boot", "seed"):
                row[key] = pair[key]
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------- cluster-size AUC


def cluster_size_auc(
    benign_sizes: Iterable[float], malicious_sizes: Iterable[float]
) -> dict[str, Any]:
    """How well funding-cluster size alone separates two populations.

    ``auc_raw`` is the probability that a random adversarial address sits in a
    larger cluster than a random control address (ties count half); below 0.5
    means the *control* clusters are the larger ones. ``auc_folded`` is the
    distance from chance regardless of direction, ``max(raw, 1 - raw)``.
    """
    b = np.asarray(list(benign_sizes), dtype=float)
    m = np.asarray(list(malicious_sizes), dtype=float)
    out: dict[str, Any] = {"n_benign": int(len(b)), "n_malicious": int(len(m))}
    if not len(b) or not len(m):
        out.update({"auc_raw": float("nan"), "auc_folded": float("nan")})
        return out
    y = np.r_[np.zeros(len(b)), np.ones(len(m))]
    raw = float(roc_auc_score(y, np.r_[b, m]))
    out.update({"auc_raw": raw, "auc_folded": max(raw, 1 - raw)})
    return out


# ------------------------------------------- single-agent (solo) H1 rate


def solo_rate_table(
    flag_fn: FlagFn,
    solo: pd.DataFrame,
    funder_col: str = "first_funder",
    group_col: str = "operator",
    n_boot: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """The negative control's rate on both denominators, with two intervals.

    Solo operators are distinct by construction, so an operator-clustered
    interval for them is a per-address interval. Their flags are not
    independent, though: solo agents are flagged because they share a funder
    with others, so the honest cluster for this population is the first
    funder. Both intervals are reported; unresolved addresses are singleton
    clusters.
    """
    rows = []
    frames = {"all single-agent addresses": solo}
    if funder_col in solo.columns:
        frames["resolved funder only"] = solo[solo[funder_col].notna()]
    for basis, df in frames.items():
        flagged, n = flag_rate(flag_fn, df.address)
        by_operator = bootstrap_from_frame(
            flag_fn, df, group_col=group_col, n_boot=n_boot, seed=seed
        )
        by_funder = bootstrap_from_frame(
            flag_fn, df, group_col=funder_col, n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "basis": basis,
                "n": n,
                "flagged": flagged,
                "rate": flagged / n if n else float("nan"),
                "ci_lo_by_operator": by_operator["lo"],
                "ci_hi_by_operator": by_operator["hi"],
                "n_operator_clusters": by_operator["n_clusters"],
                "ci_lo_by_funder": by_funder["lo"],
                "ci_hi_by_funder": by_funder["hi"],
                "n_funder_clusters": by_funder["n_clusters"],
                "n_boot": int(n_boot),
                "seed": int(seed),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------- seed sensitivity


def seed_sensitivity(
    flag_fn: FlagFn,
    frames: Mapping[str, pd.DataFrame],
    seeds: Sequence[int] = (0, 1, 2, 3, 42),
    group_col: str = "operator",
    n_boot: int = 10000,
) -> pd.DataFrame:
    """The same clustered interval at several seeds.

    With a few dozen clusters, one of which is large, a percentile bound moves
    in the third decimal from seed to seed. Any claim that rests on where a
    bound falls relative to another number should hold at every seed here.
    """
    rows = []
    for basis, df in frames.items():
        for seed in seeds:
            boot = bootstrap_from_frame(
                flag_fn, df, group_col=group_col, n_boot=n_boot, seed=seed
            )
            rows.append(
                {
                    "basis": basis,
                    "seed": int(seed),
                    "n": boot.get("n_addresses", len(df)),
                    "fpr": boot["point"],
                    "ci_lo": boot["lo"],
                    "ci_hi": boot["hi"],
                    "n_clusters": boot["n_clusters"],
                    "n_boot": int(n_boot),
                }
            )
    return pd.DataFrame(rows)
