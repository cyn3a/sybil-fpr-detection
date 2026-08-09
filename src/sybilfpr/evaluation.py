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
    by_group: dict[Any, list[str]] = defaultdict(list)
    for address in addr_flags:
        group = addr_to_group.get(address)
        if group is None or (isinstance(group, float) and np.isnan(group)):
            group = f"__solo__{address}"
        by_group[group].append(address)

    groups = list(by_group)
    values = np.array([float(addr_flags[a]) for a in addr_flags])
    point = float(values.mean()) if len(values) else float("nan")

    if not groups:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_clusters": 0}

    rng = np.random.default_rng(seed)
    group_index = np.arange(len(groups))
    # Precompute per-group sums and counts so each bootstrap draw is O(n_groups).
    sums = np.array(
        [sum(float(addr_flags[a]) for a in by_group[g]) for g in groups]
    )
    counts = np.array([len(by_group[g]) for g in groups], dtype=float)

    draws = rng.choice(group_index, size=(n_boot, len(groups)), replace=True)
    boot_sums = sums[draws].sum(axis=1)
    boot_counts = counts[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = np.where(boot_counts > 0, boot_sums / boot_counts, np.nan)
    stats = stats[~np.isnan(stats)]

    lo, hi = np.percentile(stats, list(ci)) if len(stats) else (np.nan, np.nan)
    return {
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
        "n_addresses": int(len(values)),
        "n_clusters": int(len(groups)),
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
