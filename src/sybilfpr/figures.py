"""The five figures (Part 9). Each makes one point a reader gets in five seconds.

1. A real fleet's funding star — "this legitimate fleet looks exactly like a
   Sybil ring". The most persuasive object in the paper.
2. FPR and TPR against the cluster-size threshold — no threshold separates them.
3. FPR per heuristic — all of them fail, not just one.
4. Feature distributions — structural features overlap, economic ones separate.
5. Before/after FPR — the fix works.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BENIGN_COLOR = "#2b7bba"
SYBIL_COLOR = "#c0392b"
FLAGGED_COLOR = "#e67e22"


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def figure1_fleet_star(
    merged: pd.DataFrame,
    path: Path,
    operator: str | None = None,
    max_nodes: int = 40,
) -> dict[str, Any]:
    """One operator's fleet, drawn as the funder-centred star it is.

    Caption to use: "Operator X: N agent instances funded from one treasury
    wallet. Every heuristic we audit classifies this as a Sybil ring. It is a
    registered, bonded, actively-operating agent service."
    """
    funded = merged.dropna(subset=["first_funder", "operator"])
    if not len(funded):
        raise ValueError("no funded addresses with an operator")

    if operator is None:
        # Pick a fleet big enough to be striking but small enough to read. The
        # rule lives in funders so the analysis can report on the same fleet.
        from .funders import representative_fleet_operator

        operator = representative_fleet_operator(merged, max_nodes=max_nodes)

    fleet = funded[funded.operator == operator]
    if len(fleet) > max_nodes:
        fleet = fleet.head(max_nodes)

    graph = nx.Graph()
    funders = list(fleet.first_funder.unique())
    for row in fleet.itertuples():
        graph.add_edge(row.first_funder, row.address)

    pos = nx.spring_layout(graph, seed=42, k=0.9)
    fig, ax = plt.subplots(figsize=(7, 7))
    agents = [n for n in graph.nodes if n not in funders]
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.35, width=1.0)
    nx.draw_networkx_nodes(
        graph, pos, nodelist=agents, node_color=BENIGN_COLOR, node_size=180, ax=ax
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=funders,
        node_color=FLAGGED_COLOR,
        node_size=700,
        node_shape="s",
        ax=ax,
    )
    ax.set_title(
        f"Registered Olas operator {operator[:10]}…\n"
        f"{len(agents)} agent instances, {len(funders)} funding source"
        f"{'s' if len(funders) != 1 else ''} — "
        "every audited heuristic calls this a Sybil ring",
        fontsize=11,
    )
    ax.axis("off")
    _save(fig, path)
    return {"operator": operator, "n_agents": len(agents), "n_funders": len(funders)}


def figure2_threshold_sweep(sweep: pd.DataFrame, path: Path) -> Path:
    """FPR and TPR against the cluster-size threshold k."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sweep.k, sweep.FPR * 100, color=BENIGN_COLOR, lw=2,
            label="FPR — legitimate agent fleets flagged")
    if "TPR" in sweep.columns and sweep.TPR.notna().any():
        ax.plot(sweep.k, sweep.TPR * 100, color=SYBIL_COLOR, lw=2, ls="--",
                label="TPR — known Sybils caught")
    ax.set_xlabel("cluster-size threshold $k$")
    ax.set_ylabel("rate (%)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Shared-funder heuristic: no threshold separates the two", fontsize=11)
    return _save(fig, path)


def figure3_per_heuristic(table: pd.DataFrame, path: Path) -> Path:
    """Grouped bars: FPR (with clustered CI) and TPR for every heuristic."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(table))
    width = 0.38

    fpr = table.FPR.fillna(0) * 100
    lo = (table.FPR - table.get("ci_lo", table.FPR)).fillna(0).abs() * 100
    hi = (table.get("ci_hi", table.FPR) - table.FPR).fillna(0).abs() * 100
    ax.bar(x - width / 2, fpr, width, color=BENIGN_COLOR, label="FPR (benign fleets)",
           yerr=[lo, hi], capsize=3, ecolor="#333333")

    if "TPR" in table.columns and table.TPR.notna().any():
        ax.bar(x + width / 2, table.TPR.fillna(0) * 100, width, color=SYBIL_COLOR,
               label="TPR (known Sybils)")

    ax.set_xticks(x)
    ax.set_xticklabels(table.heuristic, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("rate (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Every audited heuristic flags legitimate fleets", fontsize=11)
    return _save(fig, path)


def figure4_feature_distributions(
    X: pd.DataFrame,
    y: pd.Series,
    path: Path,
    structural: tuple[str, ...] = ("cluster_size", "gap_cv", "n_counterparties"),
    economic: tuple[str, ...] = ("revenue_ratio", "counterparty_growth", "lifespan_days"),
) -> Path:
    """Structural features overlap; economic ones separate."""
    cols = [c for c in structural + economic if c in X.columns]
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, cols):
        benign_vals = X.loc[y == 0, col].replace([np.inf, -np.inf], np.nan).dropna()
        sybil_vals = X.loc[y == 1, col].replace([np.inf, -np.inf], np.nan).dropna()
        combined = pd.concat([benign_vals, sybil_vals])
        if len(combined) and combined.max() > 0:
            hi = float(np.nanpercentile(combined, 99))
            bins = np.linspace(float(combined.min()), max(hi, float(combined.min()) + 1e-9), 30)
        else:
            bins = 30
        ax.hist(benign_vals, bins=bins, alpha=0.6, color=BENIGN_COLOR,
                density=True, label="benign fleet")
        ax.hist(sybil_vals, bins=bins, alpha=0.6, color=SYBIL_COLOR,
                density=True, label="Sybil")
        family = "structural" if col in structural else "economic"
        ax.set_title(f"{col}  ({family})", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(cols):]:
        ax.axis("off")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Structural features overlap; economic features separate", fontsize=11
    )
    return _save(fig, path)


def figure5_before_after(comparison: pd.DataFrame, path: Path) -> Path:
    """FPR before and after adding legitimacy features."""
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = comparison.feature_set.tolist()
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(x - width / 2, comparison.FPR * 100, width, color=BENIGN_COLOR, label="FPR")
    ax.bar(x + width / 2, comparison.TPR * 100, width, color=SYBIL_COLOR, label="TPR")
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace(" + ", "\n+ ") for l in labels], fontsize=8)
    ax.set_ylabel("rate (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Economic features cut the FPR while keeping recall", fontsize=11)
    return _save(fig, path)


def build_all(config, data: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Render whichever figures the available artefacts support."""
    from . import pipeline  # local import avoids a cycle

    made: dict[str, str] = {}
    merged = pipeline.build_merged(config)

    try:
        info = figure1_fleet_star(merged, config.figures("fig1_fleet_star.png"))
        made["fig1"] = f"operator {info['operator']}, {info['n_agents']} agents"
    except Exception as exc:  # noqa: BLE001
        made["fig1"] = f"skipped: {exc}"

    sweep_path = config.results("threshold_sweep.csv")
    if sweep_path.exists():
        figure2_threshold_sweep(pd.read_csv(sweep_path), config.figures("fig2_sweep.png"))
        made["fig2"] = "ok"

    per_heuristic = config.results("per_heuristic.csv")
    if per_heuristic.exists():
        figure3_per_heuristic(
            pd.read_csv(per_heuristic), config.figures("fig3_per_heuristic.png")
        )
        made["fig3"] = "ok"

    matrix_path = config.features("feature_matrix.parquet")
    if matrix_path.exists():
        matrix = pd.read_parquet(matrix_path)
        y = matrix.y
        X = matrix.drop(columns=[c for c in ("address", "y", "operator") if c in matrix])
        figure4_feature_distributions(X, y, config.figures("fig4_features.png"))
        made["fig4"] = "ok"

    comparison_path = config.results("feature_set_comparison.csv")
    if comparison_path.exists():
        figure5_before_after(
            pd.read_csv(comparison_path), config.figures("fig5_before_after.png")
        )
        made["fig5"] = "ok"

    return made
