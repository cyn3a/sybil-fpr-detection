"""The Sybil-detection heuristics under audit.

Implemented faithfully, not in a weakened form — auditing a straw man is worth
nothing, and a reviewer will say so. Thresholds are swept rather than fixed, so
no result depends on one tuning choice.

**Never merge the two funding graphs.** Olas agents and Hop sybils live on
different chains in different years; a cluster computed over the union would be
an artefact of the concatenation. Build a detector per population and evaluate
each against its own. :func:`build_detectors` does this correctly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Iterable

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from .storage import describe_failure


class Heuristic(ABC):
    """A detector. Reduces to a set of flagged addresses."""

    name: str = "heuristic"
    params: dict[str, Any]

    # Does this detector read the funding graph? If so, an address whose funder
    # could not be resolved is unclassifiable, not innocent - it must be
    # excluded from the denominator rather than counted as "not flagged".
    requires_funding: bool = False

    @abstractmethod
    def flagged(self) -> set[str]:
        """Addresses this detector accuses."""

    def flag_fn(self) -> Callable[[str], bool]:
        flagged = self.flagged()
        return lambda address: address in flagged

    def describe(self) -> str:
        bits = ", ".join(f"{k}={v}" for k, v in getattr(self, "params", {}).items())
        return f"{self.name}({bits})"


# --------------------------------------------- H1: shared first funder


def build_funding_clusters(
    first_funders: pd.DataFrame, size_basis: str = "component"
) -> dict[str, dict[str, Any]]:
    """Group addresses by common funding ancestry (guide 6.1).

    Draw an arrow funder -> funded, follow arrows back to the root, and every
    address with the same root lands in one cluster.

    ``size_basis``
        ``"component"`` counts every node in the component, funders included —
        the literal reading of the published heuristic, and the default.
        ``"funded"`` counts only nodes that appear as a funded address, which is
        the more defensible measure of "how many identities is this?". Results
        are reported under both; the choice moves cluster sizes by roughly one
        node and does not change any conclusion.
    """
    if size_basis not in ("component", "funded"):
        raise ValueError("size_basis must be 'component' or 'funded'")

    if len(first_funders) and "first_funder" not in first_funders.columns:
        raise ValueError(
            "the funding table has no 'first_funder' column, which means every "
            "collection attempt failed. Inspect the 'error' column of the "
            "checkpoint parquet, fix the cause, and re-run the collection stage "
            f"(failed rows retry automatically). {describe_failure(first_funders)}"
        )

    df = first_funders.dropna(subset=["first_funder"]) if len(first_funders) else first_funders
    graph = nx.Graph()
    funded_nodes: set[str] = set()
    for row in df.itertuples():
        funder = str(row.first_funder).lower()
        address = str(row.address).lower()
        graph.add_edge(funder, address)
        funded_nodes.add(address)

    out: dict[str, dict[str, Any]] = {}
    for cluster_id, component in enumerate(nx.connected_components(graph)):
        if size_basis == "component":
            size = len(component)
        else:
            size = len({n for n in component if n in funded_nodes})
        for node in component:
            out[node] = {"cluster_id": cluster_id, "cluster_size": size}
    return out


class SharedFunderHeuristic(Heuristic):
    """H1 — flag any address in a funding cluster of at least ``k`` members.

    This is the main event. An Olas operator funds its agents from one treasury,
    so the whole fleet becomes one cluster, and every member is accused.
    """

    name = "shared_funder"
    requires_funding = True

    def __init__(
        self,
        first_funders: pd.DataFrame,
        k: int = 5,
        size_basis: str = "component",
        clusters: dict[str, dict[str, Any]] | None = None,
    ):
        self.clusters = (
            clusters
            if clusters is not None
            else build_funding_clusters(first_funders, size_basis=size_basis)
        )
        self.k = k
        self.params = {"k": k, "size_basis": size_basis}

    def flag_fn(self) -> Callable[[str], bool]:
        clusters, k = self.clusters, self.k

        def flag(address: str) -> bool:
            info = clusters.get(address)
            return bool(info and info["cluster_size"] >= k)

        return flag

    def flagged(self) -> set[str]:
        return {a for a, i in self.clusters.items() if i["cluster_size"] >= self.k}

    def cluster_sizes(self, addresses: Iterable[str]) -> pd.Series:
        return pd.Series(
            {a: self.clusters.get(a, {}).get("cluster_size", 1) for a in addresses}
        )


# ----------------------------------------- H2: co-funding time window


class CoFundingWindowHeuristic(Heuristic):
    """H2 — many addresses first funded by one source inside a tight window.

    A fleet deployment is exactly this: the operator funds every agent in the
    minutes it takes to bring the service up.
    """

    name = "cofunding_window"
    requires_funding = True

    def __init__(
        self, first_funders: pd.DataFrame, window_hours: float = 24, min_group: int = 5
    ):
        self.df = first_funders
        self.window_hours = window_hours
        self.min_group = min_group
        self.params = {"window_hours": window_hours, "min_group": min_group}
        self._flagged: set[str] | None = None

    def flagged(self) -> set[str]:
        if self._flagged is not None:
            return self._flagged

        flagged: set[str] = set()
        df = self.df.dropna(subset=["first_funder", "first_funded_ts"])
        window = self.window_hours * 3600
        for _, group in df.groupby("first_funder"):
            group = group.sort_values("first_funded_ts")
            times = group.first_funded_ts.to_numpy(dtype=float)
            addresses = group.address.to_numpy()
            for i in range(len(times)):
                j = int(np.searchsorted(times, times[i] + window, side="right"))
                if j - i >= self.min_group:
                    flagged.update(addresses[i:j].tolist())
        self._flagged = flagged
        return flagged


# ------------------------------------- H3: behavioural similarity


class BehaviouralSimilarityHeuristic(Heuristic):
    """H3 — wallets behaving near-identically are assumed to share an operator.

    Software agents in a fleet run the same binary on the same schedule, so they
    form exactly the dense uniform cluster this looks for.
    """

    name = "behavioural"
    COLS = ("n_tx", "lifespan_days", "n_counterparties", "gap_cv")

    def __init__(
        self, activity: pd.DataFrame, eps: float = 0.5, min_samples: int = 5
    ):
        self.activity = activity
        self.eps = eps
        self.min_samples = min_samples
        self.params = {"eps": eps, "min_samples": min_samples}
        self._flagged: set[str] | None = None
        self.labels_: pd.Series | None = None

    def flagged(self) -> set[str]:
        if self._flagged is not None:
            return self._flagged

        df = self.activity.drop_duplicates("address")
        cols = [c for c in self.COLS if c in df.columns]
        if not len(df) or not cols:
            self._flagged = set()
            return self._flagged

        X = df[cols].astype(float).fillna(0.0)
        Xs = StandardScaler().fit_transform(X)
        labels = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit_predict(Xs)
        self.labels_ = pd.Series(labels, index=df.address.values, name="behaviour_cluster")
        # -1 is DBSCAN noise; everything else is a tight behavioural group.
        self._flagged = set(df.address[labels != -1])
        return self._flagged


# --------------------------------------- H4: classical airdrop rules


def classic_rule_row(
    row: dict[str, Any] | pd.Series,
    max_age_days: float = 90,
    max_counterparties: int = 5,
    max_gap_cv: float = 0.5,
) -> bool:
    """Young + narrow + metronomic = the classic farmer profile.

    A legitimate agent fleet satisfies all three by design: deployed recently,
    purpose-built, and running on a timer because it is software.
    """
    get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
    lifespan = get("lifespan_days", None)
    counterparties = get("n_counterparties", None)
    gap_cv = get("gap_cv", None)

    young = lifespan is not None and not pd.isna(lifespan) and lifespan < max_age_days
    narrow = (
        counterparties is not None
        and not pd.isna(counterparties)
        and counterparties < max_counterparties
    )
    robotic = gap_cv is not None and not pd.isna(gap_cv) and gap_cv < max_gap_cv
    return bool(young and narrow and robotic)


class ClassicRulesHeuristic(Heuristic):
    """H4 — the simple threshold rules used in practice."""

    name = "classic_rules"

    def __init__(
        self,
        activity: pd.DataFrame,
        max_age_days: float = 90,
        max_counterparties: int = 5,
        max_gap_cv: float = 0.5,
    ):
        self.activity = activity
        self.params = {
            "max_age_days": max_age_days,
            "max_counterparties": max_counterparties,
            "max_gap_cv": max_gap_cv,
        }
        self._flagged: set[str] | None = None

    def flagged(self) -> set[str]:
        if self._flagged is not None:
            return self._flagged
        df = self.activity.drop_duplicates("address")
        hits = df.apply(lambda r: classic_rule_row(r, **self.params), axis=1)
        self._flagged = set(df.address[hits]) if len(df) else set()
        return self._flagged


# --------------------------------------- H5: reputation ranking


class TraceRankHeuristic(Heuristic):
    """H5 — PageRank on the funding graph; flag the low-reputation tail.

    A named prior method, and auditing a named method is more persuasive than
    auditing a generic one. Reputation propagates from funders to the addresses
    they fund, so an address funded by one fresh treasury inherits little of it —
    which is true of a new agent fleet exactly as it is of a Sybil ring.

    Run over the funding graph rather than a full payment graph; that is the
    edge set this project collects, and the substitution is documented in
    docs/METHODS.md.
    """

    name = "tracerank"
    requires_funding = True

    def __init__(
        self,
        first_funders: pd.DataFrame,
        percentile: float = 50.0,
        alpha: float = 0.85,
    ):
        self.df = first_funders
        self.percentile = percentile
        self.alpha = alpha
        self.params = {"percentile": percentile, "alpha": alpha}
        self._flagged: set[str] | None = None
        self.scores_: pd.Series | None = None

    def flagged(self) -> set[str]:
        if self._flagged is not None:
            return self._flagged

        df = self.df.dropna(subset=["first_funder"])
        if not len(df):
            self._flagged = set()
            return self._flagged

        graph = nx.DiGraph()
        for row in df.itertuples():
            graph.add_edge(str(row.first_funder).lower(), str(row.address).lower())

        scores = nx.pagerank(graph, alpha=self.alpha)
        addresses = [a.lower() for a in df.address]
        addr_scores = pd.Series({a: scores.get(a, 0.0) for a in addresses})
        self.scores_ = addr_scores
        cutoff = float(np.percentile(addr_scores.values, self.percentile))
        self._flagged = set(addr_scores[addr_scores <= cutoff].index)
        return self._flagged


# ------------------------------------------------------------- assembly


def build_detectors(
    first_funders: pd.DataFrame,
    activity: pd.DataFrame,
    k: int = 5,
    size_basis: str = "component",
) -> dict[str, Heuristic]:
    """All five detectors over one population's data.

    Call this once per population. Passing the concatenation of Olas and Hop
    data would fabricate cross-domain clusters.
    """
    return {
        "shared_funder": SharedFunderHeuristic(
            first_funders, k=k, size_basis=size_basis
        ),
        "cofunding_window": CoFundingWindowHeuristic(first_funders),
        "behavioural": BehaviouralSimilarityHeuristic(activity),
        "classic_rules": ClassicRulesHeuristic(activity),
        "tracerank": TraceRankHeuristic(first_funders),
    }
