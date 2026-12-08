"""The malicious set: Hop Protocol's adjudicated Sybil reports (Change 6).

There is no CSV to download. The labels live in the ``hop-protocol/hop-airdrop``
issue tracker, in the issues a human reviewer tagged *Valid Report*.

Two-stage labelling, and the second stage is what makes the label strong:

1. Extract every address mentioned in a validated report. This over-collects —
   issue bodies also contain contract addresses, exchange wallets, and the
   reporters' own addresses.
2. Keep only addresses that were subsequently **removed from the eligibility
   list**. Reported *and* removed means a reviewer accepted the report and the
   project acted on it financially. Addresses still eligible are dropped.

Domain shift is deliberate and is the argument, not a flaw: these heuristics
were built on airdrop-farming data and are now deployed against agent
economies. Showing that the transfer is unsafe is the contribution. Because of
it, the two funding graphs are analysed separately and never merged
(:func:`matched_sample` handles the size mismatch).
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Iterable, Mapping

import pandas as pd
import requests

from .addresses import RESERVED_ADDRESSES, ZERO_ADDRESS, is_reserved  # noqa: F401

# Exactly 40 hex digits, with no hex digit on either side. Without the
# boundaries the pattern also matches the first 40 digits of every 64-digit
# transaction hash quoted in a report, and those fragments are not addresses.
ADDR_RE = re.compile(r"(?<![0-9a-fA-F])0x[a-fA-F0-9]{40}(?![0-9a-fA-F])")
DEFAULT_REPO = "hop-protocol/hop-airdrop"
DEFAULT_LABEL = "Valid Report"
ELIGIBLE_URLS = (
    "https://raw.githubusercontent.com/hop-protocol/hop-airdrop/master/"
    "src/data/eligibleAddresses.txt",
    "https://raw.githubusercontent.com/hop-protocol/hop-airdrop/main/"
    "src/data/eligibleAddresses.txt",
)

# The zero address and the precompiles appear in reports but are never the
# subject of one; see :mod:`sybilfpr.addresses`. ``ZERO_ADDRESS`` is re-exported
# above for callers that imported it from here.


def extract_addresses(text: str) -> list[str]:
    """Distinct addresses mentioned in ``text``, lower-cased, in order of first
    appearance.

    Lower-casing happens **before** de-duplication, so a checksummed and a
    lower-case spelling of one address give one result, not two. Reserved
    addresses (zero, precompiles) are dropped.
    """
    seen: dict[str, None] = {}
    for match in ADDR_RE.findall(text or ""):
        address = match.lower()
        if address not in RESERVED_ADDRESSES:
            seen.setdefault(address)
    return list(seen)


class GitHubClient:
    """Minimal GitHub REST client with pagination and secondary-limit backoff.

    A fine-grained personal access token needs no scopes for a public repo and
    lifts the limit from 60 to 5,000 requests an hour.
    """

    API = "https://api.github.com"

    def __init__(
        self,
        token: str = "",
        session: requests.Session | None = None,
        pause: float = 0.5,
        max_retries: int = 5,
    ):
        self.session = session or requests.Session()
        self.headers = {"Accept": "application/vnd.github+json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.pause = pause
        self.max_retries = max_retries

    def get(self, path: str, **params: Any) -> Any:
        delay = 2.0
        for _ in range(self.max_retries):
            resp = self.session.get(
                f"{self.API}{path}", headers=self.headers, params=params, timeout=30
            )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (403, 429):  # rate limited / abuse detection
                wait = float(resp.headers.get("retry-after", delay))
                time.sleep(wait)
                delay *= 2
                continue
            resp.raise_for_status()
        raise RuntimeError(f"GitHub request failed after retries: {path}")

    def paginate(self, path: str, per_page: int = 100, **params: Any) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            batch = self.get(path, per_page=per_page, page=page, **params)
            if not batch:
                break
            out.extend(batch)
            if len(batch) < per_page:
                break
            page += 1
            time.sleep(self.pause)
        return out


def fetch_validated_reports(
    client: GitHubClient, repo: str = DEFAULT_REPO, label: str = DEFAULT_LABEL
) -> list[dict]:
    """Every issue carrying the ``Valid Report`` label, open or closed."""
    issues = client.paginate(
        f"/repos/{repo}/issues", labels=label, state="all"
    )
    # The issues endpoint also returns pull requests; they are not reports.
    return [i for i in issues if "pull_request" not in i]


def fetch_issue_comments(
    client: GitHubClient,
    issues: list[dict],
    repo: str = DEFAULT_REPO,
    progress: Callable[[Iterable], Iterable] | None = None,
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Comment threads of every report that has one.

    Returns ``(comments, failures)``. ``comments`` maps the issue number (as a
    string, so the mapping survives a JSON round trip) to the list of comment
    objects; ``failures`` maps an issue number to the error that stopped its
    thread from being fetched. A failed thread is **recorded, never silently
    skipped**: addresses that only appear in a comment cannot be extracted
    without it, and the caller has to be able to say so.
    """
    comments: dict[str, list[dict]] = {}
    failures: dict[str, str] = {}
    iterator = progress(issues) if progress else issues
    for issue in iterator:
        number = issue["number"]
        if not issue.get("comments", 0):
            continue
        try:
            comments[str(number)] = client.paginate(
                f"/repos/{repo}/issues/{number}/comments"
            )
        except Exception as exc:  # noqa: BLE001 - recorded for the caller
            failures[str(number)] = str(exc)
        time.sleep(client.pause)
    return comments, failures


def slim_comments(comments: Mapping[Any, list[dict]]) -> dict[str, list[dict]]:
    """Keep the fields of each comment that extraction and provenance need.

    The saved file sits next to ``hop_issues.json`` so the extraction can be
    re-run offline; the commenters' profile metadata is not needed for that.
    """
    keep = ("id", "html_url", "created_at", "updated_at", "body")
    return {
        str(number): [{k: c.get(k) for k in keep} for c in thread]
        for number, thread in comments.items()
    }


def _comment_threads(comments: Mapping[Any, list[dict]] | None, number: Any) -> list[dict]:
    if not comments:
        return []
    return comments.get(str(number)) or comments.get(number) or []


def extract_reported_addresses(
    client: GitHubClient | None,
    issues: list[dict],
    repo: str = DEFAULT_REPO,
    progress: Callable[[Iterable], Iterable] | None = None,
    comments: Mapping[Any, list[dict]] | None = None,
) -> pd.DataFrame:
    """Addresses mentioned in each report, keeping provenance.

    Provenance matters: it lets a reader trace any labelled address back to the
    issue a human adjudicated. ``in_body`` and ``in_comments`` say where in the
    issue the address was found.

    With ``comments`` supplied (the mapping :func:`fetch_issue_comments`
    returns, or the saved ``hop_issue_comments.json``), nothing is fetched and
    ``client`` may be ``None`` - this is the offline, reproducible path. Without
    it the comment threads are fetched here; a thread that cannot be fetched
    raises rather than being skipped.
    """
    if comments is None:
        if client is None:
            raise ValueError("either a client or saved comments is required")
        comments, failures = fetch_issue_comments(client, issues, repo=repo)
        if failures:
            raise RuntimeError(
                f"could not fetch the comment thread of {len(failures)} report(s): "
                f"{failures}"
            )

    rows: list[dict] = []
    iterator = progress(issues) if progress else issues
    for issue in iterator:
        number = issue["number"]
        in_body = extract_addresses(issue.get("body") or "")
        thread = _comment_threads(comments, number)
        in_comments = extract_addresses(
            "\n".join((c.get("body") or "") for c in thread)
        )
        body_set, comment_set = set(in_body), set(in_comments)
        for addr in dict.fromkeys([*in_body, *in_comments]):
            rows.append(
                {
                    "address": addr,
                    "issue": number,
                    "report_title": issue.get("title", ""),
                    "issue_state": issue.get("state", ""),
                    "in_body": addr in body_set,
                    "in_comments": addr in comment_set,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["address", "issue", "report_title", "issue_state", "in_body", "in_comments"],
    )


def load_eligible_addresses(
    urls: Iterable[str] = ELIGIBLE_URLS, session: requests.Session | None = None
) -> set[str]:
    """The post-adjudication eligibility list."""
    session = session or requests.Session()
    last_error: Exception | None = None
    for url in urls:
        try:
            resp = session.get(url, timeout=60)
            resp.raise_for_status()
            # Lowercase before the prefix test: a checksummed or upper-cased
            # entry that failed the test would be treated as *not* eligible,
            # and so would be mislabelled as an adjudicated Sybil.
            return {
                stripped
                for line in resp.text.splitlines()
                if (stripped := line.strip().lower()).startswith("0x")
            }
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"could not fetch the eligibility list: {last_error}")


def adjudicate(reported: pd.DataFrame, eligible: set[str]) -> pd.DataFrame:
    """Keep only reported addresses that were actually removed from eligibility.

    Returns the full reported table annotated with ``still_eligible`` and
    ``label``, so the drop count can be reported rather than hidden.
    """
    out = reported.drop_duplicates(subset=["address", "issue"]).copy()
    out["still_eligible"] = out.address.isin(eligible)
    return out


def build_malicious_set(adjudicated: pd.DataFrame) -> pd.DataFrame:
    """Final positive class: reported *and* removed."""
    removed = adjudicated[~adjudicated.still_eligible].drop_duplicates("address")
    # Belt and braces: extraction already drops these, but the set may also be
    # rebuilt from a table written before it did.
    removed = removed[~removed.address.map(is_reserved)]
    cols = [c for c in ("address", "issue", "report_title") if c in removed.columns]
    return (
        removed[cols]
        .assign(label="sybil", source="hop_valid_report")
        .reset_index(drop=True)
    )


def adjudication_summary(adjudicated: pd.DataFrame) -> dict[str, Any]:
    unique = adjudicated.drop_duplicates("address")
    return {
        "n_reports": int(adjudicated.issue.nunique()),
        "n_addresses_mentioned": int(len(unique)),
        "n_removed_from_eligibility": int((~unique.still_eligible).sum()),
        "n_still_eligible_dropped": int(unique.still_eligible.sum()),
    }


# ------------------------------------------------------ cross-domain hygiene


def matched_sample(
    malicious: pd.DataFrame, n: int, seed: int = 42
) -> pd.DataFrame:
    """Size-matched malicious sample (Change 7, rule 2).

    Cluster size scales with population size, so comparing cluster-size
    distributions between 5,700 sybils and 648 fleet addresses is not a fair
    comparison. Match the sizes first.
    """
    if n >= len(malicious):
        return malicious.copy()
    return malicious.sample(n=n, random_state=seed).reset_index(drop=True)


def hop_first_funder_rows(
    explorer,
    addresses: Iterable[str],
    chain_ids: Iterable[int],
    progress: Callable[[Iterable], Iterable] | None = None,
) -> pd.DataFrame:
    """First funder for Hop addresses, searched across L1 and rollups (Change 7).

    If L1 coverage comes out below ~80%, most of the shortfall is addresses
    funded on an L2; the multichain search handles that and records which chain
    each hit came from so per-chain coverage can be reported.
    """
    addresses = list(addresses)
    iterator = progress(addresses) if progress else addresses
    return pd.DataFrame(
        [explorer.first_inbound_multichain(a, chain_ids) for a in iterator]
    )

