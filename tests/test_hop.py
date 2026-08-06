"""Tests for the malicious-set construction from GitHub issues."""

from __future__ import annotations

import pandas as pd

from sybilfpr import hop

SYBIL_A = "0x" + "1" * 40
SYBIL_B = "0x" + "2" * 40
CONTRACT = "0x" + "3" * 40
REPORTER = "0x" + "4" * 40


class FakeGitHub(hop.GitHubClient):
    """Serves canned issues and comments without touching the network."""

    def __init__(self, issues, comments=None):
        super().__init__(token="", pause=0.0)
        self._issues = issues
        self._comments = comments or {}

    def paginate(self, path, per_page=100, **params):
        if path.endswith("/issues"):
            return list(self._issues)
        if path.endswith("/comments"):
            number = int(path.split("/issues/")[1].split("/")[0])
            return self._comments.get(number, [])
        return []


def test_pull_requests_are_not_treated_as_reports():
    client = FakeGitHub(
        [
            {"number": 1, "title": "report", "body": ""},
            {"number": 2, "title": "a PR", "body": "", "pull_request": {"url": "..."}},
        ]
    )
    assert [i["number"] for i in hop.fetch_validated_reports(client)] == [1]


def test_addresses_are_extracted_from_bodies_and_comments_with_provenance():
    client = FakeGitHub(
        issues=[{"number": 42, "title": "ring", "body": f"see {SYBIL_A}",
                 "comments": 1, "state": "closed"}],
        comments={42: [{"body": f"also {SYBIL_B}"}]},
    )
    reported = hop.extract_reported_addresses(
        client, hop.fetch_validated_reports(client)
    )
    assert set(reported.address) == {SYBIL_A, SYBIL_B}
    assert set(reported.issue) == {42}
    assert set(reported.report_title) == {"ring"}


def test_addresses_are_lowercased():
    client = FakeGitHub([{"number": 1, "title": "t", "body": "0x" + "AB" * 20}])
    reported = hop.extract_reported_addresses(client, client.paginate("/x/issues"))
    assert list(reported.address) == ["0x" + "ab" * 20]


def test_the_zero_address_is_ignored():
    client = FakeGitHub([{"number": 1, "title": "t", "body": "0x" + "0" * 40}])
    reported = hop.extract_reported_addresses(client, client.paginate("/x/issues"))
    assert reported.empty


def test_only_addresses_removed_from_eligibility_become_labels():
    """The second stage is what makes the label strong.

    A report mentions a sybil, a contract, and the reporter's own wallet. Only
    the sybil was removed from the airdrop, so only it is labelled: a human
    reviewer accepted the report and the project acted on it financially.
    """
    reported = pd.DataFrame(
        [
            {"address": SYBIL_A, "issue": 1, "report_title": "ring"},
            {"address": CONTRACT, "issue": 1, "report_title": "ring"},
            {"address": REPORTER, "issue": 1, "report_title": "ring"},
        ]
    )
    eligible = {CONTRACT, REPORTER}
    adjudicated = hop.adjudicate(reported, eligible)
    malicious = hop.build_malicious_set(adjudicated)

    assert list(malicious.address) == [SYBIL_A]
    assert set(malicious.label) == {"sybil"}
    assert set(malicious.source) == {"hop_valid_report"}

    summary = hop.adjudication_summary(adjudicated)
    assert summary["n_removed_from_eligibility"] == 1
    assert summary["n_still_eligible_dropped"] == 2


def test_an_address_reported_twice_is_labelled_once():
    reported = pd.DataFrame(
        [
            {"address": SYBIL_A, "issue": 1, "report_title": "a"},
            {"address": SYBIL_A, "issue": 2, "report_title": "b"},
        ]
    )
    malicious = hop.build_malicious_set(hop.adjudicate(reported, set()))
    assert len(malicious) == 1


def test_matched_sample_equalises_population_size():
    """Cluster size scales with population size, so 5,700 vs 648 is not a fair
    comparison (Change 7, rule 2)."""
    malicious = pd.DataFrame({"address": [f"0x{i}" for i in range(5000)]})
    matched = hop.matched_sample(malicious, n=648, seed=42)
    assert len(matched) == 648
    assert list(matched.address) == list(hop.matched_sample(malicious, 648, 42).address)


def test_matched_sample_never_upsamples():
    malicious = pd.DataFrame({"address": ["a", "b"]})
    assert len(hop.matched_sample(malicious, n=100)) == 2


def test_eligibility_loader_parses_an_address_list():
    class FakeSession:
        def get(self, url, timeout=None):
            class R:
                status_code = 200
                text = f"{SYBIL_A}\n{SYBIL_B.upper()}\n\n# comment\n"

                def raise_for_status(self):
                    return None

            return R()

    eligible = hop.load_eligible_addresses(["http://x"], session=FakeSession())
    assert eligible == {SYBIL_A, SYBIL_B}


def test_eligibility_loader_falls_back_to_the_second_branch():
    class FlakySession:
        def __init__(self):
            self.seen = []

        def get(self, url, timeout=None):
            self.seen.append(url)

            class R:
                def __init__(self, ok):
                    self.ok = ok
                    self.text = SYBIL_A if ok else ""

                def raise_for_status(self):
                    if not self.ok:
                        raise RuntimeError("404")

            return R(len(self.seen) > 1)

    session = FlakySession()
    assert hop.load_eligible_addresses(["http://a", "http://b"], session=session)
    assert len(session.seen) == 2
