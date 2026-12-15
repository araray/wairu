"""Exercise public examples offline, against the same decision rules as the CLI."""

import json
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path
from xml.etree import ElementTree

import pytest

from wairu.sessions.council_decision import voting_support

DOCS = Path(__file__).resolve().parents[2] / "docs"
EXAMPLES = DOCS / "examples"


@pytest.mark.parametrize(
    ("source", "outcome", "exit_code"),
    [("ok.jsonl", "ok", 0), ("unknown.jsonl", "unsettled", 1)],
)
def test_example_stream_reader(source, outcome, exit_code):
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "read_stream.py")],
        input=(EXAMPLES / source).read_bytes(),
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == exit_code, result.stderr
    assert json.loads(result.stdout)["status"] == outcome
    assert b"response" not in result.stdout


def test_example_reader_rejects_a_truncated_stream():
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "read_stream.py")],
        input=(EXAMPLES / "ok.jsonl").read_bytes().splitlines(keepends=True)[0],
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 65
    assert b"No result frame" in result.stderr
    assert not result.stdout


def test_diagrams_have_accessible_descriptions_and_an_atlas_entry():
    diagrams = DOCS / "diagrams"
    atlas = (diagrams / "README.md").read_text(encoding="utf-8")
    for path in diagrams.glob("*.svg"):
        svg = ElementTree.parse(path).getroot()
        assert svg.get("viewBox"), path.name
        assert svg.findtext("{*}title", "").strip(), path.name
        assert svg.findtext("{*}desc", "").strip(), path.name
        assert f"({path.name})" in atlas, path.name


def test_library_lab_matches_ordinary_vote_support():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to run the standalone Council lab calculation")

    # Evaluate the same pure function as the page, without a browser or provider.
    html = (DOCS / "lab" / "index.html").read_text(encoding="utf-8")
    tally = html[html.index("function tally("):html.index("function refresh(")]
    cases = list(product(product(range(3), repeat=3), (False, True), (False, True)))
    result = subprocess.run(
        [node, "-e", tally + """
            const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
            console.log(JSON.stringify(cases.map(args => tally(...args))));
        """],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    for case, rows in zip(cases, json.loads(result.stdout), strict=True):
        votes, alias, require_operations = case
        # Three distinct routes. The second route may report the first model.
        seats = ("access", "evidence", "operations")
        required = ["operations"] if require_operations else []
        assert [row["label"] for row in rows] == ["Sunday", "Evenings"]
        for option, row in enumerate(rows):
            agreeing = [
                {
                    "seat": seats[i],
                    "resolved": f"lab:{seats[i]}",
                    "reported_model": "access" if alias and i == 1 else seats[i],
                }
                for i, vote in enumerate(votes) if vote == option
            ]
            support = voting_support(agreeing, 2, required)
            assert row["votes"] == support["votes"], case
            assert row["models"] == support["distinct_model_identities"], case
            assert row["eligible"] == (not support["missing_required_seats"]), case
            assert row["passed"] == (not support["failed_checks"]), case
