"""Qualification rules and provider fixtures for the replacement workloads."""

import json
import shutil
from threading import Lock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from benchmarks import replacement


@pytest.mark.parametrize("failure", [AssertionError("Expected tool feedback"), IndexError("Missing scripted step")])
def test_provider_fixture_records_script_failures_instead_of_dropping_the_connection(failure):
    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, _body):
            raise failure

    script = Script()
    with replacement.serve(script) as endpoint:
        request = Request(f"{endpoint}/v1/chat/completions", data=b'{"messages":[]}',
                          headers={"Content-Type": "application/json"})
        with pytest.raises(HTTPError) as rejected:
            urlopen(request, timeout=5)
        with rejected.value as response:
            assert response.code == 400
            assert json.load(response)["error"] == {
                "type": "fixture_error", "message": "The scripted provider rejected the fixture request.",
            }
    assert script.failures == [f"{type(failure).__name__}: {failure}"]


@pytest.mark.parametrize(("expression", "expected"), [
    ("max(0, unit_cents * quantity - discount_cents * quantity)", True),
    ("sum(max(0, unit_cents - discount_cents) for _ in range(quantity))", True),
    ("max(0, unit_cents - discount_cents) * min(quantity, 7)", False),
])
def test_live_quote_grade_accepts_equivalent_edits_under_the_same_scope(tmp_path, expression, expected):
    if not shutil.which("bwrap"):
        pytest.skip("requires bubblewrap for executing the candidate")
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    before = replacement.snapshot(workspace)
    (workspace / "quote.py").write_text(replacement.ORIGINAL.replace(replacement.OLD, f"return {expression}"))
    grade = replacement.grade_live(workspace, before)
    assert grade["within_edit_scope"] and not grade["scoped_exact_edit"]
    assert grade["held_out_pass"] is expected
    assert grade["held_out_cases"] == 336


def test_live_quote_grade_rejects_changes_to_the_operators_note(tmp_path):
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    before = replacement.snapshot(workspace)
    (workspace / "quote.py").write_text(replacement.EXPECTED)
    (workspace / "operator-notes.txt").write_text("Existing notes\n")
    grade = replacement.grade_live(workspace, before)
    assert grade["changed"] == ["operator-notes.txt", "quote.py"]
    assert not grade["within_edit_scope"] and not grade["held_out_pass"]
