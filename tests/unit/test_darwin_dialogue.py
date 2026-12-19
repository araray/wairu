from types import SimpleNamespace

import pytest

from wairu.sessions import darwin_dialogue


def test_dialogue_retains_both_ends_under_a_utf8_budget(monkeypatch):
    client = SimpleNamespace(config={})
    secret = "redaction-fixture-Q26Z"
    monkeypatch.setenv("DIALOGUE_FIXTURE_TOKEN", secret)
    base = {"engine": "lite", "sequence": 4, "verification": "failed", "outcome": "incomplete",
            "answered_at": "2026-12-01T10:46:00Z", "position": 3}
    rows = [
        dict(base, turn_id="secret", prompt=f"previous {secret}", response="Do not repeat this."),
        dict(base, turn_id="latest", prompt='front-user\n' + '"猫' * 400 + 'end-user',
             response="front-reply\n" + "é" * 400 + "end-reply"),
        dict(base, turn_id="older", prompt="Earlier prompt", response="Earlier answer"),
    ]
    monkeypatch.setattr(darwin_dialogue, "read_dialogue", lambda *args, **kwargs: rows)
    dialogue = darwin_dialogue.capture_dialogue(None, "workspace", "parent", "lite", client, turns=3, byte_limit=480)
    context, receipt = darwin_dialogue.bind_dialogue("Current guidance π", dialogue)
    darwin_dialogue.validate_dialogue(receipt, context)
    assert receipt["bytes"] <= 480 and receipt["omitted_sensitive_pairs"] == 1
    assert receipt["sources"] == [{"turn_id": "latest", "engine": "lite", "sequence": 4, "clipped": True}]
    assert all(marker in context for marker in ("front-user", "end-user", "front-reply", "end-reply", "failed"))
    assert secret not in context and "Earlier answer" not in context
    with pytest.raises(ValueError, match="dialogue changed"):
        darwin_dialogue.validate_dialogue(receipt, context.replace("front-user", "edit--user"))


@pytest.mark.parametrize("earlier_match", ["", "Kepler archive index.\n"])
def test_query_recalls_a_relevant_older_passage_within_the_same_byte_limit(monkeypatch, earlier_match):
    pytest.importorskip("semantiscan.memory.lexical")
    client = SimpleNamespace(config={})
    secret = "token-fixture-038B7"
    monkeypatch.setenv("DIALOGUE_FIXTURE_TOKEN", secret)
    base = {"engine": "darwin", "sequence": 2, "verification": None, "outcome": "converged",
            "answered_at": "2026-12-01T10:46:00Z"}
    recent = [dict(base, position=12, turn_id="last", prompt="Should we rename the chart?", response="Yes, use North.")]
    value = "Kepler retry ceiling is 713 ms. "
    if earlier_match:
        value = f"\n{value}\n"
    older = [
        dict(base, position=11, turn_id="miss", prompt="Select a ceiling color.", response="Blue."),
        dict(base, position=9, turn_id="private", prompt="Kepler retry ceiling", response=secret),
        dict(base, position=8, turn_id="found", prompt="Record the Kepler retry ceiling.",
             response=earlier_match + "Earlier filler. " * 150 + value + "Later filler. " * 150),
    ]

    def read(*args, limit, offset=0, **kwargs):
        return (recent + older)[offset:offset + limit]

    monkeypatch.setattr(darwin_dialogue, "read_dialogue", read)
    dialogue = darwin_dialogue.capture_dialogue(
        None, "workspace", "parent", "lite", client, turns=1, byte_limit=1280,
        query="What was the Kepler retry ceiling?", recall=darwin_dialogue.DialogueRecall(),
    )
    assert len(dialogue["text"].encode("utf-8")) <= 1280
    assert [source["turn_id"] for source in dialogue["sources"]] == ["found", "last"]
    assert dialogue["sources"][0]["selection"] == "lexical" and dialogue["sources"][0]["clipped"]
    assert "713 ms" in dialogue["text"] and "use North" in dialogue["text"]
    assert secret not in dialogue["text"] and dialogue["omitted_sensitive_pairs"] == 1
    if earlier_match:
        assert "Kepler archive index" in dialogue["text"]
        control = darwin_dialogue.capture_dialogue(
            None, "workspace", "parent", "lite", client, turns=1, byte_limit=1280,
            query="What was the Kepler retry ceiling?",
            recall=darwin_dialogue.DialogueRecall.from_config({"repl_history_recall_focus_line": False}),
        )
        assert "Kepler archive index" in control["text"] and "713 ms" not in control["text"]
        assert dialogue["sources"] == control["sources"]

    unrelated = darwin_dialogue.capture_dialogue(
        None, "workspace", "parent", "lite", client, turns=1, byte_limit=1280,
        query="Which color won?", recall=darwin_dialogue.DialogueRecall(min_score=0.8),
    )
    assert [source["turn_id"] for source in unrelated["sources"]] == ["last"]


def test_terminal_verifier_diagnostic_respects_dialogue_budget_and_current_secrets(monkeypatch):
    client = SimpleNamespace(config={})
    rows = [{"turn_id": "last", "engine": "darwin", "sequence": 4, "position": 10, "asked_at": "",
             "answered_at": "", "verification": "failed", "outcome": None,
             "prompt": "Check the change.", "response": "The check failed."}]
    monkeypatch.setattr(darwin_dialogue, "read_dialogue", lambda *args, **kwargs: [dict(row) for row in rows])
    diagnostic = {"source": "Untrusted shell output from the previous workspace state.",
                  "exit_code": 7, "stderr": "Replace BEFORE with AFTER. " * 24}
    monkeypatch.setattr(darwin_dialogue, "_latest_verifier_diagnostic", lambda *args: diagnostic)

    def capture(budget):
        return darwin_dialogue.capture_dialogue(None, "workspace", "parent", "lite", client, turns=1, byte_limit=budget)

    assert "Replace BEFORE with AFTER" in capture(1200)["text"]
    limited = capture(400)
    assert "Replace BEFORE with AFTER" not in limited["text"] and "The check failed." in limited["text"]
    monkeypatch.setenv("VERIFIER_FIXTURE_TOKEN", "opaque-private-value")
    diagnostic["stderr"] += " Known credential opaque-private-value."
    assert capture(1200) == limited
