from types import SimpleNamespace

import pytest

from wairu.sessions import darwin_dialogue


def test_dialogue_retains_both_ends_under_a_utf8_budget(monkeypatch):
    client = SimpleNamespace(config={})
    secret = "redaction-fixture-Q26Z"
    monkeypatch.setenv("DIALOGUE_FIXTURE_TOKEN", secret)
    base = {"engine": "lite", "sequence": 4, "verification": "failed", "outcome": "incomplete"}
    rows = [
        dict(base, turn_id="secret", prompt=f"previous {secret}", response="Do not repeat this."),
        dict(base, turn_id="latest", prompt='front-user\n' + '"猫' * 400 + 'end-user',
             response="front-reply\n" + "é" * 400 + "end-reply"),
        dict(base, turn_id="older", prompt="Earlier prompt", response="Earlier answer"),
    ]
    monkeypatch.setattr(darwin_dialogue, "read_dialogue", lambda *args, **kwargs: rows)
    dialogue = darwin_dialogue.capture_dialogue(None, "workspace", "parent", "lite", client, turns=3, byte_limit=480)
    context, receipt = darwin_dialogue.bind_dialogue("Current guidance π", dialogue)
    darwin_dialogue.validate_dialogue({"context": context, "prior_dialogue": receipt})
    assert receipt["bytes"] <= 480 and receipt["omitted_sensitive_pairs"] == 1
    assert receipt["sources"] == [{"turn_id": "latest", "engine": "lite", "sequence": 4, "clipped": True}]
    assert all(marker in context for marker in ("front-user", "end-user", "front-reply", "end-reply", "failed"))
    assert secret not in context and "Earlier answer" not in context
    with pytest.raises(ValueError, match="dialogue changed"):
        darwin_dialogue.validate_dialogue({"context": context.replace("front-user", "edit--user"),
                                          "prior_dialogue": receipt})
