"""Keep optional saved evidence outside the required guidance budget."""

import json

from wairu.sessions.headless_repair import (
    DEFAULT_DIAGNOSTIC_BYTES, _DIAGNOSTIC_SECTION, _SAVED_READ_GUIDANCE, omit_saved_repair_reads, repair_continuation_guidance,
)


def test_omit_saved_reads_preserves_the_task_and_the_other_evidence():
    task = "Investigate the failure." + _SAVED_READ_GUIDANCE
    base = f"Repair from evidence.\n\nOriginal task\n{task}"
    required = {"python_failure_sites": [{"path": "report.py", "line": 4}], "exit_code": 1}
    expanded = {**required, "saved_current_reads": [{"path": "rules.md", "content": "Read me."}]}
    plan = {
        "prompt": base.replace("Repair from evidence.", "Repair from evidence." + _SAVED_READ_GUIDANCE, 1)
        + _DIAGNOSTIC_SECTION + json.dumps(expanded),
        "headless_repair_saved_reads": [{"path": "rules.md"}],
        "tool_scope": ["read_file", "run_command"],
    }
    assert omit_saved_repair_reads(plan) == {
        "prompt": base + _DIAGNOSTIC_SECTION + json.dumps(required),
        "tool_scope": plan["tool_scope"],
    }
    assert "headless_repair_saved_reads" in plan


def test_compact_repair_guidance_keeps_required_text_and_source_coordinates():
    task = "Original task\nPreserve the output format.\n\nCurrent repair instructions\nKeep the staged note."
    quoted = "Only quote in the opening." * 32
    source = {"path": "report.py", "line": 17, "exception": "RuntimeError"}
    numbered = {**source, "first_line": 15, "lines": [quoted], "next_read": {"path": "report.py", "offset": 15}}
    compiler = {"path": "main.cpp", "first_line": 6, "lines": [quoted]}
    caller = {"path": "client.py", "calls": [{"start_line": 5, "excerpt": quoted, "generator_argument": True}]}
    earlier = {"path": "spec.md", "revision": "sha256:" + "d" * 64, "tool": "read_file", "content": quoted}
    required = {"exit_code": 1, "python_failure_sites": [source], "stderr": {"text": "An exact runtime error."}}
    context = {**required, "current_python_source": [numbered], "current_compiler_source": [compiler],
               "python_caller_candidates": [caller], "saved_current_reads": [earlier]}
    opening = task + _DIAGNOSTIC_SECTION + json.dumps(context)
    continuation = repair_continuation_guidance(opening)
    assert continuation.startswith(task) and quoted not in continuation
    body = json.loads(continuation.partition(_DIAGNOSTIC_SECTION)[2])
    assert {key: body[key] for key in required} == required
    assert body["current_python_source"] == [{key: value for key, value in numbered.items() if key != "lines"}]
    assert body["current_compiler_source"] == [{"path": "main.cpp", "first_line": 6}]
    assert body["python_caller_candidates"] == [{"path": "client.py", "calls": [{"start_line": 5, "generator_argument": True}]}]
    assert body["saved_current_reads"] == [{key: value for key, value in earlier.items() if key != "content"}]


def test_previous_repair_series_keeps_full_pinned_guidance(tmp_path, monkeypatch):
    from wairu.cli.headless_repair import repair_planner
    from wairu.sessions import headless_repair
    from wairu.sessions.journal import contract_digest

    v2_policy = contract_digest({
        "instruction": "", "diagnostic_bytes": DEFAULT_DIAGNOSTIC_BYTES, "require_edit": [], "focus": False,
        "max_tool_rounds": None, "compiler_context": (0, 2), "caller_seconds": 0, "regression_feedback": True,
        "revisioned_reads": True, "python_context": (4096, 3), "saved_read_context": (6144, 3),
    })
    monkeypatch.setattr(headless_repair, "read_headless_repair", lambda *args, **kwargs: {
        "max_tool_rounds": 4, "tool_scope": ["read_file"],
    })
    old, original = repair_planner(None, str(tmp_path), {}, expected_policy=v2_policy)
    new, current = repair_planner(None, str(tmp_path), {})
    assert original == v2_policy and current != original
    assert "headless_repair_guidance" not in old("failed", True)
    assert new("failed", True)["headless_repair_guidance"] == headless_repair.REPAIR_GUIDANCE_VERSION
