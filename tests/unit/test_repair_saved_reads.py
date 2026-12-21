"""Keep optional saved evidence outside the required guidance budget."""

import json

from wairu.sessions.headless_repair import _DIAGNOSTIC_SECTION, _SAVED_READ_GUIDANCE, omit_saved_repair_reads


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
