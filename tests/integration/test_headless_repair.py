"""Start a new headless repair from a settled verifier and its archived output."""

import json
import os
import shlex
import shutil
import signal
import sys
from pathlib import Path
from threading import Lock

import pytest

from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("rolling", [False, True], ids=["full-history", "compacted-history"])
def test_repair_reuses_only_current_native_reads_from_its_ancestors(tmp_path, rolling):
    from benchmarks import replacement as fixture

    if not hasattr(signal, "SIGKILL"):
        pytest.skip("requires POSIX process kill")
    workspace = tmp_path / "work"
    workspace.mkdir()
    rules = workspace / "rules.md"
    rules_text = "The correct label is READY.\n"
    rules.write_text(rules_text)
    (workspace / "stale.md").write_text("Obsolete source from the initial turn.\n")
    (workspace / "metadata.txt").write_text("First row\nThe stable range.\n")
    report = workspace / "report.py"
    suffix = "# " + "historical read evidence " * 320 + "\n" if rolling else ""
    report.write_text('LABEL = "BUSY"\n' + suffix)
    (workspace / "verify.py").write_text('from report import LABEL\nassert LABEL == "READY"\n')
    command = f"{shlex.quote(sys.executable)} -B verify.py"
    tools = "read_file,read_file_lines,read_file_ranges,edit_file,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request == 1:
                return [("rules", "read_file", {"path": "rules.md"}),
                        ("stale", "read_file", {"path": "stale.md"}),
                        ("report", "read_file_lines", {"path": "report.py", "limit": 1}),
                        ("range", "read_file_ranges", {"ranges": [{"path": "metadata.txt", "offset": 2, "limit": 1}]})]
            if request in (2, 4, 8):
                return f"verify-{request}", "run_command", {"command": command}
            if request == 6:
                text = json.dumps(body["messages"])
                assert "saved_current_reads" in text and rules_text.strip() in text
                assert "Obsolete source" not in text and '1|LABEL =' in text
                assert "2|The stable range." in text and "First row" not in text
                return "inspect-report", "read_file_lines", {"path": "report.py"}
            if request == 7:
                messages = body["messages"]
                guidance = messages[-1]["content"]
                assert "Read the rules and verify the report." in guidance
                assert "check_result_at" in guidance and "rules.md" in guidance
                assert "Quoted source was included in the opening history" in guidance
                assert rules_text.strip() not in guidance and '2|The stable range.' not in guidance
                copies = json.dumps(messages).count(rules_text.strip())
                assert copies <= 1 if rolling else copies == 1
                return "repair", "edit_file", {"path": "report.py", "edits": [{"old": "BUSY", "new": "READY"}]}
            assert request in (3, 5, 9)
            if request == 9:
                assert "Read the rules and verify the report." in body["messages"][-1]["content"]
            return "The verifier passed." if request == 9 else "The verifier failed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])
        profile_text = (profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                        .replace('thinking="disabled"\n', "") + "\nrevisioned_file_reads=false\n"
                        "\n[wairu.plugins.files]\nbatch_reads=true\n")
        if rolling:
            profile_text += "\n[wairu.compaction]\nrepair_history_bytes=2048\nkeep_recent=2\n"
        profile.write_text(profile_text)
        entry = Path(sys.executable).with_name("wairu")

        def run(*args, expected=0, cut=None):
            executable = sys.executable if cut else entry
            code, expired, out, err = fixture.invoke(
                executable, [*(["-c", cut] if cut else []), *flags[:2], *args], env, workspace, 75,
            )
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out) if out else {}, err

        initial, _ = run("-p", "Read the rules and verify the report.", "--model", f"deepseek:{fixture.MODEL}",
                         "--record-turn", "--output-format", "json", "--tool-scope", tools, "--allowed-tools", tools,
                         "--require-check", command, "--max-tool-rounds", "4", expected=9)
        failed, _ = run("turn", "repair", initial["turn_id"], "--saved-read-bytes", "0", "--output-format", "json", expected=9)
        (workspace / "stale.md").write_text("Updated outside the previous turn.\n")
        args = ("turn", "repair", failed["turn_id"], "--require-edit", "report.py", "--output-format", "json")
        planned, _ = run(*args, "--plan")
        expected_rows = {"rules.md": "read_file", "report.py": "read_file_lines", "metadata.txt": "read_file_ranges"}
        assert {row["path"]: row["tool"] for row in planned["headless_repair_saved_reads"]} == expected_rows
        assert {row["turn_id"] for row in planned["headless_repair_saved_reads"]} == {initial["turn_id"]}
        assert planned["headless_repair_guidance"] == 1
        disabled, _ = run(*args, "--saved-read-bytes", "0", "--plan")
        assert "headless_repair_saved_reads" not in disabled and len(script.requests) == 5
        profile.write_text(profile_text + "\n[wairu.plugins.shell]\nmax_read_size=8\n")
        restricted, _ = run(*args, "--plan")
        assert {row["path"] for row in restricted["headless_repair_saved_reads"]} == {"report.py", "metadata.txt"}
        profile.write_text(profile_text)

        cut = """
import os, signal
from wairu.cli.commands import print_cmd
from wairu.cli.main import main

original = print_cmd._open_headless_turn

async def open_turn(receipts, opening, **options):
    await original(receipts, opening, **options)
    if opening.get('headless_repair_saved_reads'):
        os.kill(os.getpid(), signal.SIGKILL)

print_cmd._open_headless_turn = open_turn
main()
"""
        run(*args, cut=cut, expected=-signal.SIGKILL)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [child] = [row for row in journal.streams(str(workspace), "coding")
                   if row["id"] not in {initial["turn_id"], failed["turn_id"]}]
        resume = args
        rules.write_text("Operator updated the expected label.\n")
        changed, _ = run(*resume, expected=1)
        assert changed["state"] == "repair_source_changed" and len(script.requests) == 5
        rules.write_text(rules_text)
        profile.write_text(profile_text + "\n[wairu.plugins.shell]\nmax_read_size=8\n")
        restricted, _ = run(*resume, expected=1)
        assert restricted["state"] in {"repair_source_changed", "contract_changed"}
        assert len(script.requests) == 5
        profile.write_text(profile_text)

        cut_after_feedback = """
import os, signal
from wairu.cli.main import main
from wairu.sessions.tool_dispatch import ToolDispatcher

original = ToolDispatcher._chat_recorded

async def chat(self, receipts, step, *args, **options):
    if step == 1 and receipts.opened.get('headless_repair_guidance'):
        os.kill(os.getpid(), signal.SIGKILL)
    return await original(self, receipts, step, *args, **options)

ToolDispatcher._chat_recorded = chat
main()
"""
        run(*resume, cut=cut_after_feedback, expected=-signal.SIGKILL)
        assert len(script.requests) == 6
        repaired, _ = run(*resume)
        assert repaired["required_check"]["status"] == "passed" and len(script.requests) == 9
        assert repaired["turn_id"] == child["id"]
        assert repaired["repair_series"]["attempts"] == [
            {"turn_id": child["id"], "closed": True, "source_turn_id": failed["turn_id"]}
        ]
        assert report.read_text() == 'LABEL = "READY"\n' + suffix
        if rolling:
            events = list(journal.replay(str(workspace), "coding", child["id"]))
            assert any(row["kind"] == "context.headless_compacted" for row in events)


@pytest.mark.parametrize("reader_granted", [True, False], ids=["granted", "withheld"])
def test_python_repair_reuses_the_exact_failed_declaration(tmp_path, reader_granted):
    from benchmarks import replacement as fixture

    if reader_granted and not hasattr(signal, "SIGKILL"):
        pytest.skip("requires POSIX process kill")
    workspace = tmp_path / "work"
    workspace.mkdir()
    path = workspace / "report.py"
    marker = "Use one stable sequence of report rows."
    before = (
        'def unrelated():\n    return "outside the declaration"\n\n'
        f'def report():\n    """{marker}"""\n    rows = ["right"]\n'
        '    value = rows[0]\n    value = value.strip()\n    value = value.lower()\n'
        '    return "wrong"\n'
    )
    failed = before.replace('return "wrong"', 'return rows[3]')
    corrected = failed.replace('return rows[3]', 'return value')
    path.write_text(before)
    (workspace / "verify.py").write_text('from report import report\nassert report() == "right"\n')
    command = f"{shlex.quote(sys.executable)} -B verify.py"
    tools = "read_file_lines,edit_file,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request == 1:
                return "new-candidate", "edit_file", {"path": "report.py", "edits": [{
                    "old": 'return "wrong"', "new": "return rows[3]",
                }]}
            if request in (2, 5):
                preview = {"output_tail_lines": 40} if request == 2 and not reader_granted else {}
                return f"verify-{request}", "run_command", {"command": command, **preview}
            if request == 4:
                text = json.dumps(body["messages"])
                assert "current_python_source" in text and marker in text
                assert "outside the declaration" not in text and "before running the verifier again" in text
                return "repair", "edit_file", {"path": "report.py", "edits": [{
                    "old": "return rows[3]", "new": "return value",
                }]}
            assert request in (3, 6)
            return "The verifier failed." if request == 3 else "The verifier passed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', ""))
        entry = Path(sys.executable).with_name("wairu")

        def run(*args, expected=0, cut=None, stale=False):
            executable = sys.executable if cut else entry
            code, expired, out, err = fixture.invoke(
                executable, [*(["-c", cut] if cut else []), *flags[:2], *args],
                {**env, **({"DRIFT_BEFORE_OPEN": "1"} if stale else {})}, workspace, 60,
            )
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return out, err

        output, _ = run("-p", "Fix the report and verify it.", "--model", f"deepseek:{fixture.MODEL}",
                        "--record-turn", "--output-format", "json", "--tool-scope", tools,
                        "--allowed-tools", tools if reader_granted else "edit_file,run_command",
                        "--require-check", command, "--max-tool-rounds", "4", expected=9)
        source_turn = json.loads(output)["turn_id"]
        base = ("turn", "repair", source_turn, "--diagnostic-bytes", "0", "--output-format", "json")
        output, _ = run(*base, "--plan")
        plan = json.loads(output)
        diagnostics = json.loads(plan["prompt"].partition("Recorded verifier diagnostics (JSON data)\n")[2])
        assert diagnostics["python_failure_sites"] == [{"path": "report.py", "line": 10,
                                                        "kind": "workspace_frame", "exception": "IndexError"}]
        if not reader_granted:
            assert "current_python_source" not in diagnostics and "headless_repair_python_sources" not in plan
            assert len(script.requests) == 3
            return
        [excerpt] = diagnostics["current_python_source"]
        assert excerpt["first_line"] == 4 and excerpt["numbered_row"] == 10
        assert excerpt["declaration"] == "report" and excerpt["lines"] == failed.splitlines()[3:]
        assert excerpt["verified_failure_revision"] is True
        assert plan["headless_repair_python_sources"] == [{"path": "report.py", "revision": excerpt["revision"]}]
        assert excerpt["next_read"] == {"path": "report.py", "offset": 4, "limit": 7, "expected_revision": excerpt["revision"]}
        output, _ = run(*base, "--python-source-bytes", "0", "--plan")
        assert "current_python_source" not in json.loads(output)["prompt"]
        path.write_text("# source changed before planning\n" + failed)
        output, _ = run(*base, "--plan")
        assert "python_failure_sites" in json.loads(output)["prompt"] and "current_python_source" not in json.loads(output)["prompt"]
        path.write_text(failed)

        cut = """
import os, signal
from pathlib import Path
from wairu.cli.commands import print_cmd
from wairu.cli.main import main

original = print_cmd._open_headless_turn

async def open_turn(receipts, opening, **options):
    if opening.get('headless_repair_python_sources') and os.environ.get('DRIFT_BEFORE_OPEN'):
        file = Path('report.py')
        file.write_text('# stale opening source\\n' + file.read_text())
    await original(receipts, opening, **options)
    if opening.get('headless_repair_python_sources'):
        os.kill(os.getpid(), signal.SIGKILL)

print_cmd._open_headless_turn = open_turn
main()
"""
        _, error = run(*base, cut=cut, stale=True, expected=1)
        assert b"Python repair source changed" in error and len(script.requests) == 3
        path.write_text(failed)
        run(*base, cut=cut, expected=-signal.SIGKILL)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [child] = [row for row in journal.streams(str(workspace), "coding") if row["id"] != source_turn]
        path.write_text("# stale resumed source\n" + failed)
        resume = ("--resume-turn", child["id"], "--output-format", "json")
        output, _ = run(*resume, expected=1)
        assert json.loads(output)["state"] == "repair_source_changed" and len(script.requests) == 3
        path.write_text(failed)
        profile.write_text(profile.read_text() + "\nrepair_python_source_bytes=0\n")
        output, _ = run(*resume)
        assert json.loads(output)["required_check"]["status"] == "passed"
        assert path.read_text() == corrected and len(script.requests) == 6


def test_compiler_repair_pins_authorized_excerpts_through_opening_recovery(tmp_path):
    from benchmarks import replacement as fixture

    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++ for the local compiler diagnostic")
    workspace = tmp_path / "work"
    workspace.mkdir()
    path = workspace / "main.cpp"
    previous = "// Exact local context for the compiler location.\nint result() { return missing_value; }\n"
    path.write_text(previous)
    command = f"{shlex.quote(compiler)} -std=c++17 -fsyntax-only main.cpp"
    tools = "read_file_lines,patch_file,run_command"
    marker = "Exact local context for the compiler location."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request in (1, 4):
                return f"check-{request}", "run_command", {"command": command}
            if request == 3:
                parts = json.dumps(body["messages"])
                assert "current_compiler_source" in parts and marker in parts
                return "patch", "patch_file", {"path": "main.cpp", "old_string": "missing_value", "new_string": "42"}
            assert request in (2, 5)
            return "The compiler rejected the old source." if request == 2 else "The compiler accepted the repair."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', ""))
        entry = Path(sys.executable).with_name("wairu")

        def run(*args, expected=0, host=entry):
            code, expired, output, error = fixture.invoke(host, [*flags[:2], *args], env, workspace, 55)
            assert code == expected and not expired and not script.failures, (output, error, script.failures)
            return output, error

        output, _ = run("-p", "Restore the return value of result to 42.", "--model", f"deepseek:{fixture.MODEL}",
                        "--record-turn", "--output-format", "json", "--tool-scope", tools, "--allowed-tools", tools,
                        "--require-check", command, "--reserve-check-round", "--max-tool-rounds", "3", expected=9)
        original = json.loads(output)["turn_id"]
        base = ["turn", "repair", original, "--diagnostic-bytes", "0", "--output-format", "json"]
        args = [*base, "--compiler-source-bytes", "2048", "--require-edit", "main.cpp"]
        output, _ = run(*args, "--plan")
        plan = json.loads(output)
        diagnostics = json.loads(plan["prompt"].partition("Recorded verifier diagnostics (JSON data)\n")[2])
        [excerpt] = diagnostics["current_compiler_source"]
        assert excerpt["path"] == "main.cpp" and excerpt["lines"][0] == "// " + marker
        assert plan["headless_repair_compiler_sources"] == [{"path": "main.cpp", "revision": excerpt["revision"]}]
        assert plan["headless_repair_additional_edits"] == plan["required_edits"] == ["main.cpp"]
        text = profile.read_text()
        # Disabled enrichment retains compiler coordinates and leaves the target alone.
        output, _ = run(*base, "--plan")
        disabled = json.loads(output)
        assert "headless_repair_compiler_sources" not in disabled
        assert "compiler_locations" in disabled["prompt"] and marker not in disabled["prompt"]
        profile.write_text(text)

        cut = """
import os, signal
from pathlib import Path
from wairu.cli.commands import print_cmd
from wairu.cli.main import main

original = print_cmd._open_headless_turn

async def open_turn(receipts, opening, **options):
    if os.environ.get('CPP_REPAIR_STALE'):
        file = Path('main.cpp')
        file.write_text('// edited after planning\\n' + file.read_text())
    await original(receipts, opening, **options)
    if opening.get('headless_repair_compiler_sources'):
        os.kill(os.getpid(), signal.SIGKILL)

print_cmd._open_headless_turn = open_turn
main()
"""
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *flags[:2], *args], {**env, "CPP_REPAIR_STALE": "1"}, workspace, 55,
        )
        assert code != 0 and not expired and b"compiler repair source changed" in stdout + stderr
        assert len(script.requests) == 2
        path.write_text(previous)
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *flags[:2], *args], env, workspace, 55,
        )
        assert code == -signal.SIGKILL and not expired and len(script.requests) == 2, (stdout, stderr)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [pending] = [row for row in journal.streams(str(workspace), "coding") if row["id"] != original]
        profile.write_text(text + "\nrepair_compiler_source_bytes=0\n")
        output, _ = run("--resume-turn", pending["id"], "--output-format", "json")
        result = json.loads(output)
        assert result["required_check"]["status"] == "passed" and len(script.requests) == 5
        assert result["required_edits"]["status"] == "passed"
        assert path.read_text() == previous.replace("missing_value", "42")


@pytest.mark.parametrize("supervised", [False, True], ids=["inline", "supervised"])
def test_headless_repair_reuses_verified_output_scope_and_route(tmp_path, supervised):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("old\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'value = Path("answer.txt").read_text().strip()\n'
        'if value == "old":\n'
        '    print("initial diagnostic before the recorded tail")\n'
        'if value == "intermediate":\n'
        '    print("later diagnostic before the recorded tail")\n'
        'print("secret=example-token-for-redaction")\n'
        'if value != "new":\n'
        '    print("=========== short test summary info ===========")\n'
        '    for name in {"old": ("test_known",), "intermediate": ("test_a", "test_b", "test_known")}[value]:\n'
        '        print(f"FAILED tests/test_state.py::{name} - AssertionError: fake diagnostic")\n'
        'print({"old": "1 failed, 3 passed", "intermediate": "3 failed, 1 passed", "new": "4 passed"}[value], "in 0.01s")\n'
        'if value == "old":\n'
        '    first_missing_value()\n'
        'elif value != "new":\n'
        '    later_missing_value()\n'
    )
    command = f"{shlex.quote(sys.executable)} verify.py"
    verify = {"command": command, "output_tail_lines": 1}
    tools = "patch_file,read_file_lines,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request == 1:
                return "read", "read_file_lines", {"path": "answer.txt"}
            if request == 4:
                text = json.dumps(body["messages"])
                assert "initial diagnostic before the recorded tail" in text
                assert "first attempt only" in text
                assert "first_missing_value" in text
                assert "example-token-for-redaction" not in text
                return "partial-patch", "patch_file", {"path": "answer.txt", "old_string": "old", "new_string": "intermediate"}
            if request == 7:
                text = json.dumps(body["messages"])
                assert "later diagnostic before the recorded tail" in text
                assert "initial diagnostic before the recorded tail" not in text
                assert "first attempt only" not in text
                assert text.count("Make the verifier pass.") == 1
                return "comparison", "run_command", verify
            if request in (8, 9):
                messages = json.dumps(body["messages"])
                assert "3 failed and 1 passed, compared with 1 failed and 3 passed" in messages
                assert "First observed IDs" in messages and "tests/test_state.py::test_b" in messages
                if request == 8:
                    return "read-change", "read_file_lines", {"path": "answer.txt"}
                return "patch", "patch_file", {"path": "answer.txt", "old_string": "intermediate", "new_string": "new"}
            if request in (2, 5, 10):
                return f"check-{request}", "run_command", verify
            assert request in (3, 6, 11)
            if request in (3, 6):
                assert "Observed Python failure locations" in json.dumps(body["messages"])
            if request == 6:
                messages = json.dumps(body["messages"])
                assert "Repair regression evidence" in messages
                assert "3 failed and 1 passed, compared with 1 failed and 3 passed" in messages
                assert "answer.txt" in messages
            return "The verifier passed." if request == 11 else "The verifier failed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', "")
                           + f"\nsupervise_required_check={str(supervised).lower()}\n")
        entry = Path(sys.executable).with_name("wairu")

        def run(args, expected):
            code, expired, stdout, stderr = fixture.invoke(entry, [*flags[:2], *args], env, workspace, 60)
            assert code == expected and not expired and not script.failures, (stdout, stderr, script.failures)
            return stdout, stderr

        output, _ = run(["-p", "Make the verifier pass.", "--model", f"deepseek:{fixture.MODEL}", "--record-turn",
                         "--output-format", "json", "--allowed-tools", tools, "--tool-scope", tools,
                         "--require-check", command, "--check-tail-lines", "1", "--reserve-check-round",
                         "--max-tool-rounds", "2"], 9)
        original = json.loads(output)["turn_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        before = list(journal.replay(str(workspace), "coding", original))
        shell = next(e["body"]["result"]["result"] for e in before
                     if e["kind"] == "tool.result" and e["body"]["result"]["tool_name"] == "run_command")
        assert ("job_id" in shell) is supervised
        plan, _ = run(["turn", "repair", original, "--plan"], 0)
        plan = json.loads(plan)
        assert plan["source"]["turn_id"] == original and plan["check"]["command"] == command
        assert plan["task_turn_id"] == original
        assert plan["headless_compaction"]["threshold_bytes"] == 32_768
        reference = {"turn_id": original, "result_at": plan["source"]["check_result_at"], "passed": 3, "failed": 1,
                     "failed_cases": ["tests/test_state.py::test_known"]}
        assert plan["headless_repair_progress"]["reference"] == reference
        assert "diagnostic before the recorded tail" in plan["prompt"] and "example-token-for-redaction" not in plan["prompt"]
        compact, _ = run(["turn", "repair", original, "--plan", "--diagnostic-bytes", "0"], 0)
        compact_prompt = json.loads(compact)["prompt"]
        assert "diagnostic before the recorded tail" not in compact_prompt
        details = json.loads(compact_prompt.partition("Recorded verifier diagnostics (JSON data)\n")[2])
        assert details["python_failure_sites"] == [
            {"kind": "workspace_frame", "path": "verify.py", "line": 14, "exception": "NameError",
             "symbol": "first_missing_value"},
        ]
        assert len(script.requests) == 3 and (workspace / "answer.txt").read_text() == "old\n"
        hint, _ = run(["turn", "recovery", original], 0)
        assert f"turn repair {original} --plan" in hint.decode()

        with fixture.serve(other := Script()) as changed_endpoint:
            config = profile.read_text()
            profile.write_text(config.replace(endpoint, changed_endpoint))
            _, error = run(["turn", "repair", original, "--max-tool-rounds", "4"], 1)
            assert b"saved provider configuration changed" in error and not other.requests
            profile.write_text(config)

        output, _ = run(["turn", "repair", original, "--instruction", "first attempt only",
                         "--max-tool-rounds", "4", "--output-format", "jsonl"], 9)
        frames = [json.loads(line) for line in output.splitlines()]
        opened = next(row for row in frames if row["type"] == "turn.opened")
        assert opened["repair_source"] == plan["source"]
        partial = opened["turn_id"]
        assert partial != original
        check_frame = next(row for row in frames if row["type"] == "tool.settled" and row["name"] == "run_command")
        regression = check_frame["repair_regression"]
        assert regression["reference"] == reference and regression["current"] == {"passed": 1, "failed": 3}
        assert regression["case_changes"] == {"newly_reported": ["tests/test_state.py::test_a", "tests/test_state.py::test_b"],
                                             "no_longer_reported": []}
        assert [row["path"] for row in regression["edited_paths"]] == ["answer.txt"]
        recovery, _ = run(["turn", "recovery", partial, "--json"], 0)
        assert json.loads(recovery)["repair_regression"] == regression
        assert frames[-1]["result"]["required_check"]["status"] == "failed"
        partial_before = list(journal.replay(str(workspace), "coding", partial))
        output, _ = run(["turn", "repair", partial, "--plan"], 0)
        next_plan = json.loads(output)
        next_prompt = next_plan["prompt"]
        assert next_plan["task_turn_id"] == original and next_plan["source"]["turn_id"] == partial
        assert next_prompt.count("Recorded verifier diagnostics (JSON data)") == 1
        details = json.loads(next_prompt.partition("Recorded verifier diagnostics (JSON data)\n")[2])
        assert [row["symbol"] for row in details["python_failure_sites"]] == ["later_missing_value"]
        assert details["reported_test_counts"]["pytest"]["stdout"] == {"failed": 3, "passed": 1}
        assert details["previous_verifier"]["source"] == plan["source"]
        assert details["previous_verifier"]["reported_test_counts"]["pytest"]["stdout"] == {"failed": 1, "passed": 3}
        assert details["best_comparable_verifier"] == reference
        assert details["pytest_case_changes"] == regression["case_changes"]
        assert len(script.requests) == 6

        if not supervised:
            from wairu.sessions.undo import UndoManager

            output, _ = run(["turn", "restore-repair", partial, "--json"], 0)
            restore = json.loads(output)
            assert restore["state"] == "ready" and restore["reference"] == reference
            assert "answer.txt" in restore["diff"] and (workspace / "answer.txt").read_text() == "intermediate\n"
            (workspace / "answer.txt").write_text("developer change\n")
            output, _ = run(["turn", "restore-repair", partial, "--apply", restore["digest"], "--json"], 1)
            assert json.loads(output)["state"] == "conflict"
            assert (workspace / "answer.txt").read_text() == "developer change\n"
            (workspace / "answer.txt").write_text("intermediate\n")
            output, _ = run(["turn", "restore-repair", partial, "--apply", restore["digest"], "--json"], 0)
            assert json.loads(output)["state"] == "applied" and (workspace / "answer.txt").read_text() == "old\n"
            output, _ = run(["turn", "restore-repair", partial, "--apply", restore["digest"], "--json"], 0)
            assert json.loads(output)["state"] == "applied" and len(script.requests) == 6
            undo = UndoManager(workspace, journal=journal).undo_last(
                resolve_patch=lambda path, *, write: Path(path).resolve(),
            )
            assert undo.ok and (workspace / "answer.txt").read_text() == "intermediate\n"

        output, _ = run(["turn", "repair", partial, "--max-tool-rounds", "6", "--output-format", "jsonl"], 0)
        frames = [json.loads(line) for line in output.splitlines()]
        opened = next(row for row in frames if row["type"] == "turn.opened")
        assert opened["repair_source"] == next_plan["source"]
        assert (workspace / "answer.txt").read_text() == "new\n"
        assert frames[-1]["result"]["required_check"]["status"] == "passed"
        assert list(journal.replay(str(workspace), "coding", original)) == before
        assert list(journal.replay(str(workspace), "coding", partial)) == partial_before
        admission = next(journal.replay(str(workspace), "coding", opened["turn_id"]))["body"]
        assert admission["headless_compaction"]["threshold_bytes"] == 32_768
        assert admission["headless_compaction"]["keep_recent"] == 4
        assert admission["headless_repair_progress"]["reference"] == reference
        output, _ = run(["--resume-turn", opened["turn_id"], "--output-format", "json"], 0)
        assert json.loads(output)["required_check"]["status"] == "passed" and len(script.requests) == 11


@pytest.mark.parametrize("route_type", ["pinned", "pinned-legacy-reads", "buffered", "unproven"])
def test_repair_an_ordinary_required_check_failure(tmp_path, route_type):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    workspace = tmp_path / "work"
    workspace.mkdir()
    target = workspace / "answer.txt"
    target.write_text("old\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'if Path("answer.txt").read_text().strip() != "new":\n'
        '    raise SystemExit("answer is still old")\n'
    )
    command = f"{shlex.quote(sys.executable)} verify.py"
    pinned = route_type.startswith("pinned")
    revisioned = route_type == "pinned"
    tools = "patch_file,read_file_lines,run_command" + (",read_file" if pinned else "")
    repair_scope = set(tools.split(","))
    if pinned:
        repair_scope.update({"glob", "grep", "list_dir"})

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            number = len(self.requests)
            if number == 1:
                return "read", "read_file_lines", {"path": "answer.txt"}
            if number in (2, 5 + pinned):
                return "verify", "run_command", {"command": command}
            if number == 4:
                assert "answer is still old" in json.dumps(body["messages"])
                assert {item["function"]["name"] for item in body["tools"]} == repair_scope
                if pinned:
                    return "source", "read_file", {"path": "answer.txt"}
            if number == 4 + pinned:
                args = {"path": "answer.txt", "old_string": "old", "new_string": "new"}
                if pinned:
                    [read] = [message["content"] for message in body["messages"] if message["role"] == "tool"]
                    patch = next(item["function"] for item in body["tools"] if item["function"]["name"] == "patch_file")
                    revision_schema = patch["parameters"]["properties"]["expected_revision"]
                    if revisioned:
                        feedback = json.loads(read)
                        assert feedback == {"revision": byte_revision(b"old\n"), "revision_status": "complete",
                                            "size": 4, "content": "old\n"}
                        assert "Copy the complete byte revision" in revision_schema["description"]
                        args["expected_revision"] = feedback["revision"]
                    else:
                        assert "--- content ---\nold" in read and "sha256:" not in read
                        assert "description" not in revision_schema
                return "fix", "patch_file", args
            assert number in (3, 6 + pinned)
            return "The verifier failed." if number == 3 else "The verifier passed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        if route_type == "pinned-legacy-reads":
            with_space = profile.with_name("repair profile.toml")
            profile.rename(with_space)
            profile = with_space
            flags[1] = str(profile)
        if route_type != "unproven":
            profile.write_text(profile.read_text().replace(
                "[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"',
            ).replace('thinking="disabled"\n', ""))
        if route_type == "pinned-legacy-reads":
            profile.write_text(profile.read_text() + "\nrepair_revisioned_reads=false\n")
        entry = Path(sys.executable).with_name("wairu")

        def run(args, expected):
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], *args], env, workspace, 60)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return out, err

        extra = ["--model", f"deepseek:{fixture.MODEL}"] if pinned else ["--tool-scope", tools]
        output, _ = run(["-p", "Fix the answer and verify it.", "--record-turn", "--output-format", "json",
                         "--allowed-tools", tools, "--require-check", command, "--max-tool-rounds", "5", *extra], 9)
        failed = json.loads(output)
        original = failed["turn_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        before = list(journal.replay(str(workspace), "coding", original))
        opening = before[0]["body"]
        assert not opening.get("reserve_check_round")
        assert ("headless_route" in opening) is pinned
        assert ("headless_tool_scope" in opening) is not pinned
        if route_type == "unproven":
            assert "recovery" not in failed
            _, error = run(["--resume-turn", original], 9)
            assert b"Start the repair" not in error
            _, error = run(["turn", "repair", original, "--plan"], 2)
            assert b"verified buffered destination" in error and len(script.requests) == 3
            return

        output, _ = run(["turn", "repair", original, "--plan"], 0)
        plan = json.loads(output)
        expected_command = ["wairu", *flags[:2], "turn", "repair", original]
        offer = failed["recovery"]
        assert offer == {"action": "repair", "source": plan["source"], "command": expected_command,
                         "plan_command": [*expected_command, "--plan"]}
        [closed] = [row["body"] for row in before if row["kind"] == "turn.closed"]
        assert closed == {key: value for key, value in failed.items() if key != "recovery"}
        output, _ = run(["--resume-turn", original, "--output-format", "jsonl"], 9)
        last = json.loads(output.splitlines()[-1])
        assert last["type"] == "result" and last["replayed"] is True and last["result"] == failed
        _, error = run(["--resume-turn", original], 9)
        assert shlex.join(offer["plan_command"]).encode() in error
        assert shlex.join(offer["command"]).encode() in error
        assert plan["max_tool_rounds"] == 5
        assert set(plan["tool_scope"]) == repair_scope
        assert plan["route"] == opening.get("headless_route")
        assert plan.get("repair_revisioned_reads", False) is revisioned
        assert plan["check"]["command"] == command and plan["approval"] == opening["headless_approval_policy"]
        if route_type == "buffered":
            destination = plan["headless_repair_destination"]
            assert destination["instance"] == "deepseek" and destination["grant"] == f"deepseek/{fixture.MODEL}"
        assert len(script.requests) == 3 and target.read_text() == "old\n"

        with fixture.serve(other := Script()) as changed_endpoint:
            config = profile.read_text()
            profile.write_text(config.replace(endpoint, changed_endpoint))
            _, error = run(["turn", "repair", original, "--max-tool-rounds", "4"], 1)
            expected = b"destination changed" if route_type == "buffered" else b"configuration changed"
            assert expected in error
            assert not other.requests
            profile.write_text(config)
        with journal.transaction() as db:
            turns = db.execute("SELECT id FROM streams WHERE category='coding'")
            assert [row["id"] for row in turns] == [original]

        repair = ["turn", "repair", original, "--max-tool-rounds", "4"]
        if revisioned:
            cut = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

apply = CodingReceipts._apply

def stop_after_read(self, kind, body, sequence):
    apply(self, kind, body, sequence)
    if kind == 'tool.result' and self.opened.get('repair_revisioned_reads') and body['result']['tool_name'] == 'read_file':
        os._exit(74)

CodingReceipts._apply = stop_after_read
next_main()
"""
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", cut, *flags[:2], *repair, "--output-format", "jsonl"], env, workspace, 60,
            )
            assert code == 74 and not expired and not script.failures, (output, error, script.failures)
            started = next(row for line in output.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
            assert len(script.requests) == 4 and target.read_text() == "old\n"
            profile.write_text(profile.read_text() + "\nrepair_revisioned_reads=false\n")
            output, _ = run(["--resume-turn", started["turn_id"], "--output-format", "json"], 0)
        else:
            output, _ = run([*repair, "--output-format", "json"], 0)
        result = json.loads(output)
        assert result["required_check"]["status"] == "passed" and target.read_text() == "new\n"
        assert "recovery" not in result
        child = next(journal.replay(str(workspace), "coding", result["turn_id"]))["body"]
        assert child["headless_repair_source"] == plan["source"] and child["headless_tool_scope"] == plan["tool_scope"]
        assert child.get("repair_revisioned_reads", False) is revisioned
        assert child.get("headless_repair_destination") == plan.get("headless_repair_destination")
        assert list(journal.replay(str(workspace), "coding", original)) == before
        run(["--resume-turn", result["turn_id"], "--output-format", "json"], 0)
        assert len(script.requests) == 6 + pinned


@pytest.mark.parametrize("case", ["repair", "already-passed", "configured", "disabled", *[
    pytest.param(case, marks=pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requires POSIX process kill"))
    for case in ("restart", "unconfirmed")
]])
def test_headless_automatic_repair_uses_the_root_admission(tmp_path, case):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    target = workspace / "answer.txt"
    target.write_text("new\n" if case == "already-passed" else "old\n")
    verifier_runs = workspace / "calls.txt"
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'answer = Path("answer.txt").read_text()\n'
        'with Path("calls.txt").open("a") as log:\n'
        '    log.write(answer)\n'
        'if answer != "new\\n":\n'
        '    raise SystemExit("answer is still old")\n'
    )
    check = f"{shlex.quote(sys.executable)} -B verify.py"
    scope = "edit_file,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            if step in (1, 4):
                if step == 4:
                    assert [tool["function"]["name"] for tool in body["tools"]] == ["run_command"]
                return f"verify-{step}", "run_command", {"command": check}
            if step == 3:
                text = json.dumps(body["messages"])
                assert "answer is still old" in text and "Fix the answer and verify it" in text
                return "fix", "edit_file", {"path": "answer.txt", "edits": [{"old": "old", "new": "new"}]}
            assert step in (2, 5)
            return "The verifier passed." if step == 5 or case == "already-passed" else "The verifier failed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            "[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"',
        ).replace('thinking="disabled"\n', ""))
        entry = Path(sys.executable).with_name("wairu")

        def cli(*args, expected, cut=None):
            executable = sys.executable if cut else entry
            code, expired, out, err = fixture.invoke(executable, [*(["-c", cut] if cut else []), *flags[:2], *args],
                                                      env, workspace, 60)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return out, err

        limit = 2 if case == "configured" else 0 if case == "disabled" else 1
        if case in {"configured", "disabled"}:
            profile.write_text(profile.read_text() + "\nauto_repair_attempts=2\n")
        run = ("-p", "Fix the answer and verify it.", "--model", f"deepseek:{fixture.MODEL}",
               "--max-tool-rounds", "2", "--tool-scope", scope, "--allowed-tools", scope, "--require-check", check,
               *(() if case == "configured" else ("--repair-attempts", str(limit))))
        if case == "repair":
            _, error = cli(*run, "--output-format", "yaml", expected=2)
            assert b"Choose text, json or jsonl" in error and not script.requests
        if case == "disabled":
            output, _ = cli(*run, "--output-format", "json", expected=9)
            result = json.loads(output)
            assert "repair_series" not in result and result["recovery"]["action"] == "repair"
            assert len(script.requests) == 2 and verifier_runs.read_text() == "old\n"
            return
        if case in {"restart", "unconfirmed"}:
            cut_event = "turn.closed" if case == "restart" else "attempt.started"
            cut = f"CUT_EVENT = {cut_event!r}\n" + """
import os, signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == CUT_EVENT and self.opened.get('headless_auto_repair'):
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = add
next_main()
"""
            output, _ = cli(*run, "--output-format", "jsonl", expected=-signal.SIGKILL, cut=cut)
            frames = [json.loads(line) for line in output.splitlines()]
            [root] = [row["turn_id"] for row in frames if row["type"] == "turn.opened"]
            if case == "unconfirmed":
                output, _ = cli("--resume-turn", root, "--output-format", "json", expected=1)
                result = json.loads(output)
                assert result["state"] == "provider_outcome_unknown" and result["recovery"]["action"] == "retry_provider"
                assert result["repair_series"] == {"root_turn_id": root, "limit": 1, "stop": "stopped", "attempts": []}
                assert not script.requests and not verifier_runs.exists()
                return
            assert len(script.requests) == 2 and verifier_runs.read_text() == "old\n"
            profile.write_text(profile.read_text() + "\nauto_repair_attempts=4\n")
            _, error = cli("--resume-turn", root, "--repair-attempts", "2", expected=2)
            assert b"automatic repair limit saved" in error and len(script.requests) == 2
            output, _ = cli("--resume-turn", root, "--output-format", "jsonl", expected=0)
            frames = [json.loads(line) for line in output.splitlines()]
            assert [row["seq"] for row in frames] == list(range(1, len(frames) + 1))
            assert sum(row["type"] == "result" for row in frames) == 1
            result = {**frames[-1]["result"], "repair_series": frames[-1]["repair_series"]}
            assert result["repair_series"]["root_turn_id"] == root
        else:
            output, _ = cli(*run, "--output-format", "json", expected=0)
            result = json.loads(output)
            root = result["repair_series"]["root_turn_id"]

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        initial = list(journal.replay(str(workspace), "coding", root))
        admission = initial[0]["body"]["headless_auto_repair"]
        assert admission["limit"] == limit
        assert result["repair_series"]["limit"] == limit and result["repair_series"]["stop"] == "passed"
        if case == "already-passed":
            assert result["repair_series"]["attempts"] == [] and result["turn_id"] == root
        else:
            [child] = result["repair_series"]["attempts"]
            assert child == {"turn_id": result["turn_id"], "closed": True, "source_turn_id": root}
            opening = next(journal.replay(str(workspace), "coding", child["turn_id"]))["body"]
            assert opening["headless_repair_series"] == {**admission, "root": root, "attempt": 1}
            assert opening["headless_approval_policy"] == initial[0]["body"]["headless_approval_policy"]
            assert opening["required_check"] == check and opening["headless_route"] == initial[0]["body"]["headless_route"]
        assert target.read_text() == "new\n" and result["required_check"]["status"] == "passed"
        executions = "new\n" if case == "already-passed" else "old\nnew\n"
        requests = 2 if case == "already-passed" else 5
        assert len(script.requests) == requests and verifier_runs.read_text() == executions
        output, _ = cli("--resume-turn", root, "--output-format", "json", expected=0)
        assert json.loads(output) == result and len(script.requests) == requests
        assert verifier_runs.read_text() == executions and list(journal.replay(str(workspace), "coding", root)) == initial


@pytest.mark.parametrize("case", ["pass", "limit", *[
    pytest.param(case, marks=pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requires POSIX process kill"))
    for case in ("restart", "unsent-unknown", "single")
]])
def test_bounded_repair_series_resumes_only_its_recorded_child(tmp_path, case):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    target = workspace / "answer.txt"
    target.write_text("old\n")
    counter = workspace / "verifier-runs.txt"
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'with Path("verifier-runs.txt").open("a") as log:\n'
        '    print(Path("answer.txt").read_text().strip(), file=log)\n'
        'if Path("answer.txt").read_text() != "new\\n":\n'
        '    raise SystemExit("answer still fails the requirement")\n'
    )
    check = f"{shlex.quote(sys.executable)} -B verify.py"
    scope = "edit_file,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            if case in {"pass", "limit"}:
                assert body.get("stream") is not True
            if step in (1, 4, 7):
                if step > 1:
                    assert [tool["function"]["name"] for tool in body["tools"]] == ["run_command"]
                return f"verify-{step}", "run_command", {"command": check}
            if step in (3, 6):
                assert "answer still fails the requirement" in json.dumps(body["messages"])
                old, new = ("old", "partial") if step == 3 else (
                    "partial", "still broken" if case == "limit" else "new",
                )
                return f"edit-{step}", "edit_file", {"path": "answer.txt", "edits": [{"old": old, "new": new}]}
            assert step in (2, 5, 8)
            return "The verifier passed." if step == 8 and case != "limit" else "The verifier failed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            "[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"',
        ).replace('thinking="disabled"\n', ""))
        entry = Path(sys.executable).with_name("wairu")

        def cli(*args, expected, cut=None, launcher=entry):
            executable = sys.executable if cut else launcher
            code, expired, out, err = fixture.invoke(executable, [*(["-c", cut] if cut else []), *flags[:2], *args],
                                                      env, workspace, 60)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return out, err

        original, _ = cli("-p", "Set answer.txt to new and verify it.", "--model", f"deepseek:{fixture.MODEL}",
                          "--record-turn", "--output-format", "json", "--tool-scope", scope,
                          "--allowed-tools", scope, "--require-check", check, expected=9)
        root = json.loads(original)["turn_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        before = list(journal.replay(str(workspace), "coding", root))
        limit = {"single": 1, "limit": 2}.get(case, 3)
        if case == "pass":
            profile.write_text(profile.read_text() + f"\nrepair_attempts={limit}\n")
        run = ("turn", "repair", root, "--max-tool-rounds", "2", "--require-edit", "answer.txt")
        bounded = run if case in {"pass", "single"} else (*run, "--attempts", str(limit))
        preview, _ = cli(*bounded, "--plan", expected=0)
        assert json.loads(preview)["repair_series"] == {"root_turn_id": root, "limit": limit, "opened": 0}
        assert len(script.requests) == 2
        if case in {"restart", "unsent-unknown", "single"}:
            cut = f"CASE = {case!r}\n" + """
import os, signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    series = (self.opened or {}).get('headless_repair_series', {})
    if (CASE in {'restart', 'single'} and series.get('attempt') == 1 and kind == 'turn.closed') or (
        CASE == 'unsent-unknown' and series.get('attempt') == 2 and kind == 'attempt.started'
    ):
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = add
next_main()
"""
            output, _ = cli(*bounded, "--output-format", "jsonl", expected=-signal.SIGKILL, cut=cut)
            cut_frames = [json.loads(line) for line in output.splitlines()]
            opened_id = [row["turn_id"] for row in cut_frames if row["type"] == "turn.opened"][-1]
            assert len(script.requests) == 5 and target.read_text() == "partial\n"
            if case in {"restart", "single"}:
                stale = """
from wairu.cli.main import next_main
from wairu.sessions import repair_series

read = repair_series.read_repair_series

def stale_once(*args):
    if not stale_once.called:
        stale_once.called = True
        return []
    return read(*args)

stale_once.called = False
repair_series.read_repair_series = stale_once
next_main()
"""
                _, error = cli(*bounded, "--output-format", "json", expected=1, cut=stale)
                assert b"repair series already advanced" in error and len(script.requests) == 5
            _, error = cli(*run, "--attempts", "4", expected=2)
            assert b"original attempt limit" in error and len(script.requests) == 5
            profile.write_text(profile.read_text() + "\nrepair_attempts=4\n")
            if case == "single":
                output, _ = cli(*run, "--attempts", "1", "--output-format", "json", expected=9)
                result = json.loads(output)
                assert result["turn_id"] == opened_id
                assert result["repair_series"] == {
                    "root_turn_id": root, "limit": 1, "stop": "limit_reached",
                    "attempts": [{"turn_id": opened_id, "source_turn_id": root, "closed": True}],
                }
                replay, _ = cli(*run, "--output-format", "json", expected=9)
                assert json.loads(replay) == result
                text, stderr = cli(*run, expected=9)
                assert b"The verifier failed." in text and b"Repair attempts opened 1 of 1" in stderr
                replay, _ = cli(*run, "--output-format", "jsonl", expected=9,
                                launcher=entry.with_name("wairu-next"))
                frames = [json.loads(line) for line in replay.splitlines()]
                assert sum(row["type"] == "result" for row in frames) == 1
                assert frames[-1]["replayed"] and frames[-1]["result"]["turn_id"] == opened_id
                assert frames[-1]["repair_series"] == result["repair_series"]
                assert len(script.requests) == 5 and counter.read_text().splitlines() == ["old", "partial"]
                assert list(journal.replay(str(workspace), "coding", root)) == before
                assert {row["id"] for row in journal.streams(str(workspace), "coding")} == {root, opened_id}
                return
            output, _ = cli(*run, "--output-format", "jsonl", expected=1 if case == "unsent-unknown" else 0)
            frames = [json.loads(line) for line in output.splitlines()]
            assert [row["seq"] for row in frames] == list(range(1, len(frames) + 1))
            assert sum(row["type"] == "result" for row in frames) == 1
            terminal = frames[-1]
            if case == "unsent-unknown":
                assert terminal["state"] == "provider_outcome_unknown" and terminal["recovery"]["action"] == "retry_provider"
                assert terminal["repair_series"]["attempts"][-1]["turn_id"] == opened_id
                assert terminal["repair_series"]["attempts"][-1]["closed"] is False
                assert terminal["repair_series"]["stop"] == "stopped" and len(script.requests) == 5
                assert counter.read_text().splitlines() == ["old", "partial"]
                return
            result = {**terminal["result"], "repair_series": terminal["repair_series"]}
            assert result["repair_series"]["attempts"][0]["turn_id"] == opened_id
        else:
            output, _ = cli(*bounded, "--output-format", "json", expected=9 if case == "limit" else 0)
            result = json.loads(output)
        series = result["repair_series"]
        assert series["root_turn_id"] == root and series["limit"] == limit
        assert series["stop"] == ("limit_reached" if case == "limit" else "passed")
        first, second = series["attempts"]
        assert first["source_turn_id"] == root and second["source_turn_id"] == first["turn_id"]
        assert first["closed"] and second["closed"] and result["turn_id"] == second["turn_id"]
        assert list(journal.replay(str(workspace), "coding", root)) == before
        for number, record in enumerate((first, second), 1):
            opening = next(journal.replay(str(workspace), "coding", record["turn_id"]))["body"]
            assert opening["headless_repair_series"]["attempt"] == number
            assert opening["headless_tool_scope"] == sorted(scope.split(","))
            assert opening["required_check"] == check
            assert opening.get("required_edit_paths", []) == (["answer.txt"] if number == 1 else [])
        assert len(script.requests) == 8
        expected_text = "still broken" if case == "limit" else "new"
        assert target.read_text() == expected_text + "\n"
        assert counter.read_text().splitlines() == ["old", "partial", expected_text]
        replay, _ = cli(*run, "--output-format", "json", expected=9 if case == "limit" else 0)
        assert json.loads(replay) == result and len(script.requests) == 8
        assert counter.read_text().splitlines() == ["old", "partial", expected_text]


@pytest.mark.parametrize("cut_step,declines_correction", [(None, False), pytest.param(
    0, False, marks=pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requires POSIX process kill"),
), pytest.param(
    3, False, marks=pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requires POSIX process kill"),
), pytest.param(
    4, False, marks=pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requires POSIX process kill"),
), (None, True)], ids=["uninterrupted", "restart-after-reads", "restart-after-failed-check",
                     "restart-after-rejected-correction", "declines-correction"])
def test_repeated_diagnostics_focus_on_the_exact_previous_edit(tmp_path, cut_step, declines_correction):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    target = workspace / "answer.py"
    original_source = 'def answer(rows):\n    return "old"\n'
    ineffective_source = original_source.replace('"old"', '"old  "')
    failed_source = original_source.replace('"old"', '"still broken"')
    repaired_source = original_source.replace('"old"', '"new"')
    target.write_text(original_source)
    (workspace / "other.txt").write_text("preserve this\n")
    caller = workspace / "caller.py"
    caller_source = "from answer import answer\n\ndef report(records):\n    return answer(item for item in records)\n"
    caller.write_text(caller_source)
    (workspace / "verify.py").write_text(
        'from answer import answer\n'
        'if answer(()).strip() != "new":\n'
        '    raise SystemExit("expected a new answer")\n'
    )
    command = f"{shlex.quote(sys.executable)} verify.py"
    scope = "edit_file,read_file_lines,run_command,glob,grep"
    rejects_correction = cut_step == 4
    final_check_request = 11 + rejects_correction

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            if step in (9, final_check_request):
                assert [tool["function"]["name"] for tool in body["tools"]] == ["run_command"]
                if step == 9:
                    assert "Run the early verification checkpoint now" in json.dumps(body["messages"])
            if step in (1, 4, 9, final_check_request):
                return f"verify-{step}", "run_command", {"command": command}
            if step in (2, 5, final_check_request + 1):
                return "The verifier passed." if step == final_check_request + 1 else "The verifier failed."
            if step == 3:
                return "ineffective", "edit_file", {"path": "answer.py", "edits": [{"old": '"old"', "new": '"old  "'}]}
            if step == 6:
                assert [tool["function"]["name"] for tool in body["tools"]] == ["read_file_lines"]
                assert "answer(item for item in records)" in json.dumps(body["messages"])
                return [("read-answer", "read_file_lines", {"path": "answer.py"}),
                        ("read-contract", "read_file_lines", {"path": "other.txt"})]
            if step == 7:
                tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in body["tools"]}
                assert set(tools) == {"edit_file", "read_file_lines", "run_command"}
                assert tools["edit_file"]["properties"]["edits"]["maxItems"] == 1
                assert tools["edit_file"]["properties"]["path"]["enum"] == ["answer.py"]
                messages = json.dumps(body["messages"])
                assert "preserve this" in messages and "answer(item for item in records)" in messages
                return "wrong", "edit_file", {"path": "other.txt", "edits": [{"old": "preserve", "new": "changed"}]}
            if step == 8:
                return "bad-first-patch", "edit_file", {
                    "path": "answer.py", "edits": [{"old": '"old  "', "new": '"still broken"'}],
                }
            assert step == 10 or (step == 11 and rejects_correction)
            assert [tool["function"]["name"] for tool in body["tools"]] == ["edit_file"]
            messages = json.dumps(body["messages"])
            assert "The required check failed on the current candidate" in messages
            assert "reserved for edit_file" in messages and "expected a new answer" in messages
            assert "opening reads are complete" in messages and "successful edit's replacement text" in messages
            assert "Start by reading the numbered source" not in messages
            tool_data = [json.loads(message["content"]) for message in body["messages"]
                         if message["role"] == "tool" and message["content"].lstrip().startswith("{")]
            marker = next(row for row in tool_data if "superseded_by_applied_edit" in row)
            applied = next(row for row in tool_data if row.get("applied") == 1)
            assert "read_current" not in marker
            assert marker["superseded_by_applied_edit"]["path"] == "answer.py"
            assert marker["superseded_by_applied_edit"]["revision"] == applied["revision"]
            assert marker["current_source"]["text"] == failed_source
            assert 0 < marker["current_source"]["read_result_sequence"] < marker["superseded_by_applied_edit"]["edit_result_sequence"]
            if rejects_correction and step == 10:
                return "unadvertised-read", "read_file_lines", {"path": "answer.py"}
            if rejects_correction:
                assert "last native tool proposal was rejected before any call was executed" in messages
            if declines_correction:
                return "The check failed. The evidence is insufficient for a correction."
            return "corrected", "edit_file", {"path": "answer.py", "edits": [{"old": '"still broken"', "new": '"new"'}]}

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            "[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"',
        ).replace('thinking="disabled"\n', ""))
        entry = Path(sys.executable).with_name("wairu")

        def run(args, expected):
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], *args], env, workspace, 60)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out)

        original = run(["-p", "Fix the answer.", "--model", f"deepseek:{fixture.MODEL}", "--record-turn",
                        "--output-format", "json", "--allowed-tools", scope, "--tool-scope", scope,
                        "--require-check", command], 9)
        first = run(["turn", "repair", original["turn_id"], "--output-format", "json"], 9)
        assert target.read_text() == ineffective_source
        base = ["turn", "repair", first["turn_id"]]
        assert "headless_repair_focus" not in run([*base, "--plan"], 0)
        rounds = ["--max-tool-rounds", "6"]
        plan = run([*base, "--focus", *rounds, "--plan"], 0)
        assert plan["repair_verify_after_edit"] is True and plan["check_after_rounds"] == 3
        assert plan["repair_reserve_correction"] is True
        assert plan["repair_correction_source_bytes"] == 4096
        assert plan["repair_retry_correction_proposal"] is True
        focused = plan["headless_repair_focus"]
        assert focused["path"] == "answer.py" and focused["editor"] == "edit_file" and focused["read_first"] is True
        assert sorted(row["path"] for row in focused["caller_revisions"]) == ["caller.py", "verify.py"]
        assert plan["task_turn_id"] == original["turn_id"] and plan["focused_tools"] == [
            "edit_file", "read_file_lines", "run_command",
        ]
        config = profile.read_text()
        profile.write_text(config + "\nrepair_focus_unchanged_failure=true\nrepair_verify_after_edit=false\n")
        opt_out = run([*base, *rounds, "--plan"], 0)
        assert opt_out["headless_repair_focus"] == focused and "repair_verify_after_edit" not in opt_out
        assert "headless_repair_focus" not in run([*base, "--plan", "--full-scope"], 0)
        if cut_step is None and not declines_correction:
            profile.write_text(config + "\nrepair_reserve_correction=false\n")
            unrestricted = run([*base, "--focus", *rounds, "--plan"], 0)
            assert unrestricted["repair_verify_after_edit"] is True and "repair_reserve_correction" not in unrestricted
        profile.write_text(config)
        base.append("--focus")
        assert "headless_repair_focus" not in run([*base, "--plan", "--max-tool-rounds", "2"], 0)
        short_plan = run([*base, "--plan", "--max-tool-rounds", "4"], 0)
        assert short_plan["headless_repair_focus"] == focused and "repair_verify_after_edit" not in short_plan
        target.write_text("external change\n")
        assert "headless_repair_focus" not in run([*base, "--plan"], 0)
        target.write_text(ineffective_source)
        assert len(script.requests) == 5

        if cut_step is None and not declines_correction:
            change_caller = """
from pathlib import Path
from wairu.cli.commands import print_cmd
from wairu.cli.main import next_main

original = print_cmd._open_headless_turn

async def open_turn(receipts, opening, **options):
    if (opening.get('headless_repair_focus') or {}).get('caller_revisions'):
        Path('caller.py').write_text('from answer import answer\\nanswer(())\\n')
    await original(receipts, opening, **options)

print_cmd._open_headless_turn = open_turn
next_main()
"""
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-c", change_caller, *flags[:2], *base, "--output-format", "json"], env, workspace, 60,
            )
            assert code != 0 and not expired and b"caller evidence changed" in out + err, (out, err)
            assert len(script.requests) == 5
            caller.write_text(caller_source)

        if cut_step is not None:
            cut = f"CUT_STEP = {cut_step}\n" + """
import os, signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    if (CUT_STEP == 4 and kind == 'attempt.settled' and body.get('boundary_argument_repair')):
        os.kill(os.getpid(), signal.SIGKILL)
    if (kind == 'tool.result' and body['step'] == CUT_STEP and self.opened.get('headless_repair_focus')
            and (CUT_STEP != 0 or len(self.results) == 2)):
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = add
next_main()
"""
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-c", cut, *flags[:2], *base, *rounds, "--output-format", "jsonl"],
                env, workspace, 60,
            )
            assert code == -signal.SIGKILL and not expired and not script.failures, (out, err, script.failures)
            opened = next(row for line in out.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
            assert len(script.requests) == 6 + cut_step
            assert target.read_text() == (failed_source if cut_step else ineffective_source)
            if cut_step in (3, 4):
                profile.write_text(config + "\nrepair_verify_after_edit=false\nrepair_reserve_correction=false\n"
                                   "repair_correction_source_bytes=0\nrepair_retry_correction_proposal=false\n")
            result = run(["--resume-turn", opened["turn_id"], "--output-format", "json"], 0)
            assert result["turn_id"] == opened["turn_id"]
        else:
            result = run([*base, *rounds, "--output-format", "json"], 9 if declines_correction else 0)
        assert target.read_text() == (failed_source if declines_correction else repaired_source)
        assert (workspace / "other.txt").read_text() == "preserve this\n"
        assert result["required_check"]["status"] == ("failed" if declines_correction else "passed")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        saved = list(journal.replay(str(workspace), "coding", result["turn_id"]))
        assert saved[0]["body"]["headless_repair_focus"] == focused
        assert saved[0]["body"]["headless_tool_scope"] == plan["tool_scope"]
        assert saved[0]["body"]["repair_reserve_correction"] is True
        assert saved[0]["body"]["repair_correction_source_bytes"] == plan["repair_correction_source_bytes"]
        assert saved[0]["body"]["repair_retry_correction_proposal"] is True
        edits = [row["body"]["proof"]["path"] for row in saved
                 if row["kind"] == "effect.started" and row["body"].get("proof", {}).get("after")]
        assert edits == [str(target)] * (1 if declines_correction else 2)
        assert [row["body"]["step"] for row in saved if row["kind"] == "check.checkpoint"] == [3]
        checks = [row["body"]["step"] for row in saved if row["kind"] == "tool.result"
                  and row["body"]["result"]["tool_name"] == "run_command"]
        assert checks == ([3] if declines_correction else [3, 5 + rejects_correction])
        rejected_boundary = [row["body"] for row in saved if row["body"].get("boundary_argument_repair") is True]
        assert len(rejected_boundary) == int(rejects_correction)
        if rejects_correction:
            assert rejected_boundary[0]["tool_rejection"]["issue"]["code"] == "unadvertised_tool"
            assert rejected_boundary[0]["calls"] == []
        run(["--resume-turn", result["turn_id"], "--output-format", "json"], 9 if declines_correction else 0)
        assert len(script.requests) == (10 if declines_correction else 12 + rejects_correction)


def test_repair_checks_the_first_verified_edit_and_has_time_to_fix_a_timeout(tmp_path):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    target = workspace / "answer.txt"
    target.write_text("old\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'import time\n'
        'value = Path("answer.txt").read_text().strip()\n'
        'if value == "partial":\n'
        '    print("stalled after first edit", flush=True)\n'
        '    time.sleep(10)\n'
        'print("1 passed in 0.01s" if value == "fixed" else "1 failed in 0.01s")\n'
        'raise SystemExit(0 if value == "fixed" else 1)\n'
    )
    command = f"{shlex.quote(sys.executable)} verify.py"
    verify = {"command": command, "timeout": 2}
    tools = "patch_file,run_command"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            count = len(self.requests)
            if count == 3:
                return "partial", "patch_file", {"path": "answer.txt", "old_string": "old", "new_string": "partial"}
            if count in (4, 6):
                assert [tool["function"]["name"] for tool in body["tools"]] == ["run_command"]
                assert "Run the early verification checkpoint now" in json.dumps(body["messages"])
            if count == 5:
                assert "The required check timed out on the current candidate" in json.dumps(body["messages"])
                return "fixed", "patch_file", {"path": "answer.txt", "old_string": "partial", "new_string": "fixed"}
            if count in (1, 4, 6):
                return f"check-{count}", "run_command", verify
            assert count in (2, 7)
            return "The verifier failed." if count == 2 else "The verifier passed."

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
                           .replace('thinking="disabled"\n', "") + "\nrepair_verify_after_edit=true\n")
        entry = Path(sys.executable).with_name("wairu")

        def run(args, expected):
            code, expired, stdout, stderr = fixture.invoke(entry, [*flags[:2], *args], env, workspace, 60)
            assert code == expected and not expired and not script.failures, (stdout, stderr, script.failures)
            return stdout

        output = run(["-p", "Repair the verifier.", "--model", f"deepseek:{fixture.MODEL}", "--record-turn",
                      "--output-format", "json", "--allowed-tools", tools, "--tool-scope", tools,
                      "--require-check", command, "--check-timeout", "2", "--reserve-check-round", "--max-tool-rounds", "2"], 9)
        source = json.loads(output)["turn_id"]
        plan = json.loads(run(["turn", "repair", source, "--max-tool-rounds", "6", "--plan"], 0))
        assert plan["repair_verify_after_edit"] is True and plan["check_after_rounds"] == 3
        assert plan["repair_edit_check_limit"] == 2
        assert "repair_reserve_correction" not in plan
        frames = [json.loads(line) for line in run(
            ["turn", "repair", source, "--max-tool-rounds", "6", "--output-format", "jsonl"], 0,
        ).splitlines()]
        checkpoints = [row for row in frames if row["type"] == "check.checkpoint"]
        assert [(row["step"], row["ready_edits_observed"]) for row in checkpoints] == [(1, 1), (3, 1)]
        checks = [row for row in frames if row["type"] == "tool.settled" and row.get("name") == "run_command"]
        assert [row["timed_out"] for row in checks] == [True, False]
        assert target.read_text() == "fixed\n" and len(script.requests) == 7
        repair_id = frames[-1]["turn_id"]
        assert frames[-1]["result"]["required_check"]["status"] == "passed"

        profile.write_text(profile.read_text().replace("repair_verify_after_edit=true", "repair_verify_after_edit=false"))
        replay = json.loads(run(["--resume-turn", repair_id, "--output-format", "json"], 0))
        assert replay["required_check"]["status"] == "passed" and len(script.requests) == 7
