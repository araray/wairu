"""Run bounded repair children and continue their recorded series on restart."""

import json
import os
import shlex
import sqlite3
import subprocess
import sys

from wairu.cli.headless_jsonl import HeadlessJsonl, jsonl_stdout
from wairu.sessions.headless_repair import DEFAULT_DIAGNOSTIC_BYTES
from wairu.sessions.repair_series import read_auto_repair, read_repair_series
from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED
from wairu.sessions.required_edits import EXIT_REQUIRED_EDIT_MISSING


def print_repair_offer(offer):
    format_command = subprocess.list2cmdline if os.name == "nt" else shlex.join
    print(f"Inspect the repair with {format_command(offer['plan_command'])}", file=sys.stderr)
    print(f"Start the repair with {format_command(offer['command'])}", file=sys.stderr)


def repair_planner(journal, workspace, early_config, *, instruction="", diagnostic_bytes=DEFAULT_DIAGNOSTIC_BYTES,
                   compiler_source_bytes=None, python_source_bytes=None, saved_read_bytes=None, require_edit=None, focus=None,
                   max_tool_rounds=None, expected_policy=None):
    from wairu.cli.commands.print_cmd import _resolve_persona_tool_allow
    from wairu.plugins.registry import workspace_plugin_config
    from wairu.sessions.headless_repair import REPAIR_GUIDANCE_VERSION, read_headless_repair, repair_edit_checkpoint_fields
    from wairu.sessions.hooks import build_hook_runner
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.repair_callers import effective_caller_files, repair_caller_seconds
    from wairu.sessions.repair_compiler_context import COMPILER_REPAIR_READERS, compiler_repair_settings
    from wairu.sessions.repair_focus import repair_focus_enabled
    from wairu.sessions.repair_progress import repair_progress_enabled
    from wairu.sessions.repair_python_context import PYTHON_REPAIR_READERS, python_repair_settings
    from wairu.sessions.repair_saved_reads import repair_reader_policies, saved_repair_read_settings

    wairu = (early_config or {}).get("wairu", {})
    protocol = wairu.get("protocol") or {}
    focused = repair_focus_enabled(protocol) if focus is None else focus
    caller_seconds = repair_caller_seconds(protocol) if focused else 0
    compiler_context = compiler_repair_settings(protocol, byte_override=compiler_source_bytes)
    python_context = python_repair_settings(protocol, byte_override=python_source_bytes)
    saved_read_context = saved_repair_read_settings(protocol, byte_override=saved_read_bytes)
    regression_feedback = repair_progress_enabled(protocol)
    revisioned_reads = protocol.get("repair_revisioned_reads", protocol.get("revisioned_file_reads", True))
    if type(revisioned_reads) is not bool:
        raise ValueError("[wairu.protocol].repair_revisioned_reads must be a boolean.")
    compact_guidance = protocol.get("repair_compact_guidance", True)
    if type(compact_guidance) is not bool:
        raise ValueError("[wairu.protocol].repair_compact_guidance must be a boolean.")
    policy_fields = {
        "instruction": instruction, "diagnostic_bytes": diagnostic_bytes, "require_edit": require_edit or [],
        "focus": focused, "max_tool_rounds": max_tool_rounds, "compiler_context": compiler_context,
        "caller_seconds": caller_seconds, "regression_feedback": regression_feedback,
        "revisioned_reads": revisioned_reads,
    }
    legacy_policy = contract_digest(policy_fields)
    python_policy_fields = {**policy_fields, "python_context": python_context}
    python_policy = contract_digest(python_policy_fields)
    saved_read_policy_fields = {**python_policy_fields, "saved_read_context": saved_read_context}
    saved_read_policy = contract_digest(saved_read_policy_fields)
    if expected_policy == legacy_policy and python_source_bytes is None and saved_read_bytes is None:
        python_context, saved_read_context, policy = (0, 0), (0, 0), legacy_policy
    elif expected_policy == python_policy and saved_read_bytes is None:
        saved_read_context, policy = (0, 0), python_policy
    elif expected_policy == saved_read_policy:
        policy = saved_read_policy
    else:
        policy = contract_digest({**saved_read_policy_fields, "compact_guidance": compact_guidance})
    uses_compact_guidance = compact_guidance and policy not in {legacy_policy, python_policy, saved_read_policy}
    files = compiler_files = python_files = read_policies = None
    if caller_seconds or compiler_context[0] or python_context[0] or saved_read_context[0]:
        plugins = workspace_plugin_config(wairu.get("plugins"))
        file_settings = plugins.get("files")
        persona_allow = _resolve_persona_tool_allow(early_config)
        hooks = build_hook_runner(wairu.get("hooks"))
        if caller_seconds:
            files = effective_caller_files(file_settings, persona_allow, hooks)
        if compiler_context[0]:
            compiler_files = effective_caller_files(file_settings, persona_allow, hooks, COMPILER_REPAIR_READERS)
        if python_context[0]:
            python_files = effective_caller_files(file_settings, persona_allow, hooks, PYTHON_REPAIR_READERS)
        if saved_read_context[0]:
            read_policies = repair_reader_policies(plugins, persona_allow, hooks)

    def prepare(source, first):
        repair = read_headless_repair(
            journal, workspace, source, diagnostic_bytes=diagnostic_bytes, instruction=instruction,
            regression_feedback=regression_feedback, focus_unchanged_failure=focused,
            max_tool_rounds=max_tool_rounds, caller_seconds=caller_seconds, files=files,
            compiler_context=compiler_context, compiler_files=compiler_files,
            python_context=python_context, python_files=python_files,
            saved_read_context=saved_read_context, read_policies=read_policies,
            require_edit=require_edit if first else None,
        )
        repair.update(repair_edit_checkpoint_fields(protocol, repair["max_tool_rounds"],
                                                   focus=repair.get("headless_repair_focus")))
        if uses_compact_guidance:
            repair["headless_repair_guidance"] = REPAIR_GUIDANCE_VERSION
        if revisioned_reads and not repair.get("headless_repair_focus") and "read_file" in repair["tool_scope"]:
            repair["repair_revisioned_reads"] = True
        return repair

    return prepare, policy


def repair_turn_options(repair, *, output_format, config, early_config, trace_file, key_from_dotenv=None):
    check = repair["check"]
    return dict(
        prompt=repair["prompt"], config=config, early_config=early_config,
        engine="lite", record_turn=True, pin_task=True, repair_plan=repair, tool_round_limit=repair["max_tool_rounds"],
        tool_scope=",".join(repair["tool_scope"]), allowed_tools=repair["approval"]["allowed_tools"],
        permission_mode=repair["approval"]["permission_mode"], review_tools=repair["review_tools"],
        review_only=",".join(repair["review_only"]) or None, require_edit=repair["required_edits"],
        require_check=check["command"], check_tail_lines=check.get("output_tail_lines"), check_timeout=check.get("timeout"),
        reserve_check_round=True, output_format=output_format,
        trace_file=trace_file, trace_context=trace_file is not None, trace_http=trace_file is not None,
        **({"key_from_dotenv": key_from_dotenv} if key_from_dotenv is not None else {}),
    )


def _resume_repair_options(latest, base, trace_file):
    ordinal = latest["series"]["attempt"]
    path = (trace_file.with_name(f"{trace_file.stem}.attempt-{ordinal}.resume-{latest['tail']}{trace_file.suffix}")
            if trace_file is not None and not latest["closed"] else None)
    return {**base, "prompt": "", "resume_turn": latest["turn_id"], "trace_file": path,
            "trace_context": path is not None, "trace_http": path is not None}


def run_automatic_repair(command, options, attempts):
    """Wrap an opted-in root or reopen its immutable repair allowance."""
    from pathlib import Path
    from uuid import UUID

    from wairu.sessions.journal import default_journal

    early_config = options.get("early_config") or {}
    root = options.get("resume_turn")
    eligible = bool(options.get("require_check") and not options.get("preview_context"))
    if not root and attempts is None and not eligible:
        return None
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    if root:
        root = UUID(root).hex
        admission = read_auto_repair(journal, workspace, root)
        limit = admission["limit"] if admission else 0
        if attempts is not None and attempts != limit:
            raise ValueError("Resume with the automatic repair limit saved in the original turn.")
        if not admission:
            return None
    else:
        settings = early_config.get("wairu")
        protocol = settings.get("protocol") if isinstance(settings, dict) else None
        default_limit = protocol.get("auto_repair_attempts", 0) if eligible and isinstance(protocol, dict) else 0
        limit = attempts if attempts is not None else default_limit
        if type(limit) is not int or not 0 <= limit < 2**31:
            raise ValueError("[wairu.protocol].auto_repair_attempts must be a nonnegative 32-bit integer.")
        if not limit:
            return None
        if not eligible:
            raise ValueError("--repair-attempts requires a new Lite prompt with --require-check, or a recorded resume.")
        admission = None

    if options["output_format"] not in {"text", "json", "jsonl"}:
        raise ValueError("Choose text, json or jsonl for --output-format.")
    prepare, policy = repair_planner(journal, workspace, early_config,
                                     expected_policy=admission["policy"] if admission else None)
    if admission and admission["policy"] != policy:
        raise ValueError("Restore the repair planning settings saved with the original automatic repair turn.")
    if not admission:
        admission = {"limit": limit, "policy": policy}
        options = {**options, "headless_auto_repair": admission}
    return run_repair_series(
        command, prepare, journal, workspace, {**admission, "root": root, "attempt": 1}, children=[],
        output_format=options["output_format"], config=options.get("config"), early_config=early_config,
        trace_file=options.get("trace_file"), root_options=options,
    )


def run_repair_series(command, prepare, journal, workspace, series, *, children, output_format, config,
                      early_config, trace_file, root_options=None):
    root, limit = series.get("root"), series["limit"]
    running_root = root_options is not None
    base = {"output_format": "jsonl", "config": config, "early_config": early_config,
            **({"key_from_dotenv": root_options["key_from_dotenv"]}
               if running_root and root_options.get("key_from_dotenv") is not None else {})}
    if running_root:
        options = {**root_options, "output_format": "jsonl"}
    elif children:
        options = _resume_repair_options(children[-1], base, trace_file)
    else:
        repair = {**prepare(root, True), "headless_repair_series": series}
        options = repair_turn_options(repair, **base, trace_file=trace_file)
    with jsonl_stdout(write_frames=output_format == "jsonl") as stream:
        stream.emit("start", mode="auto_repair" if running_root else "repair",
                    **({"root_turn_id": root} if root else {}), max_attempts=limit)
        while True:
            code = stream.execute(command, **options)
            result = stream.payload or {}
            if running_root and root is None:
                root = result.get("turn_id") or stream.turn_id
            children = read_repair_series(journal, workspace, root) if root else []
            latest = children[-1] if children else None
            recovery = result.get("recovery") or {}
            if stream.broken or code not in {EXIT_REQUIRED_CHECK_FAILED, EXIT_REQUIRED_EDIT_MISSING}:
                passed = code == 0 and (result.get("required_check") or {}).get("status") == "passed"
                stop = "passed" if passed and not stream.broken else "stopped"
                break
            source_turn_id = root
            if not running_root:
                source_turn_id = latest["turn_id"] if latest and latest["closed"] else None
            if (not source_turn_id or recovery.get("action") != "repair"
                    or recovery["source"]["turn_id"] != source_turn_id
                    or any(call.get("approved") is False for call in result.get("tool_calls", ()))):
                stop = "stopped"
                break
            if running_root and latest:
                options = _resume_repair_options(latest, base, trace_file)
            else:
                ordinal = 1 if running_root else latest["series"]["attempt"] + 1
                if ordinal > limit:
                    stop = "limit_reached"
                    break
                try:
                    repair = prepare(source_turn_id, ordinal == 1)
                    if repair["source"] != recovery["source"]:
                        raise ValueError("The failed verifier changed after its repair offer.")
                except (ValueError, OSError, sqlite3.Error) as exc:
                    print(f"The next repair is unavailable. {exc}", file=sys.stderr)
                    stop = "stopped"
                    break
                repair["headless_repair_series"] = {**series, "root": root, "attempt": ordinal}
                path = (trace_file.with_name(f"{trace_file.stem}.attempt-{ordinal}{trace_file.suffix}")
                        if trace_file is not None else None)
                options = repair_turn_options(repair, **base, trace_file=path)
            if not running_root:
                stream.emit("repair.attempt_finished", repair_turn_id=latest["turn_id"],
                            attempt=latest["series"]["attempt"], exit_code=code)
            running_root = False
            next_stream = HeadlessJsonl(stream.output)
            next_stream.seq, next_stream.broken = stream.seq, stream.broken
            stream = next_stream
        summary = {
            "root_turn_id": root, "limit": limit, "stop": stop,
            "attempts": [{"turn_id": child["turn_id"], "closed": child["closed"],
                          "source_turn_id": child["source"]["turn_id"]} for child in children],
        }
        if output_format == "jsonl":
            return stream.finish(code, repair_series=summary)
    if output_format == "json":
        result = stream.payload if stream.payload is not None else stream.result_fields(code)
        if stream.turn_id and "turn_id" not in result:
            result = {**result, "turn_id": stream.turn_id}
        print(json.dumps({**result, "repair_series": summary}, ensure_ascii=False))
    else:
        from wairu.cli.commands.print_cmd import render_headless_response

        if (offer := (stream.payload or {}).get("recovery")) and offer.get("action") == "repair":
            print_repair_offer(offer)
        if stream.payload is not None:
            render_headless_response(stream.payload)
        if children:
            print(f"Repair attempts opened {len(children)} of {limit}. Latest turn {children[-1]['turn_id']}.",
                  file=sys.stderr)
    return code
