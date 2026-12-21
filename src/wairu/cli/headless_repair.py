"""Run bounded repair children and continue their recorded series on restart."""

import json
import os
import shlex
import sqlite3
import subprocess
import sys

from wairu.cli.headless_jsonl import HeadlessJsonl, jsonl_stdout
from wairu.sessions.repair_series import read_repair_series
from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED


def print_repair_offer(offer):
    format_command = subprocess.list2cmdline if os.name == "nt" else shlex.join
    print(f"Inspect the repair with {format_command(offer['plan_command'])}", file=sys.stderr)
    print(f"Start the repair with {format_command(offer['command'])}", file=sys.stderr)


def repair_turn_options(repair, *, output_format, config, early_config, trace_file):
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
    )


def run_repair_series(command, prepare, journal, workspace, series, *, children, output_format, config,
                      early_config, trace_file):
    root, limit = series["root"], series["limit"]
    base = {"output_format": "jsonl", "config": config, "early_config": early_config}
    if children:
        latest = children[-1]
        ordinal = latest["series"]["attempt"]
        path = (trace_file.with_name(f"{trace_file.stem}.attempt-{ordinal}.resume-{latest['tail']}{trace_file.suffix}")
                if trace_file is not None and not latest["closed"] else None)
        options = {**base, "prompt": "", "resume_turn": latest["turn_id"], "trace_file": path,
                   "trace_context": path is not None, "trace_http": path is not None}
    else:
        repair = {**prepare(root, True), "headless_repair_series": series}
        options = repair_turn_options(repair, **base, trace_file=trace_file)
    with jsonl_stdout(write_frames=output_format == "jsonl") as stream:
        stream.emit("start", mode="repair", root_turn_id=root, max_attempts=limit)
        while True:
            code = stream.execute(command, **options)
            result = stream.payload or {}
            children = read_repair_series(journal, workspace, root)
            latest = children[-1] if children else None
            recovery = result.get("recovery") or {}
            if stream.broken or code != EXIT_REQUIRED_CHECK_FAILED:
                passed = code == 0 and (result.get("required_check") or {}).get("status") == "passed"
                stop = "passed" if passed and not stream.broken else "stopped"
                break
            if (not latest or not latest["closed"] or recovery.get("action") != "repair"
                    or recovery["source"]["turn_id"] != latest["turn_id"]
                    or any(call.get("approved") is False for call in result.get("tool_calls", ()))):
                stop = "stopped"
                break
            ordinal = latest["series"]["attempt"] + 1
            if ordinal > limit:
                stop = "limit_reached"
                break
            try:
                repair = prepare(latest["turn_id"], False)
                if repair["source"] != recovery["source"]:
                    raise ValueError("The failed verifier changed after its repair offer.")
            except (ValueError, OSError, sqlite3.Error) as exc:
                print(f"The next repair is unavailable. {exc}", file=sys.stderr)
                stop = "stopped"
                break
            repair["headless_repair_series"] = {**series, "attempt": ordinal}
            path = (trace_file.with_name(f"{trace_file.stem}.attempt-{ordinal}{trace_file.suffix}")
                    if trace_file is not None else None)
            options = repair_turn_options(repair, **base, trace_file=path)
            stream.emit("repair.attempt_finished", repair_turn_id=latest["turn_id"],
                        attempt=latest["series"]["attempt"], exit_code=code)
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
        if stream.payload and (response := stream.payload.get("response")):
            print(response)
        if (offer := (stream.payload or {}).get("recovery")) and offer.get("action") == "repair":
            print_repair_offer(offer)
        if children:
            print(f"Repair attempts opened {len(children)} of {limit}. Latest turn {children[-1]['turn_id']}.",
                  file=sys.stderr)
    return code
