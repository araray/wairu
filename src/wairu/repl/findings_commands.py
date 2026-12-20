"""Run and inspect source-checked Darwin reviews in a terminal conversation."""

import shlex
from pathlib import Path

from wairu.sessions.darwin_findings import check_darwin_findings_contract
from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, find_darwin_recording
from wairu.sessions.findings_source_guidance import DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.swarm_findings import finding_summary
from wairu.sessions.swarm_submissions import read_manifest
from wairu.sessions.turn_findings import DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES

RUN_USAGE = "Use /findings run MANIFEST [--from-swarm|--no-from-swarm|--swarm-only] [--repairs N] -- PROMPT."
SHOW_USAGE = "Use /findings show [TURN_ID]."


def prepare_findings_request(session, args):
    lexer = shlex.shlex(args, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    options = []
    for token in lexer:
        if token == "--":
            break
        options.append(token)
    else:
        raise ValueError(RUN_USAGE)
    prompt = lexer.instream.read().strip()
    if not options or not prompt:
        raise ValueError(RUN_USAGE)
    if session.active_engine != "darwin" or not session.can_admit_response_schema("darwin"):
        raise ValueError("Use a recorded Darwin terminal with [wairu.darwin].repl_record_turns = true.")
    if session.response_schema is not None:
        raise ValueError("Clear the response schema before running a findings review.")
    if session.staged_images:
        raise ValueError("Clear staged images with /image clear before running a findings review.")
    path, *flags = options
    protocol = session._wairu_config_section("protocol")
    from_swarm = protocol.get("repl_findings_from_swarm", False)
    if type(from_swarm) is not bool:
        raise ValueError("repl_findings_from_swarm must be a boolean.")
    swarm_only = protocol.get("repl_findings_swarm_only", False)
    if type(swarm_only) is not bool:
        raise ValueError("repl_findings_swarm_only must be a boolean.")
    from_swarm = from_swarm or swarm_only
    synthesize_when_covered = protocol.get("repl_findings_synthesize_when_covered", True)
    if type(synthesize_when_covered) is not bool:
        raise ValueError("repl_findings_synthesize_when_covered must be a boolean.")
    target_missing = protocol.get("repl_findings_target_missing", True)
    if type(target_missing) is not bool:
        raise ValueError("repl_findings_target_missing must be a boolean.")
    repairs = protocol.get("repl_findings_repairs", 1)
    seen = set()
    flags = iter(flags)
    for flag in flags:
        if flag in seen:
            raise ValueError(RUN_USAGE)
        seen.add(flag)
        if flag in {"--from-swarm", "--no-from-swarm", "--swarm-only"}:
            if len(seen & {"--from-swarm", "--no-from-swarm", "--swarm-only"}) > 1:
                raise ValueError(RUN_USAGE)
            from_swarm = flag != "--no-from-swarm"
            swarm_only = flag == "--swarm-only"
        elif flag == "--repairs":
            value = next(flags, "")
            if not value.isascii() or not value.isdecimal() or len(value) > 19:
                raise ValueError("--repairs must be a bounded nonnegative integer.")
            repairs = int(value)
        else:
            raise ValueError(RUN_USAGE)
    contract = {
        "manifest": read_manifest(Path(path).expanduser(), "findings"),
        "repairs": repairs,
        "excerpt_bytes": protocol.get("repl_findings_repair_excerpt_bytes", DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES),
        "synthesis_bytes": protocol.get("repl_findings_synthesis_excerpt_bytes", DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES),
        **({"from_swarm": True, "include_partial_batches": True} if from_swarm else {}),
        **({"swarm_only": True} if swarm_only else {}),
        **({"synthesize_when_covered": True} if swarm_only and synthesize_when_covered else {}),
        **({"target_missing": True} if swarm_only and target_missing else {}),
    }
    check_darwin_findings_contract(contract)
    return prompt, contract


def format_findings_verdict(report, *, show_evidence=False):
    label = "Verified" if report["status"] == "verified" else "Incomplete"
    lines = [f"Findings · {label} · {report['verified']}/{report['required']} · turn {report['turn_id']}"]
    for row in report["report"]["findings"]:
        line = finding_summary({"findings": [row]})
        citation = row.get("citation") if "issue" not in row else None
        if citation:
            path = report["ranges"][citation["range"] - 1]["path"]
            line += f" · {path}:{citation['line']}"
        lines.append(line)
        if show_evidence and citation:
            receipts = ", ".join(f"#{sequence}" for sequence in row["read_receipts"])
            lines.append(f"  {citation['quote']} · evidence {receipts}")
    return "\n".join(lines)


def inspect_findings(parent, turn_id=None):
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    if turn_id is None:
        try:
            with journal.transaction() as db:
                latest = db.execute(
                    """SELECT s.id FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
                       WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind='darwin.completed'
                       AND json_type(e.body,'$.required_findings')='object' ORDER BY s.rowid DESC LIMIT 1""",
                    (workspace, parent, INTERACTIVE_DARWIN_RECORDING),
                ).fetchone()
        except (FileNotFoundError, UninitializedJournal):
            latest = None
        turn_id = latest["id"] if latest else None
    recording = find_darwin_recording(turn_id, include_interactive=True, journal=journal, workspace=workspace)
    if recording is not None:
        recording.load()
        if report := (recording.completed or {}).get("required_findings"):
            return format_findings_verdict(report, show_evidence=True)
    raise ValueError("Choose a completed recorded Darwin findings turn in this workspace.")
