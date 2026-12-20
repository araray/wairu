"""Frozen worktree verifier profiles and their journal projections."""

import json
import os
import re
import stat
import tomllib
from pathlib import Path

from wairu.git_environment import repository_environment
from wairu.plugins.workspace import open_canonical_file, supports_nofollow_reads
from wairu.sessions.journal import contract_digest
from wairu.sessions.local_process import run_local_command, shell_output_sink
from wairu.sessions.required_check import ShellTestPolicy, settled_shell_verdict
from wairu.sessions.test_output import CapturedTestTails, RUNNER_LABELS, record_test_pipeline_exit, retain_test_observations

PROFILED_WORKTREE_CATEGORY = "worktree-profiled"
ROUND_STARTED = "worktree.verification_round_started"
VERIFIER_STARTED = "worktree.verification_started"
VERIFIER_FINISHED = "worktree.verification_finished"
VERIFIER_EXIT_FAILURES = frozenset({"failed", "inconsistent"})
VERIFIER_FAILURE_STATES = VERIFIER_EXIT_FAILURES | {"timed_out"}
VERIFIER_TEST_FIELDS = ("test_summary_conflicts", "test_pipeline_runner")
_PROFILE_FILE_LIMIT = 32_768
_CHECK_NAME = re.compile(r"[a-z][a-z0-9_-]{0,39}")
ALL_DRAFT_CHECKS = "@all"
COUNTER_REPORT = "counters-v1"
COUNTER_REPORT_ENV = "WAIRU_VERIFIER_REPORT"
_REVIEW_PURPOSE_BYTES = 320
GOAL_DIAGNOSTICS = "diagnostics"
_COUNTER_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
_REPORT_BYTES = 8192
MAX_DIAGNOSTIC_SOURCE_BYTES = 8192
DEFAULT_DIAGNOSTIC_SOURCE_BYTES = 1024
DEFAULT_DIAGNOSTIC_CONTEXT_LINES = 2
DEFAULT_DIAGNOSTIC_BYTES = 2048
MIN_DIAGNOSTIC_BYTES = 128
MAX_DIAGNOSTIC_BYTES = 8192
MAX_VERIFIER_TIMEOUT_SECONDS = 3600
VERIFIER_PREVIEW_LIMIT = 16_384
DIAGNOSTIC_STREAMS = ("stdout", "stderr")
DIAGNOSTIC_STREAM_FIELDS = {*DIAGNOSTIC_STREAMS, *(f"{name}_truncated" for name in DIAGNOSTIC_STREAMS)}
_DIAGNOSTIC_OMISSION = b"\n... (middle omitted) ...\n"
_PYTHON_LOCATION = re.compile(r'File "([^"\n]+)", line ([1-9][0-9]{0,7})')
_DIAGNOSTIC_ORIGIN = r"^[ \t]*(?:[0-9]+>[ \t]*)?((?:[a-zA-Z]:[/\\])?[^:\r\n]+?)"
_NUMBERED_LOCATION = re.compile(_DIAGNOSTIC_ORIGIN + r":([1-9][0-9]{0,7})(?::[0-9]+)?:", re.MULTILINE)
_MSVC_LOCATION = re.compile(_DIAGNOSTIC_ORIGIN + r"\(([1-9][0-9]{0,7})(?:,[ \t]*[0-9]+)?\)[ \t]*:", re.MULTILINE)


def valid_check_name(name: object) -> bool:
    return isinstance(name, str) and _CHECK_NAME.fullmatch(name) is not None


def valid_draft_check_name(name: object) -> bool:
    return valid_check_name(name) or (isinstance(name, str) and name == ALL_DRAFT_CHECKS)


def profile_has_draft_check(profile, selection):
    return profile is not None and (
        selection == ALL_DRAFT_CHECKS or any(check["name"] == selection for check in profile["checks"])
    )


def valid_verifier_counters(counters):
    return (
        isinstance(counters, dict) and 1 <= len(counters) <= 16
        and all(isinstance(name, str) and _COUNTER_NAME.fullmatch(name)
                and type(count) is int and 0 <= count < 2**31 for name, count in counters.items())
    )


def read_verifier_counters(path: Path) -> dict:
    from wairu.sessions.response_schema import _unique_fields

    if not supports_nofollow_reads():
        raise ValueError("Verifier reports require filesystem support for no-follow opens")
    with open_canonical_file(path) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("The verifier report must be a regular file")
        payload = stream.read(_REPORT_BYTES + 1)
    if len(payload) > _REPORT_BYTES:
        raise ValueError("The verifier report exceeds its byte limit")
    report = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields)
    if (not isinstance(report, dict) or report.keys() != {"version", "counters"}
            or type(report["version"]) is not int or report["version"] != 1
            or not valid_verifier_counters(report["counters"])):
        raise ValueError("Invalid verifier counter report")
    return report["counters"]


def verifier_environment(directory: Path, report=None):
    env = repository_environment()
    env.pop(COUNTER_REPORT_ENV, None)
    path = directory.resolve(strict=True) / "report.json" if report == COUNTER_REPORT else None
    if path is not None:
        env[COUNTER_REPORT_ENV] = str(path)
    return env, path


def collect_verifier_counters(result, path):
    if path is None or result["state"] not in {"passed", *VERIFIER_EXIT_FAILURES}:
        return
    try:
        result["counters"] = read_verifier_counters(path)
    except FileNotFoundError:
        result["report_error"] = "missing"
    except (OSError, ValueError, RecursionError):
        result["report_error"] = "invalid"
    if result["state"] == "passed" and "report_error" in result:
        result["state"] = "unavailable"


async def run_verifier_command(
    argv: list[str], *, timeout: float, cwd: Path, env: dict[str, str], test_summaries: bool,
) -> dict:
    """Retain test observations from the native pipes before clipping their previews."""
    current_sink = shell_output_sink.get()
    captured = CapturedTestTails(current_sink) if test_summaries else None
    token = shell_output_sink.set(captured or current_sink)
    try:
        result = await run_local_command(
            argv, timeout_seconds=timeout, output_limit=VERIFIER_PREVIEW_LIMIT,
            output_excerpt=True, cwd=cwd, env=env,
        )
    finally:
        shell_output_sink.reset(token)
    if captured is not None:
        return retain_test_observations(result, captured.text(), test_policy=ShellTestPolicy.UNITTEST)
    return result


def _shell_verifier_script(argv):
    """Recognize a literal Bourne shell command with no admitted pipefail option."""
    if not argv or Path(argv[0]).name not in ("sh", "dash", "bash"):
        return None
    for index, option in enumerate(argv[1:-1], start=1):
        if re.fullmatch(r"-[elu]*c[elu]*", option):
            return argv[index + 1]
        if option not in ("--noprofile", "--norc") and not re.fullmatch(r"-[elu]+", option):
            break
    return None


def verifier_exit_outcome(result, *, test_summaries=True, argv=(), unavailable_exit_codes=()):
    if unavailable_exit_codes and not result["timed_out"] and result["returncode"] in unavailable_exit_codes:
        return {"state": "unavailable"}
    if test_summaries and (script := _shell_verifier_script(argv)):
        result = record_test_pipeline_exit(result, {"command": script}, pipefail=False)
    verdict = settled_shell_verdict(
        {"success": True, "result": result}, summaries="all" if test_summaries else "none",
        test_policy=ShellTestPolicy.UNITTEST,
    )
    return {"state": verdict["status"], **verifier_test_evidence(verdict)}


def valid_verifier_conflicts(exit_code, runners):
    return (type(exit_code) is int and exit_code == 0 and isinstance(runners, list)
            and bool(runners) and runners == [runner for runner in RUNNER_LABELS if runner in runners])


def verifier_conflict_evidence(result):
    if "test_summary_conflicts" in result:
        return {"test_summary_conflicts": result["test_summary_conflicts"]}
    return {}


def verifier_test_evidence(result):
    return {key: result[key] for key in VERIFIER_TEST_FIELDS if key in result}


def unconfirmed_verifier_pipeline(evidence):
    runner = evidence.get("test_pipeline_runner")
    return (evidence.get("state") == "unconfirmed" and type(evidence.get("exit_code")) is int
            and evidence["exit_code"] == 0 and isinstance(runner, str) and runner in RUNNER_LABELS)


def failed_verifier_exit(evidence):
    exit_code = evidence.get("exit_code")
    if evidence.get("state") == "inconsistent":
        return valid_verifier_conflicts(exit_code, evidence.get("test_summary_conflicts"))
    return evidence.get("state") == "failed" and type(exit_code) is int and exit_code != 0


def _valid_diagnostic_bytes(value):
    return type(value) is int and MIN_DIAGNOSTIC_BYTES <= value <= MAX_DIAGNOSTIC_BYTES


def _profile_payload(document):
    required = {"version", "checks"}
    if (not required <= document.keys() <= required | {"writer_check", "writer_check_base"}
            or type(document["version"]) is not int or document["version"] != 1):
        raise ValueError("A verifier profile requires version = 1 and an ordered checks array")
    checks = document["checks"]
    if not isinstance(checks, list) or not 1 <= len(checks) <= 8:
        raise ValueError("A verifier profile requires 1 to 8 checks")
    seen = set()
    fields = {"name", "argv", "timeout_seconds"}
    optional = {
        "report", "goal_feedback", "goal_baseline", "diagnostic_source_bytes",
        "diagnostic_context_lines", "diagnostic_head_bytes", "diagnostic_bytes", "review_purpose", "test_summaries",
        "unavailable_exit_codes",
    }
    for check in checks:
        if not isinstance(check, dict) or not fields <= check.keys() <= fields | optional:
            raise ValueError("Each verifier check requires name, argv and timeout_seconds")
        if "report" in check and check["report"] != COUNTER_REPORT:
            raise ValueError("The verifier report must use counters-v1")
        if "test_summaries" in check and type(check["test_summaries"]) is not bool:
            raise ValueError("Verifier test_summaries must be true or false")
        if "unavailable_exit_codes" in check:
            codes = check["unavailable_exit_codes"]
            if (not isinstance(codes, list) or not 1 <= len(codes) <= 16
                    or any(type(code) is not int or not 1 <= code <= 255 for code in codes)
                    or len(set(codes)) != len(codes)):
                raise ValueError("Verifier unavailable_exit_codes requires 1 to 16 distinct exit codes from 1 through 255")
        if "review_purpose" in check:
            purpose = check["review_purpose"]
            if (not isinstance(purpose, str) or not purpose.strip() or not purpose.isprintable()
                    or len(purpose.encode()) > _REVIEW_PURPOSE_BYTES):
                raise ValueError(f"Verifier review_purpose must be one printable line of at most {_REVIEW_PURPOSE_BYTES} bytes")
        if "goal_feedback" in check and check["goal_feedback"] != GOAL_DIAGNOSTICS:
            raise ValueError("Goal check feedback must use diagnostics")
        if "goal_baseline" in check and type(check["goal_baseline"]) is not bool:
            raise ValueError("Goal baseline must be true or false")
        diagnostic_bytes = check.get("diagnostic_bytes", DEFAULT_DIAGNOSTIC_BYTES)
        if not _valid_diagnostic_bytes(diagnostic_bytes):
            raise ValueError(f"Verifier diagnostic_bytes must be between {MIN_DIAGNOSTIC_BYTES} and {MAX_DIAGNOSTIC_BYTES}")
        head = check.get("diagnostic_head_bytes", diagnostic_bytes // 2)
        max_head = diagnostic_bytes - len(_DIAGNOSTIC_OMISSION) - 1
        if type(head) is not int or not 0 <= head <= max_head:
            raise ValueError(f"Verifier diagnostic_head_bytes must be between 0 and {max_head}")
        budget = check.get("diagnostic_source_bytes", 0)
        radius = check.get("diagnostic_context_lines", DEFAULT_DIAGNOSTIC_CONTEXT_LINES)
        if type(budget) is not int or not 0 <= budget <= MAX_DIAGNOSTIC_SOURCE_BYTES:
            raise ValueError("Verifier diagnostic_source_bytes must be between 0 and 8192")
        if type(radius) is not int or not 0 <= radius <= 20 or ("diagnostic_context_lines" in check and not budget):
            raise ValueError("Verifier diagnostic_context_lines needs a source byte allowance and a value from 0 to 20")
        name, argv, timeout = check["name"], check["argv"], check["timeout_seconds"]
        if not valid_check_name(name) or name in seen:
            raise ValueError("Verifier check names must be unique lowercase identifiers")
        seen.add(name)
        if (not isinstance(argv, list) or not 1 <= len(argv) <= 64
            or not all(isinstance(arg, str) and "\x00" not in arg and len(arg.encode()) <= 4096 for arg in argv)
            or not Path(argv[0]).is_absolute()):
            raise ValueError("Verifier checks require literal argv and an absolute executable path")
        if type(timeout) is not int or not 1 <= timeout <= MAX_VERIFIER_TIMEOUT_SECONDS:
            raise ValueError("Verifier check timeout must be 1 to 3600 seconds")
    if sum(check["timeout_seconds"] for check in checks) > MAX_VERIFIER_TIMEOUT_SECONDS:
        raise ValueError("The total verifier profile timeout cannot exceed 3600 seconds")
    if "writer_check" in document:
        selection = document["writer_check"]
        if not valid_draft_check_name(selection) or not profile_has_draft_check(document, selection):
            raise ValueError("Verifier writer_check must name a check in the profile or use @all")
    if "writer_check_base" in document and (
        "writer_check" not in document or type(document["writer_check_base"]) is not bool
    ):
        raise ValueError("Verifier writer_check_base must be a boolean and requires writer_check")
    return document


def read_profile(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(_PROFILE_FILE_LIMIT + 1)
    if len(raw) > _PROFILE_FILE_LIMIT:
        raise ValueError("Verifier profile exceeds 32 KiB")
    try:
        document = tomllib.loads(raw.decode())
    except ValueError as exc:
        raise ValueError(f"Invalid verifier profile: {exc}") from exc
    if isinstance(checks := document.get("checks"), list):
        # Freeze the effective default at admission. Validation must continue
        # to accept earlier recorded profiles whose missing field meant zero.
        document["checks"] = [
            {"diagnostic_source_bytes": DEFAULT_DIAGNOSTIC_SOURCE_BYTES, **check}
            if isinstance(check, dict) else check for check in checks
        ]
    payload = _profile_payload(document)
    return {**payload, "sha256": contract_digest(payload)}


def validate_profile(profile: dict) -> None:
    if not isinstance(profile, dict):
        raise ValueError("Invalid recorded verifier profile")
    payload = _profile_payload({key: value for key, value in profile.items() if key != "sha256"})
    if profile.get("sha256") != contract_digest(payload):
        raise ValueError("Recorded verifier profile digest changed")


def verifier_runs(events: list[dict]) -> dict[str, dict]:
    runs = {}
    for event in events:
        body = event["body"]
        if event["kind"] == VERIFIER_STARTED:
            runs[body["run"]] = {**body, "admitted_seq": event["seq"], "state": "unconfirmed"}
        elif event["kind"] == VERIFIER_FINISHED:
            runs[body["run"]].update(body, seq=event["seq"])
    return runs


def counter_evidence(run):
    if valid_verifier_counters(run.get("counters")):
        return {"counters": run["counters"]}
    if run.get("report_error") in ("missing", "invalid"):
        return {"report_error": run["report_error"]}
    return {}


def format_verifier_counters(counters):
    return " · ".join(f"{value:,} {name.replace('_', ' ')}" for name, value in sorted(counters.items()))


def bounded_verifier_text(data: bytes, limit: int, head_bytes: int) -> tuple[str, bool]:
    """Clip UTF-8 at character boundaries and retain the final diagnostic."""
    if len(data) <= limit:
        return data.decode(), False
    if limit == 0:
        return "", True
    if head_bytes and limit > len(_DIAGNOSTIC_OMISSION) + 1:
        head_bytes = min(head_bytes, limit - len(_DIAGNOSTIC_OMISSION) - 1)
        tail_bytes = limit - head_bytes - len(_DIAGNOSTIC_OMISSION)
        head = data[:head_bytes].decode(errors="ignore")
        tail = data[-tail_bytes:].decode(errors="ignore")
        return head + _DIAGNOSTIC_OMISSION.decode() + tail, True
    return data[-limit:].decode(errors="ignore"), True


def verifier_diagnostic_preview(run, head_bytes=None, *, diagnostic_bytes=DEFAULT_DIAGNOSTIC_BYTES):
    """Keep the first failure detail and the verifier's final summary within the byte limit."""
    from wairu.sessions.session_redaction import redact_known_secrets

    if not _valid_diagnostic_bytes(diagnostic_bytes):
        raise ValueError("Invalid verifier diagnostic byte allowance")
    if head_bytes is None:
        head_bytes = diagnostic_bytes // 2
    if type(head_bytes) is not int or not 0 <= head_bytes < diagnostic_bytes - len(_DIAGNOSTIC_OMISSION):
        raise ValueError("Invalid verifier diagnostic opening allowance")
    preview = {}
    for name in DIAGNOSTIC_STREAMS:
        data = redact_known_secrets(run.get(name) or "").encode()
        if not data:
            continue
        preview[name], truncated = bounded_verifier_text(data, diagnostic_bytes, head_bytes)
        if truncated:
            preview[f"{name}_truncated"] = True
    return preview


def valid_verifier_diagnostic_streams(preview, *, diagnostic_bytes=DEFAULT_DIAGNOSTIC_BYTES):
    return _valid_diagnostic_bytes(diagnostic_bytes) and all(
        (name not in preview or (isinstance(preview[name], str) and len(preview[name].encode()) <= diagnostic_bytes))
        and (f"{name}_truncated" not in preview or (preview[f"{name}_truncated"] is True and name in preview))
        for name in DIAGNOSTIC_STREAMS
    )


def verifier_output(run, *, head_bytes=0, diagnostic_bytes=None):
    """Reuse admitted diagnostic bytes. Older receipts keep their original tail projection."""
    if diagnostic_bytes is None:
        diagnostic_bytes = run.get("diagnostic_bytes", DEFAULT_DIAGNOSTIC_BYTES)
    if "diagnostic_preview" in run:
        preview = run["diagnostic_preview"]
        if (not isinstance(preview, dict) or preview.keys() - DIAGNOSTIC_STREAM_FIELDS
                or not valid_verifier_diagnostic_streams(preview, diagnostic_bytes=diagnostic_bytes)):
            raise ValueError("Invalid saved verifier diagnostic preview")
    else:
        preview = verifier_diagnostic_preview(run, head_bytes, diagnostic_bytes=diagnostic_bytes)
    return {"state": run["state"], "exit_code": run.get("returncode"),
            **verifier_test_evidence(run), **counter_evidence(run), **preview}


def failed_diagnostic_locations(diagnostics, *, include_timeout=False):
    """Read source coordinates from the bounded diagnostic text."""
    states = VERIFIER_FAILURE_STATES if include_timeout else VERIFIER_EXIT_FAILURES
    if not isinstance(diagnostics, dict) or diagnostics.get("state") not in states:
        return []
    text = "\n".join(str(diagnostics.get(key, "")) for key in ("stderr", "stdout"))
    return [(path.strip(), int(line))
            for pattern in (_PYTHON_LOCATION, _NUMBERED_LOCATION, _MSVC_LOCATION) for path, line in pattern.findall(text)]


def profile_rounds(events):
    return [{"admitted_seq": event["seq"], **event["body"]} for event in events if event["kind"] == ROUND_STARTED]


def round_summary(profile, admission, runs, *, superseded=False):
    """Expose ordered check states and receipt IDs without command arguments or output."""
    by_name = {run["check"]: run for run in runs.values() if run.get("round") == admission["round"]}
    checks = []
    for check in profile["checks"]:
        name = check["name"]
        run = by_name.get(name, {})
        checks.append({"name": name, "state": run.get("state", "pending"),
                       **{key: run[key] for key in ("run", "seq") if key in run},
                       **verifier_test_evidence(run), **counter_evidence(run)})
    states = {check["state"] for check in checks}
    if superseded:
        state = "superseded"
    elif "unconfirmed" in states:
        state = "unconfirmed"
    elif "pending" in states:
        state = "pending"
    elif states <= {"passed", "unavailable"} and any(
        run.get("state") == "unavailable" and run.get("returncode") in spec.get("unavailable_exit_codes", ())
        for spec in profile["checks"] if (run := by_name.get(spec["name"]))
    ):
        state = "unavailable"
    else:
        state = "passed" if states == {"passed"} else "failed"
    return {**admission, "state": state, "checks": checks}


def check_profile_receipts(events, profile, base, head, sequences, *, approving, required):
    rounds = [row for row in profile_rounds(events) if (row["base"], row["head"]) == (base, head)]
    latest = rounds[-1]["round"] if rounds else None
    eligible = {
        run["seq"]: run for run in verifier_runs(events).values()
        if latest and run.get("round") == latest and run.get("profile_sha256") == profile["sha256"]
        and (run["base"], run["head"]) == (base, head) and "seq" in run
        and (not approving or run["state"] == "passed")
    }
    if required and {run["check"] for run in eligible.values()} != {check["name"] for check in profile["checks"]}:
        raise ValueError("The latest verifier profile round lacks the required exact-revision receipts")
    if required and sequences and set(sequences) != eligible.keys():
        raise ValueError("Select all receipts from the latest verifier profile round")
    if not set(sequences) <= eligible.keys():
        raise ValueError("Verification is stale for the latest verifier profile round")
    return [eligible[seq] for seq in sorted(sequences or (eligible if required else ()))]


def failed_check(events, profile, base, head, run_id):
    run = verifier_runs(events).get(run_id, {})
    state = run.get("state")
    if (state not in VERIFIER_FAILURE_STATES or "seq" not in run
            or run.get("timed_out") is not (state == "timed_out")):
        raise ValueError("Choose a finished failed check, conflicting test summary, "
                         "or settled timeout from the pinned verifier profile")
    [selected] = check_profile_receipts(events, profile, base, head, [run["seq"]], approving=False, required=False)
    spec = next((check for check in profile["checks"] if check["name"] == selected["check"]), None)
    if (not spec or selected["argv"] != spec["argv"] or selected["timeout_seconds"] != spec["timeout_seconds"]
            or selected.get("diagnostic_head_bytes") != spec.get("diagnostic_head_bytes")
            or selected.get("diagnostic_bytes") != spec.get("diagnostic_bytes")
            or selected.get("test_summaries") != spec.get("test_summaries")
            or selected.get("unavailable_exit_codes") != spec.get("unavailable_exit_codes")
            or not (failed_verifier_exit({**selected, "exit_code": selected.get("returncode")})
                    or (state == "timed_out" and type(selected.get("returncode")) is int
                        and selected["returncode"] != 0))):
        raise ValueError("The verifier receipt differs from its pinned check")
    return selected


def failure_pin(assignment, run):
    return {"assignment": assignment, **{key: run[key] for key in (
        "run", "round", "base", "head", "seq", "check", "profile_sha256",
    )}, "receipt_sha256": contract_digest(run)}


def valid_failure_pin(value):
    lengths = {"assignment": (32,), "run": (32,), "round": (32,), "head": (40, 64), "base": (40, 64),
               "profile_sha256": (64,), "receipt_sha256": (64,)}
    return (isinstance(value, dict) and value.keys() == lengths.keys() | {"seq", "check"}
            and type(value["seq"]) is int and value["seq"] > 0 and valid_check_name(value["check"])
            and all(isinstance(text := value[key], str) and len(text) in size and re.fullmatch(r"[0-9a-f]+", text)
                    for key, size in lengths.items()))


def _verifier_events(db, journal, binding, pin):
    row = db.execute("SELECT category FROM streams WHERE id=? AND workspace=?",
                     (pin["assignment"], binding["common"])).fetchone()
    if row is None:
        raise ValueError("The pinned verifier assignment is unavailable")
    return list(journal.replay_in(db, binding["common"], row["category"], pin["assignment"]))


def require_failure_pin(db, journal, binding, pin):
    events = _verifier_events(db, journal, binding, pin)
    profile = events[0]["body"].get("verification_profile") if events else None
    validate_profile(profile)
    run = failed_check(events, profile, pin["base"], pin["head"], pin["run"])
    if failure_pin(pin["assignment"], run) != pin:
        raise ValueError("The pinned verifier receipt changed before launch")
    return run


def _profile_check(manifest, name):
    profile = manifest.get("verification_profile")
    if profile is None:
        raise ValueError("A draft check requires a pinned verifier profile on the selected worktree")
    validate_profile(profile)
    if name == ALL_DRAFT_CHECKS:
        checks = profile["checks"]
        return profile["sha256"], {
            "name": name,
            "profile_checks": checks,
            "diagnostic_bytes": max(check.get("diagnostic_bytes", DEFAULT_DIAGNOSTIC_BYTES) for check in checks),
            "diagnostic_source_bytes": max(check.get("diagnostic_source_bytes", 0) for check in checks),
        }
    check = next((item for item in profile["checks"] if item["name"] == name), None)
    if check is None:
        raise ValueError(f"The pinned verifier profile has no check named {name}")
    return profile["sha256"], check


def pin_profile_draft_check(manager, binding, check, *, check_base=False):
    with manager.coordinator.claim(wait_seconds=10):
        manifest = manager._events(binding["assignment"])[0]["body"]
        recovery = manifest.get("recovered_draft")
        if recovery is None:
            profile = manifest.get("verification_profile", {})
            if check is None:
                check = profile.get("writer_check")
                if check is None:
                    return None
            check_base = check_base or profile.get("writer_check_base", False)
        manager.check_worker_checkout(binding)
        base = binding["base"]
        if recovery is not None:
            if check is not None and check != recovery["check"]:
                raise ValueError("A recovered writer must use the original draft check")
            check, check_base = recovery["check"], True
            _, target_head = manager.target_branch(manifest["target"])
            manager._check_ancestry(manifest, recovery["review_base"], target_head)
        elif manager._ref(manifest["target"]) != base:
            raise ValueError("A new checked writer requires an assignment at the current target commit")
        digest, _ = _profile_check(manifest, check)
    return {"assignment": binding["assignment"], "base": base, "head": base, "check": check,
            "profile_sha256": digest, **({"check_base": True} if check_base else {})}


def pin_board_draft_checks(manager, selections):
    """Bind each operator-selected check to a fresh managed checkout."""
    return {assignment: pin_profile_draft_check(manager, manager.bind_worker(assignment), name)
            for assignment, name in selections.items()}


def pin_foreground_draft_checks(manager, selections):
    """Pin owner-selected checks before a fresh or continued writer is chosen."""
    pins = {}
    with manager.coordinator.claim(wait_seconds=10):
        for assignment, name in selections.items():
            current = manager.show(assignment)
            if current["state"] != "ready":
                raise ValueError("A foreground draft check requires an active managed worktree")
            recovery = current.get("recovered_draft")
            if recovery and name != recovery["check"]:
                raise ValueError("A recovered writer must use the original draft check")
            digest, _ = _profile_check(current, name)
            base = current["base"]
            pins[assignment] = {"assignment": assignment, "base": base, "head": base, "check": name,
                                "profile_sha256": digest, **({"check_base": True} if recovery else {})}
    return pins


def valid_profile_draft_pin(pin):
    return (isinstance(pin, dict) and pin.keys() - {"check_base"} == {"assignment", "base", "head", "check", "profile_sha256"}
            and pin.get("check_base", True) is True
            and ("check_base" not in pin or pin["base"] == pin["head"])
            and valid_draft_check_name(pin["check"])
            and all(isinstance(pin[key], str) and re.fullmatch(pattern, pin[key])
                    for key, pattern in (("assignment", r"[0-9a-f]{32}"), ("base", r"[0-9a-f]{40}|[0-9a-f]{64}"),
                                         ("head", r"[0-9a-f]{40}|[0-9a-f]{64}"),
                                         ("profile_sha256", r"[0-9a-f]{64}"))))


def continue_profile_draft_pin(pin, binding):
    if not (valid_profile_draft_pin(pin) or valid_failure_pin(pin)):
        return None
    if pin["assignment"] != binding["assignment"]:
        raise ValueError("The continued verifier belongs to a different worktree")
    return {
        "assignment": binding["assignment"], "base": binding["base"], "head": binding["checkpoint"]["head"],
        "check": pin["check"], "profile_sha256": pin["profile_sha256"],
    }


def select_continued_draft_check(manager, binding, check):
    """Pin an operator-selected check from the original assignment's profile."""
    with manager.coordinator.claim(wait_seconds=10):
        manager.check_worker_checkout(binding)
        manifest = manager._events(binding["assignment"])[0]["body"]
        digest, _ = _profile_check(manifest, check)
    return {"assignment": binding["assignment"], "base": binding["base"], "head": binding["checkpoint"]["head"],
            "check": check, "profile_sha256": digest}


def require_draft_verifier(db, journal, binding, pin):
    """Resolve a command from the enrolled profile or the exact failed check receipt."""
    if not valid_profile_draft_pin(pin):
        return require_failure_pin(db, journal, binding, pin)
    events = _verifier_events(db, journal, binding, pin)
    manifest = events[0]["body"]
    digest, check = _profile_check(manifest, pin["check"])
    head = binding.get("checkpoint", {}).get("head", binding["base"])
    if (binding["assignment"], manifest["base"], binding["base"], head, digest) != (
        pin["assignment"], pin["base"], pin["base"], pin["head"], pin["profile_sha256"],
    ):
        raise ValueError("The worktree or pinned verifier check changed before launch")
    if (recovery := manifest.get("recovered_draft")) and "checkpoint" not in binding and (
        pin.get("check_base") is not True or (pin["check"], pin["base"]) != (recovery["check"], recovery["draft_commit"])
    ):
        raise ValueError("A recovered writer requires the original saved draft check")
    return check
