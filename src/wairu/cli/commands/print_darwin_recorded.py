"""Launch or restore a recorded headless Darwin turn."""

import asyncio
import json
import sqlite3
import sys
from contextlib import ExitStack
from functools import partial

from wairu.sessions.darwin_headless import DarwinHeadlessLimits
from wairu.sessions.darwin_edit_gate import DarwinEditGate
from wairu.sessions.darwin_parent_spending import recover_retained_parent_usage
from wairu.sessions.darwin_pause import move_darwin_pause, settle_darwin_pause
from wairu.sessions.darwin_recording import DarwinRecording, snapshot_limits
from wairu.sessions.darwin_response import recover_unpublished_darwin_response
from wairu.sessions.darwin_terminal_verifier import local_verifier_pending, resume_local_verifier
from wairu.sessions.darwin_verifier_job import restore_verifier_job
from wairu.sessions.deferred_tools import without_worker_tool_schema_settings
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.journal import CoordinatorBusy, contract_digest
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.turn_pausing import DARWIN_PAUSE_FENCE, EXIT_HEADLESS_PAUSED, SHARED_DARWIN_PAUSE, pending_pause


def emit_darwin_pause(pause, output_format, stream):
    if stream is not None:
        stream.pause = pause
        stream.emit("darwin.paused", at=pause["pause_seq"], command_id=pause["command_id"])
    elif output_format == "json":
        print(json.dumps({"turn_id": pause["turn_id"], "state": "paused", "pause": pause}))
    else:
        print(f"Darwin turn paused at journal #{pause['pause_seq']}. Resume with wairu --resume-turn {pause['turn_id']}",
              file=sys.stderr)
    return EXIT_HEADLESS_PAUSED


async def resume_headless_darwin_pause(recording, stream):
    if recording.paused is None:
        return
    sequence = recording.paused["sequence"]
    retry_at = recording.retry_provider_at
    resumed = await move_darwin_pause(recording, resume=True)
    if resumed is None or resumed["state"] != "resumed" or resumed["pause_seq"] != sequence:
        raise ValueError("The recorded Darwin pause changed before continuation.")
    # Reloading the journal for the pause transition clears the validated retry cursor.
    recording.retry_provider_at = retry_at
    if stream is not None:
        stream.emit("darwin.resumed", at=resumed["resume_seq"], pause_seq=resumed["pause_seq"])


def run_recorded_darwin(
    recording, *, output_format, stream, trace_file, trace_context, trace_http, trace_http_bodies,
    policy, authority_fields, route_hint, retry_provider_at, keep_journal_open, options, verifier_supervision, provider_config=None,
    worker_trace=None, council_trace=None, question_policy=None, pause_policy=None, verify_after_edits=None,
    swarm_reader_assertion=None, findings_assertion=None, findings_repair_assertion=None,
):
    from wairu.cli.commands.print_cmd import _emit_headless, _run_headless, headless_council_capture, headless_worker_capture
    from wairu.repl.route_picker import RouteChoice
    from wairu.repl.startup_route import StartupRoute
    from wairu.sessions.approval_policy import build_approval_callback
    from wairu.sessions.darwin_findings import DARWIN_FINDINGS

    resume = recording is not None
    recording = recording or DarwinRecording.create()
    recorder = None
    exit_code = 1
    if stream is not None and resume:
        stream.turn_id = recording.writer.id

    def publish(saved):
        async def complete():
            await resume_headless_darwin_pause(recording, stream)
            return await recording.complete(saved)

        payload = asyncio.run(complete())
        if stream is not None:
            stream.replayed = True
        return _emit_headless(payload, output_format, stream)

    def start_trace():
        nonlocal recorder
        if recorder is None and trace_file is not None:
            recorder = TraceRecorder(
                trace_file, provider_attempts=True, trace_context=trace_context, trace_http=trace_http,
                trace_http_bodies=trace_http_bodies, agent_turn=True, darwin_timeline=True, turn_id=recording.writer.id,
            )

    def recover_verifier_completion():
        if recording.opening.get("verify_after_edits"):
            asyncio.run(DarwinEditGate(recording).close_from_pass())
        return recording.recover_completion()

    def tool_authority():
        scope = recording.opening.get("swarm_scope") if resume else options.get("darwin_swarm_scope")
        fields = authority_fields
        if scope and scope.get("worker_tool_schema"):
            fields = {**authority_fields, "plugins": without_worker_tool_schema_settings(authority_fields["plugins"])}
        return contract_digest(fields)

    def validate_resume_route():
        opening = recording.opening
        if opening["authority"] != tool_authority():
            raise ValueError("The recorded Darwin tool authority changed. Restore the original profile to resume.")
        mode, tools = policy
        if ((mode != "default" and mode != opening["policy"][0])
                or (tools is not None and tools != opening["policy"][1])):
            raise ValueError("Resume with the recorded Darwin tool approval policy.")
        saved_check = opening.get("verifier_arguments") or {}
        if any(saved_check.get(key) != value for key, value in (options.get("darwin_verifier") or {}).items()):
            raise ValueError("Resume with the recorded Darwin verifier.")
        route = FlyDarwinRoute.from_extra(opening)
        route.assert_selection(*route_hint, engine="darwin", research=False)
        if options.get("effort") is not None and options["effort"] != opening.get("effort"):
            raise ValueError("Resume with the recorded Darwin reasoning effort.")
        return route, saved_check

    with ExitStack() as ownership:
        try:
            ownership.enter_context(recording.writer.claim())
            ownership.enter_context(recording.writer.journal.retain_wal_sync(enabled=keep_journal_open))
            if resume:
                recording.load()
                if council_trace is not None and not recording.opening.get("private_council_scope"):
                    raise ValueError("--trace-council requires a recorded private Council grant")
                saved_tool_scope = recording.opening.get("headless_tool_scope")
                if options.get("tool_scope") is not None and options["tool_scope"] != saved_tool_scope:
                    raise ValueError("Resume with the originally recorded Darwin tool scope.")
                options["tool_scope"] = saved_tool_scope
                if swarm_reader_assertion is not None and swarm_reader_assertion != (
                    recording.opening.get("swarm_scope") or {}
                ).get("review_readers"):
                    raise ValueError("Resume with the originally recorded --swarm-readers.")
                findings = recording.opening.get(DARWIN_FINDINGS, {})
                if findings_assertion is not None and contract_digest(findings_assertion) != contract_digest(findings.get("manifest")):
                    raise ValueError("Resume with the originally recorded findings manifest.")
                if findings_repair_assertion is not None and findings_repair_assertion != findings.get("repairs"):
                    raise ValueError("Resume with the originally recorded findings correction limit.")
                if options.get("swarm_retry") is not None:
                    effect = recording.extra.get("darwin_effect") or {}
                    if (not recording.pending or effect.get("state") not in {"started", "unknown"}
                            or (effect.get("swarm") or {}).get("batch") != options["swarm_retry"][0]):
                        raise ValueError("Choose a batch pending in this recorded Darwin turn.")
                supplied_schema = options.pop("response_schema", None)
                if supplied_schema is not None and (recording.response_contract is None
                        or supplied_schema.digest != recording.response_contract.schema.digest):
                    raise ValueError("Resume with the originally recorded Darwin response schema.")
                if recording.completed is not None:
                    if stream is not None:
                        stream.replayed = True
                    return _emit_headless(recording.completed, output_format, stream)
                verified_route = None
                if recording.opening.get(SHARED_DARWIN_PAUSE) and (pause := pending_pause(recording.writer)):
                    if pause["state"] == "queued":
                        start_trace()
                        if paused := asyncio.run(settle_darwin_pause(recording, recorder)):
                            exit_code = emit_darwin_pause(paused, output_format, stream)
                            return exit_code
                    elif pause["state"] == "paused":
                        verified_route = validate_resume_route()
                        if retry_provider_at is not None:
                            recording.assert_can_resume(retry_provider_at)
                if retry_provider_at is None:
                    asyncio.run(restore_verifier_job(recording))
                    ready = recover_verifier_completion()
                else:
                    ready = recording.recover_completion()
                if ready is not None:
                    return publish(ready)
                opening = recording.opening
                recording.assert_can_resume(retry_provider_at)
                route, saved_check = verified_route or validate_resume_route()
                effort = opening.get("effort")
                saved_mode, saved_tools = opening["policy"]
                approval = build_approval_callback(saved_mode, saved_tools)
                if retry_provider_at is None and (extra := recording.synthesis_reply_checkpoint()) is not None:
                    asyncio.run(recording.checkpoint(session_id=recording.session_id, extra=extra))
                    if (ready := recording.recover_completion()) is not None:
                        exit_code = publish(ready)
                        return exit_code
                if retry_provider_at is None and local_verifier_pending(recording, allow_paused=True):
                    start_trace()
                    if recorder is not None:
                        from wairu.sessions.trace_catalog import index_capture

                        index_capture(recording.writer, recorder.path, recorder)
                    asyncio.run(_resume_headless_verifier(recording, options, provider_config, approval, stream, recorder))
                    if (ready := recording.recover_completion()) is not None:
                        exit_code = publish(ready)
                        return exit_code
                if retry_provider_at is None and (ready := asyncio.run(recover_unpublished_darwin_response(
                    recording, moderation=options.get("moderation"), allow_paused=True,
                ))) is not None:
                    exit_code = publish(ready)
                    return exit_code
                if (options.get("key_from_dotenv") is not None) != opening["isolated_key"]:
                    raise ValueError("Resume with the recorded Darwin credential loading mode.")
                asyncio.run(recover_retained_parent_usage(recording))
                options.update(
                    prompt=opening["prompt"], provider=route.provider, model=route.model, effort=effort,
                    attachments=opening["attachments"], request_guidance=opening["request_guidance"],
                    darwin_config=opening["darwin_config"], darwin_verifier=saved_check or None,
                    darwin_limits=DarwinHeadlessLimits.from_config(opening["darwin_config"]),
                    approval_callback=approval, permission_mode=saved_mode,
                    saved_route=StartupRoute(RouteChoice(route.provider, route.model, effort), route.scope,
                                             opening["listed_effort"]),
                    validate_config=route.verify_config,
                )
            snapshot_limits(options.get("darwin_config") or {})
            start_trace()
            if worker_trace is not None:
                grant = recording.opening.get("swarm_scope") if resume else options.get("darwin_swarm_scope")
                if grant is None:
                    raise ValueError("Worker tracing requires a recorded headless Darwin Swarm grant.")
                options["worker_capture"] = headless_worker_capture(trace_file, *worker_trace)
            if council_trace is not None:
                if resume and not recording.opening.get("private_council_scope"):
                    raise ValueError("Council tracing requires a recorded headless Darwin Council grant.")
                options["council_capture"] = headless_council_capture(trace_file, *council_trace)
            exit_code = asyncio.run(_run_headless(
                **options, output_format=output_format, stream=stream, engine="darwin", recorder=recorder,
                darwin_recording=recording,
                darwin_opening={
                    "policy": list(policy), "authority": tool_authority(), **verifier_supervision, **(pause_policy or {}),
                    **({"darwin_questions": question_policy} if question_policy is not None else {}),
                    **({"verify_after_edits": verify_after_edits} if verify_after_edits is not None else {}),
                },
            ))
            return exit_code
        except sqlite3.IntegrityError as exc:
            if str(exc) == DARWIN_PAUSE_FENCE and (paused := asyncio.run(settle_darwin_pause(recording, recorder))):
                exit_code = emit_darwin_pause(paused, output_format, stream)
                return exit_code
            raise
        except (ValueError, CoordinatorBusy) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            if stream is not None:
                stream.state, stream.detail = "darwin_recovery_refused", str(exc)
            return exit_code
        finally:
            if recorder is not None:
                recorder.close(exit_code)


async def _resume_headless_verifier(recording, options, provider_config, approval, stream, trace):
    from wairu.sessions.darwin_headless import _invoke_policy_approval
    from wairu.sessions.darwin_stream import build_darwin_tool_handler

    async def approve(tool, arguments):
        if not await _invoke_policy_approval(approval, tool, arguments):
            raise PermissionError(f"Tool '{tool.name}' denied by approval policy")

    def make_handler(tool):
        return build_darwin_tool_handler(
            tool, persona_allow=lambda: options.get("persona_tool_allow"), hooks=lambda: options.get("hooks"),
            moderation=lambda: options.get("moderation"), approval=approve,
            on_outcome=stream.tool_outcome if stream is not None else None,
        )

    await resume_headless_darwin_pause(recording, stream)
    await resume_local_verifier(
        recording, shell_config=(options.get("plugin_config") or {}).get("shell"), provider_config=provider_config,
        tool_policy=(options.get("grimoire_config") or {}).get("tool_policy"), hooks=options.get("hooks"),
        make_handler=make_handler, trace=trace,
        on_checkpoint=partial(stream.emit, "check.checkpoint_result") if stream is not None else None,
    )
