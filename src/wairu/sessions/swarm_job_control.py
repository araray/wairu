"""Admit an approved parent instruction to one background reviewer inbox."""

from __future__ import annotations

import re

from wairu.sessions.coding_pool import checked_destination
from wairu.sessions.process_jobs import STEER_SWARM, JobError, recorded_job_id
from wairu.sessions.swarm_inbox import (
    _operator_target,
    _scope,
    _store_operator_message,
    validate_message_text,
)
from wairu.sessions.swarm_job_launch import effective_review_budget
from wairu.sessions.swarm_routes import MemberRoute, manifest_routes, read_member_route
from wairu.sessions.swarm_submissions import operator_manifest, operator_parent


def _arguments(args):
    if (not isinstance(args, dict) or args.keys() != {"job_id", "member", "generation", "instruction"}
            or not isinstance(args["job_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", args["job_id"])
            or type(args["member"]) is not int or not 1 <= args["member"] <= 128
            or type(args["generation"]) is not int or args["generation"] < 1):
        raise JobError("Use an owned background review job and the member and generation from wait_swarm")
    validate_message_text(args["instruction"])
    return args


def steering_operation(turn, step, wire):
    return "parent:" + recorded_job_id(turn, step, wire)


def read_steering_review(turn, step, call, review):
    if (not turn.interactive or not turn.step_scoped or turn.planning or call["name"] != STEER_SWARM
            or not isinstance(review, dict) or review.keys() != {"batch_id", "batch_sha256", "route", "budget"}
            or not isinstance(review["batch_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", review["batch_id"])
            or not isinstance(review["batch_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", review["batch_sha256"])
            or (review["budget"] is not None and (not isinstance(review["budget"], str) or not review["budget"]))):
        raise JobError("Invalid recorded reviewer instruction approval")
    args = _arguments(call["arguments"])
    route = read_member_route(review["route"])
    if not isinstance(route, MemberRoute) or not route.destination_revision:
        raise JobError("A reviewer instruction requires the original configured destination")
    if (budget := effective_review_budget(turn)) is not None and budget != review["budget"]:
        raise JobError("Steer the reviewer under its original spending budget")
    operation = steering_operation(turn.id, step, call["id"])
    return args, route, operation


def _target(journal, jobs, args):
    binding = jobs.swarm_review(args["job_id"])
    batch = binding["batch"]
    opening = operator_manifest(journal, jobs.workspace, batch)
    marker = opening["operator_submission"] if opening is not None else {}
    if marker.get("version") != 3 or marker["sha256"] != binding["sha256"]:
        raise JobError("Steering from chat requires a background job with an approved configured destination")
    routes = manifest_routes(opening)
    if args["member"] > len(routes):
        raise JobError("The member is outside this background review roster")
    route = routes[args["member"] - 1]
    return {"batch_id": batch, "batch_sha256": binding["sha256"], "budget": opening.get("budget_id"),
            "route": {**route.record(), "destination_revision": marker["destinations"][route.grant]}}


def _require_destination(client, route):
    if checked_destination(client, route.target) != route.destination_revision:
        raise JobError("The approved reviewer destination changed")


def prepare_steering(turn, step, call, jobs, client):
    request = turn.requests.get(turn.call_key(step, call["id"]))
    if request is not None:
        review = request.get("swarm_message")
        read_steering_review(turn, step, call, review)
        return review
    args = _arguments(call["arguments"])
    review = _target(turn.journal, jobs, args)
    _, route, _ = read_steering_review(turn, step, call, review)
    _require_destination(client, route)
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        batch, parent = review["batch_id"], operator_parent(jobs.workspace)
        admission = _scope(db, jobs.workspace, parent, batch)
        _operator_target(db, turn.journal, batch, args["member"], args["generation"], admission)
    return review


def steering_preview(args, review):
    return {**args, "batch_id": review["batch_id"], "model": review["route"]["grant"],
            "workspace_budget": review["budget"]}


def send_approved_steering(turn, step, call, review, jobs, client):
    args, route, operation = read_steering_review(turn, step, call, review)
    if _target(turn.journal, jobs, args) != review:
        raise JobError("The reviewer differs from the approved instruction target")
    batch, parent = review["batch_id"], operator_parent(jobs.workspace)
    with turn.journal.transaction(write=True) as db:
        admission = _scope(db, jobs.workspace, parent, batch)
        sequence = _store_operator_message(
            db, turn.journal, batch, args["member"], args["generation"], operation, args["instruction"], admission,
            before_insert=lambda: _require_destination(client, route),
        )
    return {"job_id": args["job_id"], "batch_id": batch, "member": args["member"],
            "generation": args["generation"], "message_id": operation, "sequence": sequence}


def valid_steering_receipt(payload, args, review, operation):
    return (
        isinstance(payload, dict) and payload.keys() == {"job_id", "batch_id", "member", "generation", "message_id", "sequence"}
        and isinstance(args, dict) and all(payload[key] == args.get(key) for key in ("job_id", "member", "generation"))
        and type(payload["member"]) is int and type(payload["generation"]) is int
        and isinstance(review, dict) and payload["batch_id"] == review.get("batch_id") and payload["message_id"] == operation
        and type(payload["sequence"]) is int and payload["sequence"] > 0
    )
