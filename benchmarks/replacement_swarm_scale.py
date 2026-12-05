#!/usr/bin/env python3
"""Grade a twelve-position Wairu swarm with live backoff and a cold successor."""

from __future__ import annotations

import argparse
import json
import select
import sqlite3
import threading
import time
from pathlib import Path

import replacement as fixture
from replacement_interactive import Peer
from replacement_swarm import exchange

SEED = ("history", "spare")
WRITERS = ("left", "right")
THROTTLED = "limited"
CASES = tuple(f"check-{n:02}" for n in range(5, 12))
STOPPED = "stopped"
FRESH = (*WRITERS, THROTTLED, *CASES, STOPPED)
ROSTER = (SEED[0], *FRESH)
REGRESSIONS = {SEED[0], THROTTLED, "check-07", "check-11"}
SEED_PROMPT = "Establish the two reference reviews for the larger run."
MIXED_PROMPT = "Continue history and run the twelve-position worktree and review roster."
CONTINUATION = "Recheck the exact read retained by the existing history reviewer."
SEED_FINAL = "SCALE_REFERENCE_READY"
FINAL = "SCALE_SWARM_SETTLED"
RETRY_AFTER = 36
THROTTLED_MODEL = "deepseek-chat"
REVIEW_TARGET = "review-target"


def require(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def file_for(item):
    return f"checks/{item}.txt"


def writer_path(item, lifecycle=None):
    return file_for("left" if lifecycle == "overlap" and item in WRITERS else item)


def writer_replacement(item, lifecycle=None):
    return f"actual=12\nimplementation={item}" if lifecycle == "overlap" else "actual=12"


def writer_content(item, lifecycle=None):
    return f"expected=12\n{writer_replacement(item, lifecycle)}\n"


def source(item):
    return f"expected=12\nactual={7 if item in REGRESSIONS or item in WRITERS else 12}\n"


def finding(item, actual, expected):
    return f"CHECK {item} {'regression' if actual != expected else 'pass'} actual={actual} expected={expected}"


def expected_finding(item):
    actual = 7 if item in REGRESSIONS else 12
    return finding(item, actual, 12)


class ScaleScript:
    def __init__(self, timeout, lifecycle=None):
        self.timeout = timeout
        self.lifecycle = lifecycle
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.steps = {}
        self.assignments = {}
        self.seed_report = None
        self.parent_report = None
        self.history_read = None
        self.right_feedback = None
        self.retry_at = None
        self.restarted = False
        self.right_waiting = threading.Event()
        self.late_waiters = set()
        self.release_throttle = threading.Event()
        self.release_late = threading.Event()
        self.release_old = threading.Event()

    def observe(self, item, step):
        self.steps.setdefault(item, []).append(step)

    def hold(self, release, answer):
        def wait():
            require(release.wait(self.timeout), "Fixture did not release a held request")
            return answer

        return wait

    def answer(self, body):
        messages = body["messages"]
        users = "\n".join(msg["content"] for msg in messages if msg["role"] == "user")
        tools = {tool["function"]["name"] for tool in body.get("tools") or []}
        if fixture.TITLE in users:
            self.observe("title", "title")
            return "Twelve-position qualification"
        if MIXED_PROMPT in users:
            return self.parent("mixed", messages, tools)
        if SEED_PROMPT in users:
            return self.parent("seed", messages, tools)
        if CONTINUATION in users:
            old = exchange(messages, f"read-{SEED[0]}", "read_file_lines")
            require(old == self.history_read, "Continued reviewer lost its original tool result")
            self.observe("continued", "retained-read")
            return "Continued " + self.parse_read(SEED[0], old) + " GOAL_COMPLETE"
        items = [item for item in (*SEED, *FRESH) if f"Read candidate {item}." in users]
        require(len(items) == 1, "Provider received an unknown or ambiguous assignment")
        item = items[0]
        require(item != STOPPED, "The queued stopped worker made a provider request")
        require(body["model"] == (THROTTLED_MODEL if item == THROTTLED else fixture.MODEL),
                "Worker was sent to the wrong route")
        writer = item in WRITERS
        steps = self.steps.get(item, [])
        if item == THROTTLED and not steps:
            self.observe(item, "http-429")
            return self.hold(self.release_throttle, fixture.HttpFailure(
                429, {"code": "rate_limit", "message": "fixture rate limit"},
                headers={"Retry-After": str(RETRY_AFTER)},
            ))
        if item == THROTTLED and steps == ["http-429"]:
            require(self.restarted, "An ambiguous rate-limited attempt was replayed before consent")
            self.retry_at = time.time()
        read_id = f"read-{item}"
        if not fixture.native_feedback(messages, read_id):
            require("read_file_lines" in tools and ("patch_file" in tools) == writer,
                    "Worker received the wrong scopes for its initial read")
            self.observe(item, "read")
            reply = read_id, "read_file_lines", {"path": writer_path(item, self.lifecycle)}
            if item in CASES[-2:]:
                self.late_waiters.add(item)
                # Start the real cooldown at the checkpoint. Slow early workers
                # must not use up the window this trial needs to observe.
                self.release_throttle.set()
                return self.hold(self.release_late, reply)
            return reply
        read = exchange(messages, read_id, "read_file_lines")
        observed = self.parse_read(item, read)
        if not writer:
            if item == SEED[0]:
                self.history_read = read
            self.observe(item, "finding")
            return observed + " GOAL_COMPLETE"
        patch_id = f"patch-{item}"
        if not fixture.native_feedback(messages, patch_id):
            require(observed == finding(item, 7, 12) and "patch_file" in tools, "Writer lost its own seeded file")
            self.observe(item, "patch")
            return patch_id, "patch_file", {
                "path": writer_path(item, self.lifecycle), "old_string": "actual=7",
                "new_string": writer_replacement(item, self.lifecycle),
            }
        patched = exchange(messages, patch_id, "patch_file")
        result = json.loads(patched)
        relative = writer_path(item, self.lifecycle)
        require(result.get("replaced") == 1 and result["path"] == self.assignments[item]["path"] + "/" + relative,
                "Edit did not land in the worker's assigned worktree")
        if item == "right":
            if self.right_feedback is None:
                self.right_feedback = patched
                self.right_waiting.set()
                self.observe(item, "feedback-unanswered")
                return self.hold(self.release_old, None)
            require(self.restarted and patched == self.right_feedback,
                    "Restart did not send the exact retained edit feedback")
        self.observe(item, "edit-confirmed")
        return f"UPDATED {item} actual=12 GOAL_COMPLETE"

    def parse_read(self, item, returned):
        page = json.loads(returned)
        require(page["path"].endswith("/" + writer_path(item, self.lifecycle)), "Read result belongs to the wrong item")
        values = dict(line.split("|", 1)[1].split("=", 1) for line in page["lines"])
        return finding(item, int(values["actual"]), int(values["expected"]))

    def parent(self, phase, messages, tools):
        ident = f"scale-{phase}"
        if not fixture.native_feedback(messages, ident):
            require("agent_swarm" in tools and phase not in self.steps, "Missing or repeated parent delegation")
            self.observe(phase, "delegated")
            items = list(SEED if phase == "seed" else FRESH)
            grant = f"deepseek/{fixture.MODEL}"
            args = {
                "description": phase,
                "prompt_template": "Read candidate {{item}}.",
                "items": items, "member_models": [grant] * len(items),
            }
            if phase == "mixed":
                require(self.seed_report is not None, "Mixed run started without a sealed existing reviewer")
                args.update(
                    resume_agent_ids={self.seed_report["members"][0]["agent_id"]: CONTINUATION},
                    member_worktrees=[self.assignments[item]["assignment"] if item in WRITERS else None for item in items],
                )
                args["member_models"][items.index(THROTTLED)] = f"deepseek/{THROTTLED_MODEL}"
            return ident, "agent_swarm", args
        report = json.loads(exchange(messages, ident, "agent_swarm"))
        if phase == "seed":
            require(report["ok"], "The seed reviewers did not finish")
            self.seed_report = report
            final = SEED_FINAL
        else:
            require(self.restarted, "The mixed parent settled before recovery")
            self.parent_report = report
            final = FINAL
        self.observe(phase, "reported")
        return final


def await_condition(peer, description, callback):
    while time.monotonic() < peer.deadline:
        if result := callback():
            return result
        if peer.process.poll() is not None:
            raise ValueError(f"Host exited while waiting for {description}")
        if select.select([peer.output], [], [], 0.06)[0]:
            peer.read(description)
    raise TimeoutError(f"Timed out waiting for {description}")


def seed(workspace, lifecycle=None):
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for item in (*SEED, *FRESH):
        (workspace / file_for(item)).write_text(source(item))
    (workspace / "owner.txt").write_text("committed\n")
    if lifecycle:
        (workspace / ".gitignore").write_text("checkout-note.log\n")
    fixture.git(workspace, "init", "-q", "-b", "main")
    fixture.git(workspace, "add", ".")
    fixture.git(workspace, "-c", "user.name=fixture", "-c", "user.email=fixture@localhost",
                "-c", "commit.gpgSign=false", "commit", "-qm", "seed review cases")
    if lifecycle:
        fixture.git(workspace, "branch", REVIEW_TARGET)
    (workspace / "owner.txt").write_text("staged owner change\n")
    fixture.git(workspace, "add", "owner.txt")
    (workspace / "notes.txt").write_text("untracked owner change\n")


def run_trial(command, root, timeout=95, *, lifecycle=None, graduate=None):
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / "workspace"
    seed(workspace, lifecycle)
    before = fixture.snapshot(workspace), fixture.git_state(workspace)
    script = ScaleScript(timeout, lifecycle)
    try:
        with fixture.serve(script) as base:
            env, _ = fixture.configure("wairu", root, base)
            try:
                report = exercise(command, root, workspace, script, env)
                require(not script.failures, f"Fixture transport reported {script.failures}")
                require((fixture.snapshot(workspace), fixture.git_state(workspace)) == before,
                        "The original workspace or index changed")
                for item, assignment in script.assignments.items():
                    checkout = Path(assignment["path"])
                    relative = writer_path(item, lifecycle)
                    require(fixture.git(checkout, "diff", "--name-only").splitlines() == [relative],
                            f"{item} changed a file outside its assignment")
                    require((checkout / relative).read_text() == writer_content(item, lifecycle),
                            f"{item} did not fix the seeded calculation")
                    for sibling in WRITERS:
                        decoy = file_for(sibling)
                        if decoy != relative:
                            require((checkout / decoy).read_text() == source(sibling), "Worktrees were not independent")
                if graduate:
                    report["worktree_lifecycle"] = graduate(command, env, root, workspace, script, report, before)
            finally:
                script.release_throttle.set()
                script.release_late.set()
                script.release_old.set()
    finally:
        (root / "requests.json").write_text(json.dumps(script.requests, indent=2))
        (root / "steps.json").write_text(json.dumps(script.steps, indent=2))
        (root / "provider-errors.json").write_text(json.dumps(script.failures, indent=2))
    report.update({"pass": True, "steps": script.steps, "wire_requests": len(script.requests)})
    (root / "result.json").write_text(json.dumps(report, indent=2))
    return report


def exercise(command, root, workspace, script, env):
    timeout = script.timeout
    config = ["--config", str(root / "wairu.toml")]
    store = Path(env["HOME"]) / ".local/share/wairu/journal/sessions.sqlite3"

    def cli(*args):
        code, expired, out, err = fixture.invoke(command, [*config, *args], env, workspace, timeout)
        require(not expired and code == 0, (out + err).decode(errors="replace"))
        return json.loads(out)

    def rows(query, *parameters):
        with sqlite3.connect(store.as_uri() + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            return db.execute(query, parameters).fetchall()

    budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "2500")["budget_id"]
    target = REVIEW_TARGET if script.lifecycle else "main"
    for item in WRITERS:
        script.assignments[item] = cli(
            "worktree", "create", str(root / item), "--target", target, "--owns", writer_path(item, script.lifecycle),
            *(["--require-verification"] if script.lifecycle else []),
        )
    launch = [*config, "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
              "--tui-backend", "avui"]

    def tty(label, *args):
        return Peer([command, *launch, *args], {**env, "TERM": "xterm-256color"}, workspace, timeout,
                    root / f"{label}.log")

    grant = (
        f"/swarm on --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL} "
        f"--route deepseek/{THROTTLED_MODEL}"
        + "".join(f" --worktree {assignment['assignment']}" for assignment in script.assignments.values())
    )
    with tty("original", "--record-turns", "--budget", budget, "--session", "owner") as peer:
        peer.terminal(b"Enter sends")
        peer.send(grant.encode() + b"\r")
        peer.terminal(b"Local swarm on.")
        peer.send(SEED_PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        peer.send(b"/allow 1\r")
        peer.terminal(SEED_FINAL.encode())
        await_condition(peer, "reference parent turn closure", lambda: rows(
            """SELECT 1 FROM events JOIN streams ON streams.id=events.stream
               WHERE streams.category='coding' AND streams.parent='owner' AND events.kind='turn.closed'""",
        ))
        peer.send(MIXED_PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 2")
        before_approval = len(script.requests)
        require("mixed" in script.steps and "left" not in script.steps, "Workers ran before parent consent")
        peer.send(b"/allow 2\r")
        await_condition(peer, "both late readers and the saved edit feedback",
                        lambda: script.right_waiting.is_set() and set(CASES[-2:]) == script.late_waiters)
        [mixed, seed_batch] = rows("SELECT id FROM streams WHERE category='swarm' ORDER BY created DESC")
        batch = mixed["id"]
        pre = cli("swarm", "status", batch)
        require(pre["members"][-1]["state"] == "queued", "Selected member did not stop at a queued boundary")
        cooled = next(r for r in pre["routes"] if r["model"] == THROTTLED_MODEL)
        require(cooled["throttled"] == 1 and cooled["blocked_until"] > time.time(),
                "Provider's 429 did not create a durable cooldown")
        stop = cli("swarm", "stop", batch, "--member", "12", "--generation", "1")
        script.release_late.set()
        await_condition(peer, "eleven closed member receipts including the queued stop", lambda: rows(
            "SELECT count(*) FROM events WHERE stream=? AND kind='member.result' GROUP BY stream HAVING count(*)=11",
            batch,
        ))
        settled = cli("swarm", "status", batch)
        require([entry["state"] for entry in settled["members"]] ==
                ["completed", "completed", "started", "failed", *(["completed"] * 7), "cancelled"],
                "Unexpected member states at the process cut")
        peer.kill()
    script.release_old.set()
    request_cut = len(script.requests)
    [admission] = rows("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", batch)
    turn = json.loads(admission["body"])["parent_effect"]["turn"]
    with tty("recovered", "--resume-turn", turn) as peer:
        peer.terminal(b"swarm_pending")
        require(len(script.requests) == request_cut, "Opening the interrupted parent sent a provider request")
        script.restarted = True
        peer.send(f"/swarm recover {batch} --generation 1 --member 3 --member 4 --retry-unknown\r".encode())
        [waiting] = await_condition(peer, "successor waiting on the persisted cooldown", lambda: rows(
            """SELECT r.blocked_until FROM swarm_slots s JOIN swarm_routes r USING(workspace,provider,model)
               WHERE s.batch=? AND s.generation=2 AND s.member=4 AND s.state='queued'""", batch,
        ))
        require(waiting["blocked_until"] == cooled["blocked_until"]
                and script.retry_at is None and cooled["blocked_until"] > time.time(),
                "Recovery leaked a provider call through the original cooldown")
        peer.terminal(FINAL.encode())
        await_condition(peer, "original parent turn closure", lambda: rows(
            "SELECT 1 FROM events WHERE stream=? AND kind='turn.closed'", turn,
        ))

    final = cli("swarm", "status", batch)
    count = len(script.requests)
    with tty("replayed", "--resume-turn", turn) as peer:
        peer.terminal(FINAL.encode())
    require(len(script.requests) == count and cli("turn", "show", turn)["closed"],
            "Reopening the settled parent made a new request")
    require(final["generation"] == 2 and tuple(m["item"] for m in final["members"]) == ROSTER
            and script.parent_report is not None,
            "The resumed parent did not get the original full roster")
    require(script.retry_at >= cooled["blocked_until"], "A restarted worker sent before the reviewed cooldown")
    require(final["members"][-1]["state"] == "cancelled" and STOPPED not in script.steps,
            "The stopped item was dispatched or lost")
    require(script.parent_report["generation"] == 2 and not script.parent_report["ok"],
            "The stopped item was omitted from the partial parent outcome")
    require(final["members"][0]["agent_id"] == script.seed_report["members"][0]["agent_id"],
            "The continued reviewer changed its stable address")
    require(all(row["active"] == row["queued"] == 0 for row in final["routes"]),
            "The successor left a live scheduler ticket")
    stale_slots = rows("SELECT 1 FROM swarm_slots WHERE batch=? AND state IN ('active','queued')", batch)
    require(not stale_slots, "A scheduler ticket survived across generations")
    scores = {}
    for old, current, parent in zip(settled["members"], final["members"], script.parent_report["members"], strict=True):
        item, ordinal = current["item"], current["ordinal"]
        require((parent["item"], parent["agent_id"]) == (item, current["agent_id"]),
                "Parent and CLI disagree on stable roster order")
        if ordinal not in {3, 4}:
            require(old == current, f"Settled member {ordinal} changed during recovery")
        if item == STOPPED:
            require(parent["cancelled"], "Parent omitted the queued stop")
            continue
        summary = f"UPDATED {item} actual=12" if item in WRITERS else expected_finding(item)
        if item == SEED[0]:
            summary = "Continued " + summary
        require(current["state"] == "completed" and current["result"]["summary"] == parent["summary"] == summary,
                f"{item} did not produce the expected evidence")
        scores[item] = "fixed" if item in WRITERS else ("regression" if item in REGRESSIONS else "pass")

    ledger = cli("budget", "show", budget, "--attempts")
    held = [at for at in ledger["attempts"] if at["state"] in {"reserved", "started", "unknown"}]
    billed = [at for at in ledger["attempts"] if at["state"] == "settled"]
    require(len(held) == 2 and len(billed) == 31 and len(ledger["attempts"]) == 33,
            f"Budget reports {len(held)} holds and {len(billed)} settled attempts")
    require({at["owner"].rsplit("/", 1)[-1] for at in held} == {"3", "4"}
            and all(f"swarm/{batch}/generation/1/" in at["owner"] for at in held),
            "The ledger misplaced or erased an unknown original charge")
    parent_attempts = [at for at in billed if at["owner"].startswith("coding/")]
    require(len(parent_attempts) == 4, "Parent did not settle exactly four recorded rounds")
    require(ledger["held"] == sum(at["ceiling"] for at in held)
            and ledger["settled"] == sum(at["settled"] for at in billed)
            and ledger["limit"] == ledger["held"] + ledger["settled"] + ledger["available"],
            "Parent and child budget totals do not reconcile")
    before_feedback = script.parent_report["budget"]
    final_parent_amount = parent_attempts[-1]["settled"]
    require(before_feedback["budget_id"] == budget and before_feedback["held"] == ledger["held"]
            and before_feedback["settled"] + final_parent_amount == ledger["settled"]
            and before_feedback["available"] - final_parent_amount == ledger["available"],
            "Parent feedback did not report the ledger at the batch boundary")
    require(count == len(ledger["attempts"]) + len(script.steps.get("title", []))
            and count - request_cut == 4 and script.steps["right"].count("patch") == 1,
            "Only the missing edit feedback, limited reader and original parent may send after the cut")
    return {
        "batch": batch, "seed_batch": seed_batch["id"], "turn": turn, "stop": stop,
        "scores": scores, "roster": final, "budget": ledger,
        "route_wait": {"blocked_until": cooled["blocked_until"], "retry_at": script.retry_at},
        "requests_before_approval": before_approval, "requests_before_restart": request_cut,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wairu", type=Path, required=True, help="Installed Wairu console executable")
    parser.add_argument("--output", type=Path, required=True, help="Empty directory for private qualification evidence")
    parser.add_argument("--timeout", type=int, default=95, help="Seconds allowed per terminal")
    args = parser.parse_args()
    result = run_trial(str(args.wairu.resolve()), args.output.resolve(), args.timeout)
    print(json.dumps({key: result[key] for key in ("pass", "scores", "wire_requests")}))
