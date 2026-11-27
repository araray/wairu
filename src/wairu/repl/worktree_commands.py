"""Inspect and prepare managed worktree candidates from the owner terminal."""

import argparse
import shlex
from pathlib import Path

WORKTREE_OPTIONS = ("diff", "land", "list", "prepare", "rebase", "review", "show", "verification", "verify", "verify-profile")
WORKTREE_HELP = (
    "Review and integrate committed changes in a managed worktree\n"
    "/worktree [list] | show ID\n"
    "/worktree diff ID [--base SHA --head SHA] [--path PATH] [--operation N] [--page N]\n"
    "/worktree verify ID BASE HEAD [--timeout SECONDS] [--run-id ID] -- COMMAND [ARGS...]\n"
    "/worktree verify-profile ID BASE HEAD [--round-id ID]\n"
    "/worktree verification ID RUN\n"
    "/worktree review ID BASE HEAD approve|changes-requested [--verification N] [--council ID]\n"
    "  Repeat --verification or --check as needed. Optional --reviewer NAME and --council-seat SEAT.\n"
    "/worktree prepare ID REVIEW_SEQUENCE\n"
    "/worktree rebase ID [--apply DIGEST | --abort DIGEST]\n"
    "/worktree land ID REVIEW_SEQUENCE [--apply DIGEST | --abort DIGEST]"
)


def _options(terms, syntax, **flags):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for flag, settings in flags.items():
        parser.add_argument(f"--{flag.replace('_', '-')}", **settings)
    try:
        options, remaining = parser.parse_known_args(terms)
    except (argparse.ArgumentError, ValueError):
        raise ValueError(syntax) from None
    if remaining:
        raise ValueError(syntax)
    return options


def worktree_report(arguments, *, stop=None):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.worktrees import Worktrees

    action, *terms = shlex.split(arguments) or ["list"]
    action = action.casefold()
    manager = Worktrees(default_journal(), Path.cwd())
    if action == "list" and not terms:
        rows = manager.list()
        return "\n".join(f"{row['assignment']} · {row['state']} · {row['path']}" for row in rows) or "No managed worktrees."
    if action == "show" and len(terms) == 1:
        from wairu.sessions.tower import Tower
        from wairu.sessions.tower_landing import landing_progress
        from wairu.sessions.tower_rebase import pending_rebases

        assignment = terms[0]
        row = manager.show(assignment)
        tower = Tower(manager)
        return _show(row, landing_progress(tower, assignment=assignment).get(assignment),
                     pending_rebases(tower, assignment=assignment).get(assignment))
    if action == "verification" and len(terms) == 2:
        from wairu.sessions.session_redaction import redact_known_secrets

        report = manager.verification(*terms)
        lines = [_verifier(report)]
        for key in ("stdout", "stderr"):
            if output := report.get(key):
                lines.append(f"{key.upper()}\n{redact_known_secrets(output).rstrip()}")
        return "\n".join(lines)
    if action == "prepare" and len(terms) == 2 and terms[1].isascii() and terms[1].isdecimal():
        assignment, review = terms[0], int(terms[1])
        report = manager.prepare(assignment, review)
        manager.prepared_landing(assignment, review)
        from wairu.sessions.tower import Tower

        _, members = Tower(manager)._snapshot()
        command = "/tower" if assignment in members else "/worktree"
        return f"{_publication(report)}\nIntegrate · {command} land {assignment} {review}"
    if action == "land":
        return _land(manager, terms, stop=stop)
    if action == "rebase":
        from wairu.repl.tower import rebase_report
        from wairu.sessions.tower import Tower

        return rebase_report(Tower(manager), terms, stop, standalone=True)
    if action == "review":
        return _review(manager, terms)
    if action == "verify":
        return _verify(manager, terms)
    if action == "verify-profile":
        syntax = "Use /worktree verify-profile ID BASE HEAD [--round-id ID]."
        if len(terms) < 3:
            raise ValueError(syntax)
        options = _options(terms[3:], syntax, round_id={})
        return _round(manager.verify_profile(*terms[:3], options.round_id))
    raise ValueError("Use /help worktree for command arguments.")


def _land(manager, terms, *, stop):
    syntax = "Use /worktree land ID REVIEW_SEQUENCE [--apply DIGEST | --abort DIGEST]."
    if len(terms) not in (2, 4) or not terms[1].isascii() or not terms[1].isdecimal():
        raise ValueError(syntax)
    assignment, sequence, *action = terms
    if action and action[0] not in {"--apply", "--abort"}:
        raise ValueError(syntax)
    result = manager.land(assignment, int(sequence), action[1] if action else None,
                          abort=action[:1] == ["--abort"], stop=stop)
    return format_landing(result)


def format_landing(result):
    from wairu.sessions.tower_landing import integration_command

    standalone = result.get("scope") == "worktree"
    label = "Worktree" if standalone else "Tower"
    target = result["target"] if standalone else result["target"].removeprefix("refs/heads/")
    handoff = result.get("handoff")
    if result["state"] == "preview":
        lines = [f"{label} integration · {target}", f"Checkout {result['checkout']}", f"Base {result['base']}",
                 f"Reviewed commit {result['head']}", f"Changes {', '.join(result['paths'])}"]
        if handoff:
            source = handoff["source"]
            lines.extend((f"Worker {source['batch']}/{source['member']} · generation {source['generation']}",
                          f"Handoff {handoff['id']}",
                          *(f"Check {check['name']} · {check['state']} · #{check['seq']}" for check in handoff["checks"]),
                          f"Council recommends approval · /council show {handoff['council']['id']}",
                          "Apply to approve and integrate this exact commit."))
        else:
            lines.append(f"Review #{result['review']}")
        if result.get("publication_confirmed"):
            lines.insert(0, "Git published the reviewed commit. Finish recording the integration.")
        return "\n".join([*lines, "", integration_command(result, result["digest"])])
    if result["state"] == "aborted":
        if reason := result.get("reason"):
            return f"{label} integration released. Inspect the current target checkout.\n{reason}"
        return f"{label} integration aborted."
    evidence = f"Handoff {handoff['id']}" if handoff else f"Review #{result['review']}"
    subject = "worktree" if standalone else "assignment"
    return f"Integrated {result['head']} into {target}\n{evidence} · {subject} {result['assignment']}"


def land_worktree_diff(workspace, assignment, candidate, *, preview=None):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.tower import Tower
    from wairu.sessions.tower_landing import apply_landing, describe_landing_preview, landing_progress, preview_landing
    from wairu.sessions.tower_reviewed_landing import HANDOFF_REVIEW
    from wairu.sessions.worktrees import Worktrees

    manager = Worktrees(default_journal(), workspace)
    tower = Tower(manager)
    if preview is not None:
        return apply_landing(tower, assignment, preview["review"], preview["digest"],
                             standalone=preview.get("scope") == "worktree")
    pending = landing_progress(tower, assignment=assignment).get(assignment, {})
    if pending.get("state") == "pending" and "artifact" not in pending and (pending["base"], pending["head"]) == candidate:
        review = pending["review"]
        standalone = pending.get("scope") == "worktree"
    else:
        _, members = tower._snapshot()
        standalone = assignment not in members
        assignment_state = manager.show(assignment)
        reviews = assignment_state["reviews"]
        latest = reviews[-1] if reviews else None
        approved = latest and latest["decision"] == "approve" and (latest["base"], latest["head"]) == candidate
        if approved and (standalone or any(row["review_seq"] == latest["seq"] for row in assignment_state["prepared"])):
            review = latest["seq"]
        elif not standalone:
            review = HANDOFF_REVIEW
        else:
            raise ValueError("Approve the displayed commit pair with /worktree review before integrating it.")
    plan, digest = preview_landing(tower, assignment, review, standalone=standalone)
    if (plan["base"], plan["head"]) != candidate:
        raise ValueError("The integration candidate changed. Reopen /worktree diff to review it.")
    return describe_landing_preview(tower, plan, digest)


def _review(manager, terms):
    syntax = "Use /worktree review ID BASE HEAD approve|changes-requested [--verification N] [--council ID]."
    if len(terms) < 4:
        raise ValueError(syntax)
    options = _options(terms[4:], syntax, reviewer={"default": "owner"}, check={"action": "append", "default": []},
                       verification={"action": "append", "type": int, "default": []}, council={}, council_seat={})
    assignment, base, head, decision = terms[:4]
    result = manager.review(assignment, base, head, options.reviewer, decision, options.check,
                            tuple(options.verification), options.council, options.council_seat)
    lines = [f"Review #{result['seq']} · {result['decision']} · {result['reviewer']}", f"Base {base}", f"Head {head}"]
    if decision == "approve":
        lines.append(f"Prepare · /worktree prepare {assignment} {result['seq']}")
    return "\n".join(lines)


def _verify(manager, terms):
    syntax = "Use /worktree verify ID BASE HEAD [--timeout SECONDS] [--run-id ID] -- COMMAND [ARGS...]."
    separator = terms.index("--") if "--" in terms else -1
    if separator < 3 or separator == len(terms) - 1:
        raise ValueError(syntax)
    options = _options(terms[3:separator], syntax, timeout={"type": int, "default": 120}, run_id={})
    result = manager.verify(*terms[:3], terms[separator + 1:], options.timeout, options.run_id)
    return f"{_verifier(result)}\nOutput · /worktree verification {terms[0]} {result['run']}"


def _verifier(report):
    number = f" #{report['seq']}" if "seq" in report else ""
    return f"Verification{number} · {report['state']} · run {report['run']}"


def _round(report):
    lines = [f"Verifier round {report['round']} · {report['state']}"]
    lines.extend(f"{check['name']} · {check['state']}" + (f" · #{check['seq']}" if check.get("seq") else "")
                 for check in report["checks"])
    return "\n".join(lines)


def _publication(report):
    return (f"Prepared review #{report['review_seq']} · {report['branch']}\n"
            f"Target {report['target']}\nBase {report['base']}\nHead {report['head']}")


def _show(row, landing, rebase):
    assignment, base, head = row["assignment"], row["target_head"], row["head"]
    dirty = " · uncommitted changes" if row["dirty"] else ""
    lines = [f"Worktree {assignment} · {row['state']}{dirty}", f"Checkout {row['path']}",
             f"Owned paths {', '.join(row['owned_paths'])}", f"Target {row['target']}",
             f"Base {base or 'unavailable'}", f"Head {head or 'unavailable'}"]
    if row["state"] == "ready" and not row["dirty"] and base and head and base != head:
        lines.append(f"Diff · /worktree diff {assignment} --base {base} --head {head}")
    if row.get("verification_profile"):
        lines.append("Required checks · " + ", ".join(check["name"] for check in row["verification_profile"]["checks"]))
    elif row.get("require_verification"):
        lines.append("Requires passing verification")
    if row.get("reviewer_profile"):
        lines.append("Requires the pinned council review")
    pair = (base, head)
    for run in [r for r in row.get("verifications", ()) if (r["base"], r["head"]) == pair][-8:]:
        lines.append(_verifier(run))
    if row["reviews"]:
        latest = row["reviews"][-1]
        previous = " · prior candidate" if (latest["base"], latest["head"]) != pair else ""
        lines.append(f"Latest review #{latest['seq']} · {latest['decision']} · {latest['reviewer']}{previous}")
    if row["prepared"]:
        latest = row["prepared"][-1]
        lines.append(f"Saved publication · {latest['branch']} · review #{latest['review_seq']}")
    if landing:
        from wairu.sessions.tower_landing import integration_command

        lines.append(f"Integration · {landing['state']} · {landing['head']}")
        if landing["state"] == "pending":
            lines.append(integration_command(landing, landing["digest"]))
    if rebase:
        from wairu.sessions.tower_rebase import rebase_command

        lines.append(f"Rebase pending · {rebase_command(rebase)}")
    return "\n".join(lines)
