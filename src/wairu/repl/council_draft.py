"""Prepare a council brief before the operator reviews its roster in AVUI."""

import argparse
import shlex
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from wairu.plugins.workspace import open_canonical_directory
from wairu.sessions.council_decision import validate_council_rounds
from wairu.sessions.worktree_advice import WORKTREE_REVIEW_OPTIONS, WORKTREE_REVIEW_QUESTION
from wairu.workspace_instructions import read_regular_prefix

_MAX_BRIEF_BYTES = 24 * 1024
_USAGE = ('Use /council ask QUESTION or /council ask --question TEXT [--option TEXT ...] '
          '[--preset NAME | --roster-from ID|latest | --max-rounds N] [--review-between-rounds] '
          '[--cite SEAT=PATH:FIRST-LAST ...] [--require-citations] '
          '[--swarm-evidence BATCH [--member N[@GENERATION] ...] | --finding BATCH:N@GENERATION[#RECEIPT] ...] '
          '[--swarm-passages-only] [--budget ID]. '
          'To choose findings before writing the question, use /council ask --finding BATCH:MEMBER@GENERATION. '
          'For committed work, use /council ask --worktree ID [--verification SEQ]. '
          'For a checked writer, use /council ask --swarm-draft BATCH/MEMBER@GENERATION[#RESULT] '
          '[--repair-only] [--draft-path PATH ...].')

DRAFT_OPTIONS = {
    "--question": (1, False, "Set the decision question"),
    "--question-file": (1, False, "Read a local UTF-8 brief"),
    "--option": (1, True, "Add one alternative"),
    "--preset": (1, False, "Choose a saved council roster"),
    "--roster-from": (1, False, "Reuse the roster of a closed council"),
    "--max-rounds": (1, False, "Set the round limit of a custom roster"),
    "--review-between-rounds": (0, False, "Pause for the owner after each nonfinal round"),
    "--swarm-evidence": (1, False, "Select completed findings from a saved swarm"),
    "--member": (1, True, "Choose a worker or a saved generation in the selected swarm"),
    "--finding": (1, True, "Select a saved finding as BATCH:MEMBER@GENERATION[#RECEIPT]"),
    "--swarm-passages-only": (0, False, "Use checked Swarm excerpts and withhold full reports"),
    "--swarm-draft": (1, False, "Review a checked writer as BATCH/MEMBER@GENERATION[#RESULT]"),
    "--repair-only": (0, False, "Review changes since the failed draft check"),
    "--draft-path": (1, True, "Include an exact changed file in the checked draft review"),
    "--worktree": (1, False, "Choose a committed managed worktree"),
    "--base": (1, False, "Target commit shown in the worktree diff"),
    "--head": (1, False, "Candidate commit shown in the worktree diff"),
    "--verification": (1, True, "Include a verifier result sequence for the selected worktree"),
    "--budget": (1, False, "Use a shared workspace budget"),
    "--cite": (1, True, "Grant SEAT=PATH:FIRST-LAST from Git HEAD"),
    "--require-citations": (0, False, "Require a verified rationale citation for each vote"),
}


@dataclass(frozen=True)
class CouncilDraft:
    question: str
    options: tuple[str, ...] = ()
    preset: str | None = None
    budget: str | None = None
    roster_from: str | None = None
    swarm_evidence: str | None = None
    members: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()
    worktree: str | None = None
    base: str | None = None
    head: str | None = None
    verifications: tuple[int, ...] = ()
    cite: tuple[str, ...] = ()
    require_citations: bool = False
    max_rounds: int | None = None
    review_between_rounds: bool = False
    swarm_draft: str | None = None
    repair_only: bool = False
    draft_paths: tuple[str, ...] = ()
    swarm_passages_only: bool = False


def swarm_council_draft(refs):
    """Carry reviewed result addresses into an editable council command."""
    arguments = ["/council", "ask"]
    for ref in refs:
        arguments.extend(("--finding", f"{ref.batch}:{ref.ordinal}@{ref.generation}#{ref.receipt}"))
    return shlex.join(arguments)


def checked_review_arguments(ref):
    return shlex.join(["--swarm-draft", ref.draft_selector()])


def parse_council_draft(text: str) -> CouncilDraft:
    question = text.strip()
    options, preset, budget, roster_from = (), None, None, None
    batch, members, findings = None, (), ()
    worktree, base, head, verifications = None, None, None, ()
    cite, require_citations = (), False
    max_rounds, review_between_rounds = None, False
    swarm_draft, repair_only, draft_paths, checked_question = None, False, (), ""
    swarm_passages_only = False
    pending_question = False
    if question.startswith("--"):
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
        for flag, (arity, repeat, _) in DRAFT_OPTIONS.items():
            if arity == 0:
                parser.add_argument(flag, action="store_true")
            else:
                parser.add_argument(flag, action="append" if repeat else "store",
                                    type=int if flag == "--max-rounds" else str)
        try:
            args, rest = parser.parse_known_args(shlex.split(text))
        except (argparse.ArgumentError, ValueError) as exc:
            raise ValueError(_USAGE) from exc
        worktree, base, head = args.worktree, args.base, args.head
        swarm_draft, repair_only = args.swarm_draft, args.repair_only
        swarm_passages_only = args.swarm_passages_only
        draft_paths = tuple(args.draft_path or ())
        if rest or (args.question is not None and args.question_file is not None):
            raise ValueError(_USAGE)
        if repair_only and not swarm_draft:
            raise ValueError("--repair-only requires --swarm-draft.")
        if draft_paths and not swarm_draft:
            raise ValueError("--draft-path requires --swarm-draft.")
        if swarm_passages_only and (worktree or swarm_draft):
            raise ValueError("--swarm-passages-only applies to checked Swarm findings.")
        pending_question = args.question is None and args.question_file is None and bool(args.finding)
        if args.question is None and args.question_file is None and not (worktree or swarm_draft or pending_question):
            raise ValueError(_USAGE)
        if args.preset is not None and args.roster_from is not None:
            raise ValueError("Choose either --preset or --roster-from for this council.")
        max_rounds, review_between_rounds = args.max_rounds, args.review_between_rounds
        if max_rounds is not None:
            validate_council_rounds(max_rounds)
            if args.preset is not None or args.roster_from is not None:
                raise ValueError("A selected preset or recorded roster supplies its own round limit.")
        batch, members, findings = args.swarm_evidence, tuple(args.member or ()), tuple(args.finding or ())
        if members and (batch is None or findings):
            raise ValueError("Use --member with --swarm-evidence and select --finding separately.")
        if worktree and (batch or findings):
            raise ValueError("Choose a committed worktree or swarm evidence.")
        if swarm_draft is not None:
            if worktree or batch or findings:
                raise ValueError("Choose one checked Swarm draft or another evidence source.")
            from wairu.sessions.council_swarm_draft import (
                parse_draft_selector,
                swarm_draft_question,
            )

            parse_draft_selector(swarm_draft)
            checked_question = swarm_draft_question(repair_only, scoped=bool(draft_paths))
        if (base is None) != (head is None) or (not worktree and (base is not None or args.verification)):
            raise ValueError("Use --base and --head together with --worktree. Only worktrees accept --verification.")
        try:
            verifications = tuple(int(value) for value in args.verification or ())
        except ValueError:
            raise ValueError("Enter a verification receipt sequence.") from None
        if args.question_file is not None:
            path = Path(args.question_file).expanduser().resolve(strict=True)
            try:
                with open_canonical_directory(path.parent) as handle:
                    data, truncated = read_regular_prefix(path.parent, path.name, handle, _MAX_BRIEF_BYTES)
            except ValueError as exc:
                raise ValueError("Choose a regular UTF-8 council brief.") from exc
            if data is None or truncated:
                raise ValueError("Choose a UTF-8 council brief of at most 24 KiB.")
            question = data.decode("utf-8").strip()
        elif args.question is not None:
            question = args.question.strip()
        elif worktree:
            question = WORKTREE_REVIEW_QUESTION
        else:
            question = checked_question
        options = tuple(option.strip() for option in args.option or ())
        if worktree or swarm_draft:
            if options and options != WORKTREE_REVIEW_OPTIONS:
                subject = "draft" if swarm_draft else "worktree"
                raise ValueError(f"A {subject} council uses the approve and changes-requested options.")
            options = WORKTREE_REVIEW_OPTIONS
        if not all(options) or len(set(options)) != len(options):
            raise ValueError("Enter distinct nonempty council options.")
        preset, budget, roster_from = args.preset, args.budget, args.roster_from
        cite, require_citations = tuple(args.cite or ()), args.require_citations
    if not question and not pending_question:
        raise ValueError(_USAGE)
    question = question.replace("\r\n", "\n").replace("\r", "\n")
    if any(unicodedata.category(char) == "Cc" and char not in "\t\n" for text in (question, *options) for char in text):
        raise ValueError("Council questions and options must contain plain text.")
    if len(question.encode("utf-8")) > _MAX_BRIEF_BYTES:
        raise ValueError("A council brief can be at most 24 KiB.")
    return CouncilDraft(
        question, options, preset=preset, budget=budget, roster_from=roster_from,
        swarm_evidence=batch, members=members, findings=findings, worktree=worktree, base=base, head=head,
        verifications=verifications, cite=cite, require_citations=require_citations,
        max_rounds=max_rounds, review_between_rounds=review_between_rounds,
        swarm_draft=swarm_draft, repair_only=repair_only, draft_paths=draft_paths, swarm_passages_only=swarm_passages_only,
    )


def load_worktree_council(draft):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.worktrees import Worktrees

    manager = Worktrees(default_journal(), Path.cwd())
    base, head = draft.base, draft.head
    row = manager.show(draft.worktree)
    if base is None:
        base, head = row["target_head"], row["head"]
    if not base or not head:
        raise ValueError("Open a committed worktree with a local target branch.")
    sequences = list(draft.verifications)
    if not sequences and not row.get("verification_profile"):
        latest = {tuple(run["argv"]): run for run in row.get("verifications", ())
                  if (run["base"], run["head"]) == (base, head)}
        sequences = sorted(run["seq"] for run in latest.values() if "seq" in run)
    return manager.council_packet(draft.worktree, base, head, sequences, pin=False)
