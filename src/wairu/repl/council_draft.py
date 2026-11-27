"""Prepare a council brief before the operator reviews its roster in AVUI."""

import argparse
import shlex
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from wairu.plugins.workspace import open_canonical_directory
from wairu.workspace_instructions import read_regular_prefix

_MAX_BRIEF_BYTES = 24 * 1024
_USAGE = ('Use /council ask QUESTION or /council ask --question TEXT [--option TEXT ...] '
          '[--preset NAME | --roster-from ID|latest] '
          '[--swarm-evidence BATCH [--member N[@GENERATION] ...] | --finding BATCH:N@GENERATION ...] '
          '[--budget ID]. Use --question-file PATH for a written brief.')

DRAFT_OPTIONS = {
    "--question": (1, False, "Set the decision question"),
    "--question-file": (1, False, "Read a local UTF-8 brief"),
    "--option": (1, True, "Add one alternative"),
    "--preset": (1, False, "Choose a saved council roster"),
    "--roster-from": (1, False, "Reuse the roster of a closed council"),
    "--swarm-evidence": (1, False, "Select completed findings from a saved swarm"),
    "--member": (1, True, "Choose a worker or a saved generation in the selected swarm"),
    "--finding": (1, True, "Select a saved finding as BATCH:MEMBER@GENERATION"),
    "--budget": (1, False, "Use a shared workspace budget"),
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


def parse_council_draft(text: str) -> CouncilDraft:
    question = text.strip()
    options, preset, budget, roster_from = (), None, None, None
    batch, members, findings = None, (), ()
    if question.startswith("--"):
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
        for flag, (_, repeat, _) in DRAFT_OPTIONS.items():
            parser.add_argument(flag, action="append" if repeat else "store")
        try:
            args, rest = parser.parse_known_args(shlex.split(text))
        except (argparse.ArgumentError, ValueError) as exc:
            raise ValueError(_USAGE) from exc
        if rest or (args.question is None) == (args.question_file is None):
            raise ValueError(_USAGE)
        if args.preset is not None and args.roster_from is not None:
            raise ValueError("Choose either --preset or --roster-from for this council.")
        batch, members, findings = args.swarm_evidence, tuple(args.member or ()), tuple(args.finding or ())
        if members and (batch is None or findings):
            raise ValueError("Use --member with --swarm-evidence and select --finding separately.")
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
        else:
            question = args.question.strip()
        options = tuple(option.strip() for option in args.option or ())
        if not all(options) or len(set(options)) != len(options):
            raise ValueError("Enter distinct nonempty council options.")
        preset, budget, roster_from = args.preset, args.budget, args.roster_from
    if not question:
        raise ValueError(_USAGE)
    question = question.replace("\r\n", "\n").replace("\r", "\n")
    if any(unicodedata.category(char) == "Cc" and char not in "\t\n" for text in (question, *options) for char in text):
        raise ValueError("Council questions and options must contain plain text.")
    if len(question.encode("utf-8")) > _MAX_BRIEF_BYTES:
        raise ValueError("A council brief can be at most 24 KiB.")
    return CouncilDraft(question, options, preset, budget, roster_from, batch, members, findings)
