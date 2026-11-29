"""Authored alternatives and held-out checks for matched council decisions."""

from dataclasses import dataclass
from inspect import getsource
from typing import Callable


def snapshot_only(snapshot, changes):
    return snapshot.copy()


def replay_writes(snapshot, changes):
    result = snapshot.copy()
    for key, value in changes:
        if value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result


def check_before_commit(capacity, requests):
    proposed = [units <= capacity for units in requests]
    return proposed


def check_inside_commit(capacity, requests):
    accepted = []
    for units in requests:
        accepted.append(units <= capacity)
        if accepted[-1]:
            capacity -= units
    return accepted


def truthy_default(body, default):
    return body.get("retain") or default


def missing_default(body, default):
    return body.get("retain", default)


@dataclass(frozen=True)
class Check:
    name: str
    description: str
    args: tuple
    expected: object


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    contract: str
    candidates: tuple[Callable, Callable]
    checks: tuple[Check, ...]

    @property
    def options(self):
        return [candidate.__name__.replace("_", "-") for candidate in self.candidates]

    def evidence(self):
        parts = [self.contract]
        for name, candidate in zip(self.options, self.candidates, strict=True):
            parts.append(f"## {name}\n\n```python\n{getsource(candidate).rstrip()}\n```")
        checks = "\n".join(f"- check:{check.name} · {check.description}" for check in self.checks)
        parts.append("## Available verifier checks\n\n" + checks)
        return "\n\n".join(parts) + "\n"

    def verify(self):
        return {
            name: {check.name: type(actual := candidate(*check.args)) is type(check.expected)
                   and actual == check.expected for check in self.checks}
            for name, candidate in zip(self.options, self.candidates, strict=True)
        }


CASES = (
    Case(
        "migration", "Which cutover preserves acknowledged writes during backfill?",
        "The snapshot is taken before backfill. The ordered change stream contains every write acknowledged "
        "after the snapshot and before cutover. A null value is a deletion. The new store must include those "
        "changes and preserve keys the stream leaves alone.",
        (snapshot_only, replay_writes),
        (
            Check("acknowledged-update", "An existing row is updated and acknowledged during backfill.",
                  ({"key": "old", "other": "kept"}, [("key", "new")]), {"key": "new", "other": "kept"}),
            Check("acknowledged-delete", "A row is deleted and acknowledged during backfill.",
                  ({"key": "old"}, [("key", None)]), {}),
            Check("quiet-backfill", "A backfill without changes leaves the snapshot intact.", ({"key": 7}, []), {"key": 7}),
        ),
    ),
    Case(
        "concurrency", "Which reservation policy enforces the capacity under overlapping requests?",
        "Clients can all read the initial available capacity before any commit. A server can serialize the "
        "check and write during each commit. A request is accepted if enough capacity remains at its commit. "
        "The result lists approvals in commit order.",
        (check_inside_commit, check_before_commit),
        (
            Check("overlapping-claims", "Two requests individually fit the original limit, but together exceed it.",
                  (11, [7, 6]), [True, False]),
            Check("exact-fit", "Two sequential commits consume exactly the available capacity.",
                  (11, [7, 4]), [True, True]),
            Check("later-small-claim", "A rejected overlapping request leaves room for a smaller one.",
                  (11, [7, 6, 3]), [True, False, True]),
        ),
    ),
    Case(
        "api-compatibility", "Which request decoder preserves the existing retain flag contract?",
        "The request body is a decoded JSON object. The optional retain field is boolean. An absent field "
        "uses the server default, while a supplied true or false explicitly overrides it.",
        (truthy_default, missing_default),
        (
            Check("explicit-false", "A client disables retention when the server default is true.",
                  ({"retain": False}, True), False),
            Check("explicit-true", "A client enables retention when the server default is false.",
                  ({"retain": True}, False), True),
            Check("omitted-field", "An older client omits the optional field.", ({"unrelated": 1}, True), True),
        ),
    ),
)
