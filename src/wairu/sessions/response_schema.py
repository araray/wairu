"""Local JSON Schema validation for settled model answers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import NoSuchAnchor, Unresolvable
from referencing.jsonschema import DRAFT202012

from wairu.sessions.journal import contract_digest

MAX_SCHEMA_BYTES = 64 * 1024
MAX_ANSWER_BYTES = 1024 * 1024
_DRAFT = "https://json-schema.org/draft/2020-12/schema"
EXIT_INVALID_RESPONSE = 4
OUTPUT_LIMIT_REASON = "output_limit"
OUTPUT_LIMIT_REPAIR_GUIDANCE = (
    "The preceding answer hit the provider's output limit. "
    "Return one complete, compact JSON value for the original task and schema. "
    "Retain the required information and omit optional detail to fit the allowance."
)


def _unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return value


def _json(text):
    # Re-encoding checks exponent overflow, non-finite constants and Unicode.
    value = json.loads(text, object_pairs_hook=_unique_fields)
    _canonical(value).encode("utf-8")
    return value


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class AnswerCheck:
    reason: str | None = None
    value: Any = None


class ResponseSchema:
    def __init__(self, document):
        if not isinstance(document, (bool, dict)):
            raise ValueError("A response schema must be an object or boolean")
        try:
            self.text = _canonical(document)
            if len(self.text.encode("utf-8")) > MAX_SCHEMA_BYTES:
                raise ValueError("Response schema exceeds 64 KiB")
            Draft202012Validator.check_schema(document)
            root = DRAFT202012.create_resource(document)
            registry = Registry()
            resolver = registry.resolver_with_root(root)
            pending = [(root, resolver)]
            while pending:
                resource, scope = pending.pop()
                if isinstance(resource.contents, bool):
                    continue
                node = resource.contents
                if "$schema" in node and node["$schema"].rstrip("#") != _DRAFT:
                    raise ValueError("Use JSON Schema draft 2020-12")
                for field in ("$ref", "$dynamicRef"):
                    if field in node:
                        ref = node[field]
                        if not ref.startswith("#"):
                            raise ValueError("Response schema references must stay within the supplied document")
                        target = scope.lookup(ref).contents
                        if not isinstance(target, (bool, dict)):
                            raise ValueError("Response schema reference does not point to a schema")
                pending.extend((child, scope.in_subresource(child)) for child in resource.subresources())
        except (SchemaError, NoSuchAnchor, Unresolvable, RecursionError, UnicodeError) as exc:
            raise ValueError("Invalid response schema or unresolved local reference") from exc
        self.document = document
        self.digest = contract_digest({"schema": document})
        self._validator = Draft202012Validator(document, registry=registry)

    @classmethod
    def read(cls, path: Path) -> ResponseSchema:
        if not path.is_file():
            raise ValueError("Response schema must be a local file")
        with path.open("rb") as file:
            raw = file.read(MAX_SCHEMA_BYTES + 1)
        if len(raw) > MAX_SCHEMA_BYTES:
            raise ValueError("Response schema exceeds 64 KiB")
        try:
            document = _json(raw.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ValueError("Response schema must be strict UTF-8 JSON") from exc
        return cls(document)

    @property
    def record(self):
        return {"version": 1, "schema": self.document, "sha256": self.digest}

    def native_repair_format(self) -> dict | None:
        """Return the provider envelope for an object-root answer contract."""
        if not isinstance(self.document, dict) or self.document.get("type") != "object":
            return None
        return {"type": "json_schema", "json_schema": {
            "name": "wairu_response_repair", "strict": False, "schema": self.document,
        }}

    @classmethod
    def from_record(cls, record):
        if not isinstance(record, dict) or set(record) != {"version", "schema", "sha256"} or (
            type(record["version"]) is not int or record["version"] != 1
        ):
            raise ValueError("Invalid recorded response schema")
        schema = cls(record["schema"])
        if schema.digest != record["sha256"]:
            raise ValueError("Recorded response schema digest changed")
        return schema

    def check(self, text: str) -> AnswerCheck:
        try:
            if len(text.encode("utf-8")) > MAX_ANSWER_BYTES:
                return AnswerCheck("response_too_large")
            value = _json(text)
        except (ValueError, RecursionError):
            return AnswerCheck("invalid_json")
        try:
            self._validator.validate(value)
        except ValidationError:
            return AnswerCheck("schema_mismatch")
        except (RecursionError, Unresolvable):
            return AnswerCheck("schema_evaluation_failed")
        return AnswerCheck(value=value)

    def result(self, check: AnswerCheck, repaired: bool) -> dict:
        metadata = {"schema_sha256": self.digest, "repair_attempts": int(repaired)}
        if check.reason is not None:
            return {"response": "", "response_validation": {"status": "invalid_response", "reason": check.reason, **metadata}}
        return {
            "response": _canonical(check.value),
            "structured_response": check.value,
            "response_validation": {"status": "valid", **metadata},
        }


def response_failure_text(reason: str) -> str:
    label = reason.replace("_", " ")
    return f"The model did not produce a valid structured response ({label})."
