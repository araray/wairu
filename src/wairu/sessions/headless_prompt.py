"""Private prompt admission for resumable headless coding turns."""

import json

from wairu.sessions.trace_worker_inputs import _match, _number

HEADLESS_PROMPT_VERSION = 1
HEADLESS_PROMPT_EVENT = "prompt.headless_admitted"
BASE_SPELL = "wairu/headless/system"
CONTINUATION_SPELL = "wairu/turn/continuation_direct_answer"
CHECK_SPELL = "wairu/headless/required_check"
SCHEMA_SPELL = "wairu/headless/response_schema"
REPAIR_SPELL = "wairu/headless/response_repair"


def capture_headless_prompt(runtime, tools_text, command, schema):
    spells = {
        "base": runtime.capture_spell(BASE_SPELL, system=True),
        "continuation": runtime.capture_spell(CONTINUATION_SPELL),
    }
    if command is not None:
        spells["check"] = runtime.capture_spell(CHECK_SPELL, command=json.dumps(command))
    if schema is not None:
        spells["schema"] = runtime.capture_spell(SCHEMA_SPELL, schema=schema.text)
        spells["repair"] = runtime.capture_spell(REPAIR_SPELL)
    return {"version": HEADLESS_PROMPT_VERSION, "spells": spells, "tools_text": tools_text}


def validate_headless_prompt(body, *, required_check, structured):
    expected = {"base", "continuation"}
    if required_check:
        expected.add("check")
    if structured:
        expected.update(("schema", "repair"))
    if (body.keys() != {"version", "spells", "tools_text"} or type(body["version"]) is not int
            or body["version"] != HEADLESS_PROMPT_VERSION or not isinstance(body["spells"], dict)
            or set(body["spells"]) != expected or not isinstance(body["tools_text"], str)):
        raise ValueError("Invalid recorded headless prompt")
    for spell in body["spells"].values():
        if (not isinstance(spell, dict) or spell.keys() != {"spell", "layer", "source_revision", "text"}
                or not all(isinstance(spell[key], str) and spell[key] for key in ("spell", "layer"))
                or not isinstance(spell["text"], str)
                or (spell["source_revision"] is not None and not isinstance(spell["source_revision"], str))):
            raise ValueError("Invalid recorded headless spell capture")


def headless_prompt_text(body):
    spells = body["spells"]
    sections = [spells["base"]["text"]]
    if body["tools_text"]:
        sections.append(body["tools_text"])
    sections.extend(spells[key]["text"] for key in ("check", "schema") if key in spells)
    return "\n\n".join(sections)


def validate_prepared_system(match, message_count):
    if not _number(message_count, 0):
        raise ValueError("Invalid prepared system observation size")
    _match(match, message_count)
    return match
