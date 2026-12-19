"""Private prompt admission for resumable headless coding turns."""


from wairu.sessions.memory_recall import bind_recall, validate_recorded_recall
from wairu.sessions.session_tasks import valid_task_policy
from wairu.sessions.trace_worker_inputs import _match, _number

HEADLESS_PROMPT_VERSION = 1
HEADLESS_RECALL_PROMPT_VERSION = 2
HEADLESS_TASK_PROMPT_VERSION = 3
HEADLESS_TASK_RECALL_PROMPT_VERSION = 4
HEADLESS_COMPACT_PROMPT_VERSION = 5
HEADLESS_COMPACT_RECALL_PROMPT_VERSION = 6
HEADLESS_COMPACT_PROMPT_VERSIONS = (HEADLESS_COMPACT_PROMPT_VERSION, HEADLESS_COMPACT_RECALL_PROMPT_VERSION)
HEADLESS_RECALL_PROMPT_VERSIONS = (
    HEADLESS_RECALL_PROMPT_VERSION, HEADLESS_TASK_RECALL_PROMPT_VERSION, HEADLESS_COMPACT_RECALL_PROMPT_VERSION,
)
HEADLESS_TASK_PROMPT_VERSIONS = (
    HEADLESS_TASK_PROMPT_VERSION, HEADLESS_TASK_RECALL_PROMPT_VERSION, *HEADLESS_COMPACT_PROMPT_VERSIONS,
)
HEADLESS_PROMPT_VERSIONS = (HEADLESS_PROMPT_VERSION, HEADLESS_RECALL_PROMPT_VERSION, *HEADLESS_TASK_PROMPT_VERSIONS)
HEADLESS_PROMPT_EVENT = "prompt.headless_admitted"
BASE_SPELL = "wairu/headless/system"
CONTINUATION_SPELL = "wairu/turn/continuation_direct_answer"
CHECK_SPELL = "wairu/headless/required_check"
CHECKPOINT_SPELL = "wairu/headless/required_check_checkpoint"
SCHEMA_SPELL = "wairu/headless/response_schema"
REPAIR_SPELL = "wairu/headless/response_repair"


def capture_headless_prompt(runtime, tools_text, command, schema, *, recall=None, checkpoint=False, check_tail_lines=None,
                            check_timeout=None, check_guidance=None, scoped_verifier=False, required_findings=None):
    spells = {
        "base": runtime.capture_spell(BASE_SPELL, system=True),
        "continuation": runtime.capture_spell(CONTINUATION_SPELL),
    }
    if command is not None:
        from wairu.sessions.required_check import verifier_prompt_command

        spell = CHECKPOINT_SPELL if checkpoint else CHECK_SPELL
        check_command = verifier_prompt_command(command, check_tail_lines, check_timeout, scoped=scoped_verifier)
        if check_guidance:
            check_command = f"{check_command}\n\n{check_guidance}"
        spells["check"] = runtime.capture_spell(spell, command=check_command)
    if schema is not None:
        spells["schema"] = runtime.capture_spell(SCHEMA_SPELL, schema=schema.text)
        spells["repair"] = runtime.capture_spell(REPAIR_SPELL)
    body = {"version": HEADLESS_PROMPT_VERSION, "spells": spells, "tools_text": tools_text}
    if required_findings is not None:
        from wairu.sessions.turn_findings import required_findings_prompt

        body["findings_text"] = required_findings_prompt(required_findings)
    return with_headless_recall(body, recall) if recall is not None else body


def with_headless_recall(body, recall):
    block, observation = recall
    body = {**body, "version": HEADLESS_RECALL_PROMPT_VERSION, "memory_text": block, "memory_recall": None}
    body["memory_recall"] = bind_recall(
        observation, block, "system_prompt", prompt="", system_prompt=headless_prompt_text(body),
    )
    if body["memory_recall"] is None:
        body["memory_text"] = ""
    return body


def validate_headless_prompt(body, *, version, query, required_check, structured, required_findings=None):
    expected = {"base", "continuation"}
    if required_check:
        expected.add("check")
    if structured:
        expected.update(("schema", "repair"))
    fields = {"version", "spells", "tools_text"}
    if required_findings is not None:
        fields.add("findings_text")
        if not isinstance(body.get("findings_text"), str) or not body["findings_text"].strip():
            raise ValueError("Missing recorded findings instructions")
    if version in HEADLESS_RECALL_PROMPT_VERSIONS:
        fields.update(("memory_text", "memory_recall"))
    if version in HEADLESS_TASK_PROMPT_VERSIONS:
        fields.add("task_policy")
    if (body.keys() != fields or type(body["version"]) is not int or body["version"] != version
            or version not in HEADLESS_PROMPT_VERSIONS or not isinstance(body["spells"], dict)
            or set(body["spells"]) != expected or not isinstance(body["tools_text"], str)):
        raise ValueError("Invalid recorded headless prompt")
    for spell in body["spells"].values():
        if (not isinstance(spell, dict) or spell.keys() != {"spell", "layer", "source_revision", "text"}
                or not all(isinstance(spell[key], str) and spell[key] for key in ("spell", "layer"))
                or not isinstance(spell["text"], str)
                or (spell["source_revision"] is not None and not isinstance(spell["source_revision"], str))):
            raise ValueError("Invalid recorded headless spell capture")
    if version in HEADLESS_TASK_PROMPT_VERSIONS:
        policy = body["task_policy"]
        if policy is not None and not valid_task_policy(policy):
            raise ValueError("Invalid headless task policy")
    if version in HEADLESS_RECALL_PROMPT_VERSIONS:
        _validate_memory(body, query)


def _validate_memory(body, query):
    block, receipt = body["memory_text"], body["memory_recall"]
    if not isinstance(block, str) or (block and receipt is None):
        raise ValueError("Invalid recorded headless memory block")
    if receipt is None:
        return
    system = headless_prompt_text(body)
    validate_recorded_recall(receipt, query=query, prompt=query, system_prompt=system)
    placement = receipt["placement"]
    if block:
        if (not placement or placement["slot"] != "system_prompt"
                or placement["start"] != len(system) - len(block) or placement["end"] != len(system)):
            raise ValueError("Recorded headless memory placement differs from the saved block")
    elif placement is not None:
        raise ValueError("Recorded headless memory placement has no saved block")


def headless_prompt_text(body):
    spells = body["spells"]
    sections = [spells["base"]["text"]]
    if body["tools_text"]:
        sections.append(body["tools_text"])
    sections.extend(spells[key]["text"] for key in ("check", "schema") if key in spells)
    if "findings_text" in body:
        sections.append(body["findings_text"])
    if block := body.get("memory_text"):
        sections.append(block)
    return "\n\n".join(sections)


def headless_recall_summary(body):
    """Return only counts and timing from a headless recall admission."""
    if body.get("version") not in HEADLESS_RECALL_PROMPT_VERSIONS:
        return None
    receipt = body.get("memory_recall")
    if not isinstance(receipt, dict) or not isinstance(items := receipt.get("items"), list):
        return {"status": "unavailable", "selected_items": 0}
    selected = sum(isinstance(item, dict) and isinstance(item.get("excerpt_sha256"), str) for item in items)
    return {
        "status": "prepared" if selected else "no_matches",
        "selected_items": selected,
        **({"retrieval_time_ms": elapsed} if _number(elapsed := receipt.get("retrieval_time_ms"), 0) else {}),
    }


def validate_prepared_system(match, message_count):
    if not _number(message_count, 0):
        raise ValueError("Invalid prepared system observation size")
    _match(match, message_count)
    return match
