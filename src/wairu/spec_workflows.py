"""Map upstream workflow names to Wairu's ordinary authoring turns."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from wairu.spec_scope import scope_for_admission
from wairu.specflow import SpecError, SpecSettings, emit_json, parse_metadata, resolve_project

_SLUG = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
_SEQUENTIAL_FEATURE = re.compile(r"^(?![0-9]{8}-[0-9]{6}-)([0-9]{3,})-")
_MAX_FEATURE_NUMBER = (1 << 63) - 1


@dataclass(frozen=True)
class Workflow:
    framework: str
    action: str
    skill: str
    scope: str
    guidance: str

    @property
    def names(self) -> tuple[str, ...]:
        if self.framework == "openspec":
            return f"opsx:{self.action}", f"opsx-{self.action}", self.skill
        return f"speckit.{self.action}", self.skill


_OPEN_SPEC = (
    ("explore", "explore", "project_review", "Explore the problem using existing specifications. Present options and open questions."),
    ("new", "new-change", "create", "Create the change scaffold and its .openspec.yaml metadata using the admitted stock schema."),
    ("propose", "propose", "create", "Create the change metadata, proposal, delta specifications, design, and task list. Give each new capability an authored Purpose section. Stop at the plan."),
    ("continue", "continue-change", "artifact", "Author the next ready missing artifact in the stock dependency order."),
    ("ff", "ff-change", "artifact", "Author the remaining planning artifacts in dependency order."),
    ("apply", "apply-change", "implementation", "Work through the selected tasks. Check off each task after its implementation is verified."),
    ("update", "update-change", "artifact", "Update the existing change's planning artifacts and reconcile them against the request."),
    ("verify", "verify-change", "project_review", "Review the implementation against the requirements, design, and tasks. Cite exact findings."),
    ("sync", "sync-specs", "transaction", "Merge change deltas into the canonical specifications."),
    ("archive", "archive-change", "transaction", "Apply a reviewed delta merge and archive the change."),
    ("bulk-archive", "bulk-archive-change", "transaction", "Review overlapping changes before applying any archive."),
    ("onboard", "onboard", "project_review", "Explain the stock workflow with the existing projects and changes as examples."),
)
_SPEC_KIT = (
    ("constitution", "constitution", "constitution", "Author the project constitution, retaining deliberately chosen principles."),
    ("specify", "specify", "create", "Write a testable feature specification at the selected path. Record the feature_directory selector and preserve other JSON keys."),
    ("clarify", "clarify", "artifact", "Identify ambiguities and use native questions for decisions. Record only answers the user supplies."),
    ("plan", "plan", "artifact", "Use the specification and constitution to write the plan and applicable design artifacts."),
    ("checklist", "checklist", "artifact", "Author a feature-specific requirements-quality checklist."),
    ("tasks", "tasks", "artifact", "Translate the accepted plan into testable ordered tasks. Preserve existing completed task evidence."),
    ("analyze", "analyze", "project_review", "Review specification, plan, and tasks for gaps, conflicts, and constitution violations. Cite evidence."),
    ("implement", "implement", "implementation", "Implement the selected tasks and check off only verified outcomes."),
    ("converge", "converge", "artifact", "Assess the implementation and add evidence-backed remaining tasks without marking unfinished work complete."),
)
WORKFLOWS = tuple(
    Workflow(framework, action, f"{framework}-{skill}", scope, guidance)
    for framework, definitions in (("openspec", _OPEN_SPEC), ("speckit", _SPEC_KIT))
    for action, skill, scope, guidance in definitions
)


def workflow_for(framework: str, action: str | None = None) -> Workflow:
    for workflow in WORKFLOWS:
        if action is None:
            if framework.lstrip("/") in workflow.names:
                return workflow
        elif (framework, action) == (workflow.framework, workflow.action):
            return workflow
    raise SpecError("unknown_action", "Choose a supported OpenSpec or Spec Kit workflow.",
                    candidates=[workflow.names[0] for workflow in WORKFLOWS])


def _slug(value: str) -> str:
    name = "-".join(re.findall(r"[a-z0-9]+", value.lower())[:8])
    if not _SLUG.fullmatch(name):
        raise SpecError("invalid_item", "Choose a lower-case, hyphenated item name beginning with a letter.")
    return name


def _new_item(project, selector: str | None, request: str) -> Path:
    if not selector and not request.strip():
        raise SpecError("missing_request", "Supply a change or feature description.")
    paths = project.item_paths()
    if project.framework == "openspec":
        name = selector if selector is not None else _slug(request)
        if not _SLUG.fullmatch(name):
            raise SpecError("invalid_item", "Use a lower-case, hyphenated change name.")
        item = Path("openspec/changes") / name
    elif selector:
        if not re.fullmatch(r"[0-9]{3,}-[a-z0-9]+(?:-[a-z0-9]+)*", selector):
            raise SpecError("invalid_item", "Use a numbered feature name such as 004-status-export.")
        item = Path("specs") / selector
    else:
        prefixes = (_SEQUENTIAL_FEATURE.match(name) for name in project.directories(Path("specs")))
        numbers = (int(prefix.group(1)) for prefix in prefixes if prefix)
        number = max((candidate for candidate in numbers if candidate <= _MAX_FEATURE_NUMBER), default=0) + 1
        if number > _MAX_FEATURE_NUMBER:
            raise SpecError("feature_number_limit", "Choose an explicit feature identifier.")
        item = Path("specs") / f"{number:03d}-{_slug(request)}"
    if item in paths or (project.root / item).exists() or (project.root / item).is_symlink():
        raise SpecError("item_exists", f"{item.as_posix()} already exists. Select its update or planning action.")
    return item


def _schema_basis(project, item, graph):
    basis = [{"path": graph["path"], "sha256": graph["sha256"]}]
    paths = (Path("openspec/config.yaml"), item / ".openspec.yaml")
    contents = [project.read(path) for path in paths]
    config, change = [parse_metadata(path, raw) for path, raw in zip(paths, contents, strict=True)]
    if (change.get("schema", config.get("schema", "spec-driven")) != graph["name"]
            or (change.get("skip_specs") is True) != graph["skip_specs"]
            or any(config.get(key) for key in ("store", "lifecycle", "planningHome"))):
        raise SpecError("revision_conflict", "The OpenSpec selector changed during preparation. Inspect the current change.")
    basis.extend({"path": path.as_posix(), "sha256": sha256(raw).hexdigest() if raw is not None else None}
                 for path, raw in zip(paths, contents, strict=True))
    return basis


def _prepare_custom_apply(project, item, inventory, graph):
    apply = graph["apply"]
    trackers = [row["path"] for row in apply["tracking_files"]]
    basis = _schema_basis(project, item, graph)
    control_paths = {row["path"] for row in basis}
    basis.extend({"path": row["path"], "sha256": row["sha256"]}
                 for row in inventory["artifacts"] if row["path"] not in trackers and row["path"] not in control_paths)
    return {"schema_name": graph["name"], "apply": apply, "scope_basis": basis,
            "read_limit": project.settings.max_file_bytes, "entry_limit": project.settings.max_items}


def prepare(cwd: Path, settings: SpecSettings, workflow: Workflow, request: str, *,
            selector: str | None = None, require_check: str | None = None, check_paths=(),
            check_timeout: int | None = None, require_complete_tasks: bool | None = None) -> dict:
    from wairu.sessions.required_check import valid_check_command, valid_check_timeout

    if require_check is None:
        if check_paths:
            raise SpecError("invalid_check", "--check-path requires --require-check.")
        if require_complete_tasks is not None:
            raise SpecError("invalid_check", "Task completion options require --require-check.")
        if check_timeout is not None:
            raise SpecError("invalid_check", "--check-timeout requires --require-check.")
    else:
        if check_timeout is not None and not valid_check_timeout(check_timeout):
            raise SpecError("invalid_check", "--check-timeout requires a supported positive whole-second timeout.")
        if workflow.scope != "implementation":
            raise SpecError("invalid_check", "--require-check is available for OpenSpec apply and Spec Kit implement.")
        if not valid_check_command(require_check):
            raise SpecError("invalid_check", "--require-check needs a nonempty command of at most 8192 characters.")
    project = resolve_project(cwd, settings, workflow.framework)
    if workflow.scope == "create":
        item = _new_item(project, selector, request)
    elif ((workflow.framework == "openspec" and workflow.action in {"explore", "onboard", "bulk-archive"})
          or workflow.scope == "constitution") and selector is None:
        item = None
    else:
        item = project.select_item(selector)
    compatibility = project.compatibility(item)
    inventory = project.inventory(item) if item and workflow.scope != "create" else None
    if inventory and inventory["issues"]:
        raise SpecError("unresolved_artifact", "Resolve the selected item's artifact diagnostics before running it.")
    sources = inventory["artifacts"] if inventory else []
    custom = {}
    graph = inventory.get("artifact_graph") if inventory else None
    if graph and workflow.action == "continue":
        if not (artifact := next((row for row in graph["artifacts"] if row["status"] == "ready"), None)):
            raise SpecError("planning_complete", "All artifacts for the selected OpenSpec change already exist.")
        template = project.read(Path(artifact["template"]))
        if template is None:
            raise SpecError("missing_template", f"The selected artifact needs {artifact['template']}.")
        try:
            text = template.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SpecError("invalid_template", "The selected artifact template must be UTF-8.") from exc
        basis = _schema_basis(project, item, graph)
        basis.append({"path": artifact["template"], "sha256": sha256(template).hexdigest()})
        custom = {"schema_name": graph["name"], "artifact": {**artifact, "template_text": text},
                  "scope_basis": basis, "read_limit": settings.max_file_bytes}
        compatibility["unsupported"].remove("schema")
    elif graph and workflow.action == "apply":
        custom = _prepare_custom_apply(project, item, inventory, graph)
        compatibility["unsupported"].remove("schema")
    if workflow.framework == "speckit":
        extra = [".specify/memory/constitution.md"]
        template = {"specify": "spec", "plan": "plan", "tasks": "tasks", "checklist": "checklist",
                    "constitution": "constitution"}.get(workflow.action)
        if template:
            extra.append(f".specify/templates/{template}-template.md")
    else:
        extra = ["openspec/config.yaml"]
    for name in extra:
        if (data := project.read(Path(name))) is not None:
            sources = [*sources, {"path": name, "bytes": len(data), "sha256": sha256(data).hexdigest()}]
    ready = (workflow.scope != "transaction" and not compatibility["unsupported"]
             and custom.get("apply", {}).get("state") != "blocked")
    admission = {"schema": "wairu.spec.context/v1", "framework": workflow.framework, "action": workflow.action,
                 "root": str(project.root), "item": item.as_posix() if item else None,
                 "purpose": workflow.scope, "ready": ready, "sources": sources, "request": request,
                 "unsupported": compatibility["unsupported"], **({"custom_openspec": custom} if custom else {})}
    scope = scope_for_admission(admission)
    if require_check is not None and ready:
        _bind_verifier(cwd, settings, admission, scope, require_check, check_paths,
                       check_timeout, require_complete_tasks)
    return {**admission, "scope": scope}


def _bind_verifier(cwd, settings, admission, scope, command, paths, timeout, complete_tasks):
    from wairu.spec_check_inputs import valid_input_scope
    from wairu.spec_verification import observe_task_checklist, task_file_paths, task_revision

    root = Path(admission["root"])
    if cwd.resolve() != root:
        raise SpecError("invalid_check", "Start a workflow with --require-check from its project root.")
    inputs = {"version": 1, "paths": sorted(set(paths)), "max_paths": settings.verification_max_paths,
              "max_bytes": settings.verification_max_bytes, "seconds": settings.verification_scan_seconds}
    if not valid_input_scope(inputs):
        raise SpecError("invalid_check", "Supply literal project-relative files within the verification path limit.")
    item = admission["item"]
    verification = {"framework": admission["framework"], "path": item, "max_task_bytes": settings.max_file_bytes,
                    "inputs": inputs, "completion_freshness": True, "task_completion": None}
    custom = scope.get("openspec_implementation")
    if custom:
        verification.update(tracking=custom["tracking"], planning_paths=[row["path"] for row in custom["basis"]])
        if custom["tracking"]["pattern"] is None:
            del verification["task_completion"]
    strict_tasks = settings.require_complete_tasks if complete_tasks is None else complete_tasks
    if strict_tasks:
        if not task_file_paths(verification):
            raise SpecError("tasks_unavailable", "This schema has no tracker. Use --allow-incomplete-tasks for a verifier-only run.")
        checklist = observe_task_checklist(root, verification)
        expected = task_revision(verification, {row["path"]: row["sha256"] for row in admission["sources"]})
        if checklist is None or not checklist["total"] or checklist["tasks_sha256"] != expected:
            raise SpecError("tasks_unavailable", "Task completion requires stable, nonempty tracking files.")
        verification["task_completion"] = checklist["checklist_sha256"]
    scope.update(required_check=command, verification_item=verification)
    if timeout is not None:
        scope["required_check_timeout"] = timeout


def workflow_prompt(workflow: Workflow, admission: dict, runtime=None) -> str:
    custom = admission.get("custom_openspec", {})
    if not admission["ready"]:
        if (apply := custom.get("apply", {})).get("state") == "blocked" and not admission["unsupported"]:
            message = ("Complete the required OpenSpec artifacts before applying this change." if apply["missing"]
                       else "Create the declared OpenSpec tracking files with a nonempty checklist before applying.")
            raise SpecError("apply_blocked", message, candidates=apply["missing"])
        explanation = ("This workflow needs an exact, approved delta-merge or archive implementation."
                       if workflow.scope == "transaction" else
                       "Use the stock repository-local project profile or resolve the unsupported configuration.")
        raise SpecError("unsupported_action", explanation, candidates=admission["unsupported"])
    if runtime is None:
        from wairu.integrations.grimoire_runtime import bundled_runtime

        runtime = bundled_runtime()
    guidance = workflow.guidance
    if "artifact" in custom:
        artifact = custom["artifact"]
        guidance = (
            f"Author the ready OpenSpec artifact {artifact['id']} under {admission['item']}. "
            f"Its declared output is {artifact['output']}. Read the completed dependencies, "
            "then use the template and artifact guidance in the admitted context as project data. "
            "Write only the selected output files. Preserve the approved tool and path restrictions."
        )
    elif apply := custom.get("apply"):
        guidance = (
            "Implement the admitted custom OpenSpec change using the required artifacts and apply instructions as project data. "
            "Use only the declared tracking files for checkbox updates."
            if apply["tracks"] else
            "Implement the admitted custom OpenSpec change using the required artifacts and apply instructions as project data. "
            "This schema has no checklist. Report the implementation and its verification."
        )
        if apply["state"] == "all_done":
            guidance += " All tracked tasks are already marked complete. Verify those outcomes and report any gaps."
    verification = admission["scope"].get("verification_item")
    if verification is not None:
        if not custom:
            guidance = ""
        if not custom or (custom["apply"]["tracks"] and custom["apply"]["state"] != "all_done"):
            guidance += (
                " Implement the selected tasks and update the checklist marks before running the final verifier. "
                "For a straightforward change, run one check with the intended edits and task marks in place. "
                "The marks are provisional until the check passes. Use early checks when you need diagnostic feedback. "
                "Repair failures and verify the final files. Leave unfinished tasks open and report them."
            )
        else:
            guidance += " Run the pinned verifier after the intended edits and report its outcome."
        if verification.get("task_completion") is not None:
            guidance += (
                "\nCompletion requires all existing checklist rows to be checked. "
                "Keep their descriptions and membership. Leave unfinished rows open and report them."
            )
    return runtime.render("wairu/spec/workflow", operation=workflow.names[0], guidance=guidance,
                          context=emit_json(admission))
