"use strict";

const byId = id => document.getElementById(id);
const tokenKey = "wairu.companion";
const fragment = location.hash.slice(1);
if (/^[0-9a-f]{64}$/.test(fragment)) {
  sessionStorage.setItem(tokenKey, fragment);
  history.replaceState(null, "", location.pathname + location.search);
}
let token = sessionStorage.getItem(tokenKey);
const state = {scope: "turns", turn: null, run: null, cursor: null, start: null, control: false, generation: 0};

function safe(value) {
  return String(value).replace(/[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g,
    char => "\\u" + char.charCodeAt(0).toString(16).padStart(4, "0"));
}

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = safe(value);
  if (className) node.className = className;
  return node;
}

function notice(message) {
  byId("notice").textContent = message ? safe(message) : "";
  byId("notice").hidden = !message;
}

function button(label, action) {
  const node = element("button", label);
  node.type = "button";
  node.addEventListener("click", async () => {
    node.disabled = true;
    try {
      await action();
    } catch (error) {
      notice(error.message);
    } finally {
      node.disabled = false;
    }
  });
  return node;
}

async function responseFor(path, data, method = data === undefined ? "GET" : "POST", timeout = 15000) {
  if (!token) throw Error("Open the companion link printed by Wairu.");
  const headers = {Authorization: "Bearer " + token};
  const options = {headers, method, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(timeout)};
  if (data !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(data);
  }
  const response = await fetch("/api/" + path, options);
  if (response.ok) return response;
  const reply = await response.json();
  if (response.status === 401 && token) endAccess(reply.error.message);
  throw Object.assign(Error(reply.error.message), {status: response.status});
}

async function api(path, data, method) {
  return (await responseFor(path, data, method)).json();
}

const turnPath = turn => "turns/" + turn;
const runPath = run => "workflows/" + run;
const stepPath = (run, step) => runPath(run) + "/steps/" + encodeURIComponent(step);
const bytes = raw => Uint8Array.from(atob(raw), char => char.charCodeAt(0));
const code = (id, suffix) => turnPath(id) + "/" + suffix;
const pretty = value => String(value).replaceAll("_", " ");
const catalogPath = (kind, id) => "deliverables/" + kind + "/" + id;
const producerKinds = new Set(["decision", "media", "research"]);

function status(text) {
  if (!token && text !== "Access ended" && text !== "Link required") return;
  byId("connection").textContent = text;
  document.body.classList.toggle("offline", text === "Disconnected");
  if (text === "Disconnected") renderLive(null);
}

function endAccess(message) {
  token = null;
  sessionStorage.removeItem(tokenKey);
  selectRecord(null);
  byId("workspace-rail").hidden = true;
  byId("workspace").textContent = "";
  byId("turns").replaceChildren();
  clearShareLink();
  byId("active-shares").replaceChildren();
  status("Access ended");
  notice(message);
}

function rangeReader(container, load, {binary = false, more = page => page.next_offset} = {}) {
  const pre = element("pre");
  const decoder = new TextDecoder();
  let offset = 0;
  const next = button("Next bytes", read);
  async function read() {
    const page = await load(offset);
    if (!container.isConnected) return;
    const raw = bytes(page.base64);
    const current = more(page);
    const text = binary
      ? Array.from(raw, value => value.toString(16).padStart(2, "0")).join(" ").match(/.{1,47}/g)?.join("\n") ?? ""
      : decoder.decode(raw, {stream: current != null});
    pre.textContent = (page.gap ? "Output before byte " + page.gap[1] + " is unavailable.\n" : "") + safe(text);
    offset = current;
    next.hidden = current == null;
  }
  container.replaceChildren(pre, next);
  next.hidden = true;
  return read();
}

function eventRow(row, turn) {
  const card = element("li", undefined, "event");
  const heading = element("header");
  const labels = {"turn.opened": "You", "turn.closed": "Wairu",
    "darwin.activity": "Activity",
    "approval.requested": "Approval requested", "approval.decided": row.approved ? "Approved" : "Denied"};
  heading.append(element("strong", labels[row.kind] || row.kind.replace(".", " ")),
                 element("small", "#" + row.seq + (row.tool ? " · " + row.tool : "")));
  card.append(heading);
  for (const correction of row.steering || []) {
    const note = element("details");
    note.append(element("summary", "Operator correction"), element("pre", correction.text));
    card.append(note);
  }
  if (row.text) {
    card.append(element("pre", row.text));
    if (new TextEncoder().encode(row.text).length < row.text_bytes) {
      const reading = element("div");
      card.append(button("Open full text", () => rangeReader(reading,
        offset => api(code(turn, "text/" + row.seq) + "?offset=" + offset))), reading);
    }
  }
  const facts = [row.state, row.error_code].filter(Boolean);
  if (row.required_check?.status) facts.push("Required shell check " + row.required_check.status.replaceAll("_", " "));
  if (row.spec_verification) {
    const spec = row.spec_verification;
    if (spec.status === "verified") {
      facts.push("Spec inputs verified");
    } else {
      facts.push("Spec completion unverified", "Inputs " + spec.inputs_revision.replaceAll("_", " "),
                 "tasks.md " + spec.tasks_revision.replaceAll("_", " "));
    }
    if (spec.task_completion) {
      const tasks = spec.task_completion;
      const counts = tasks.observed ? `${tasks.observed.completed}/${tasks.observed.total} checked` : "counts unavailable";
      facts.push(`Spec tasks · ${counts} · ${tasks.status.replaceAll("_", " ")}`);
    }
  }
  if (facts.length) card.append(element("p", facts.join(" · ")));
  return card;
}

async function listWorkspace() {
  if (state.scope === "deliverables") return listDeliverables();
  const {scope, generation} = state;
  const result = await api(scope);
  if (state.scope !== scope) return;
  state.control = result.control;
  byId("workspace").textContent = result.workspace;
  const list = byId("turns");
  const key = JSON.stringify([scope, result.streams.map(row => [row.id, row.created, row.ritual, row.engine])]);
  if (key !== list.dataset.key) {
    list.replaceChildren(...result.streams.map(row => {
      const item = element("li");
      const open = button(row.ritual || row.id.slice(0, 12), () => openRecord(row.id));
      open.dataset.turn = row.id;
      open.title = row.id;
      const date = new Date(row.created);
      const details = [row.engine === "darwin" ? "Darwin" : row.engine === "lite" ? "Lite" : "",
        isNaN(date.valueOf()) ? "" : date.toLocaleString()].filter(Boolean);
      if (details.length) open.append(element("small", details.join(" · ")));
      item.append(open);
      return item;
    }));
    list.dataset.key = key;
  }
  markSelection();
  status(state.control ? "Connected · approval control" : "Connected · read-only");
  updateShareTarget();
  if (!state.turn && !state.run && generation === state.generation && result.streams.length) {
    await openRecord(result.streams[0].id);
  }
}

function approvals(pending) {
  const target = byId("approval-list");
  const key = JSON.stringify([state.generation, state.control, pending.map(row => row.path)]);
  byId("approvals").hidden = pending.length === 0;
  if (target.dataset.key === key) return;
  target.dataset.key = key;
  target.replaceChildren(...pending.map(row => button(row.label, () => reviewApproval(row.path))));
  byId("approval-detail").replaceChildren();
}

async function reviewApproval(path) {
  const {generation} = state;
  const target = byId("approval-detail");
  const marker = element("p", "Opening approval");
  target.replaceChildren(marker);
  const offer = await api(path);
  if (!marker.isConnected) return;
  const card = element("div");
  target.replaceChildren(card);
  if (offer.state !== "pending") {
    card.append(element("p", "This request is " + offer.state + "."));
    return;
  }
  if (offer.approval_expires_at) {
    const expiry = new Date(offer.approval_expires_at * 1000);
    card.append(element("p", "Offer expires " + expiry.toLocaleString()));
  }
  const {diff, ...request} = offer.request || {};
  card.append(element("pre", JSON.stringify(offer.arguments ?? request, null, 2)));
  if (offer.file?.path) card.append(element("p", offer.file.path));
  const patch = offer.diff || offer.file?.diff || diff;
  if (patch) card.append(element("pre", patch));
  if (offer.shell) card.append(element("pre", JSON.stringify(offer.shell, null, 2)));
  if (offer.coordination) card.append(element("pre", JSON.stringify(offer.coordination, null, 2)));
  if (!offer.review) return;
  const choices = element("div", undefined, "row approval-actions");
  let reasonInput;
  if (offer.denial_reason_supported) {
    const label = element("label", "Denial reason (optional)");
    reasonInput = element("input");
    reasonInput.type = "text";
    reasonInput.maxLength = 512;
    label.append(reasonInput);
    choices.append(label);
  }
  for (const approved of [true, false]) {
    choices.append(button(approved ? "Approve this proposal" : "Deny this proposal", async () => {
      const reason = approved ? "" : (reasonInput?.value.trim() || "");
      if (new TextEncoder().encode(reason).length > 512) {
        notice("Keep the denial reason to one short line.");
        return;
      }
      choices.replaceChildren(element("p", "Recording decision"));
      try {
        const receipt = await api(path, {...offer.review, approved, ...(reason ? {denial_reason: reason} : {})});
        if (generation === state.generation) notice((receipt.approved ?? receipt.state === "approved")
          ? "Approval recorded." : "Denial recorded.");
      } catch (error) {
        if (generation === state.generation) notice(error.message + " Check the saved state before deciding again.");
      } finally {
        choices.remove();
      }
      if (generation === state.generation) await pollSelection().catch(() => status("Disconnected"));
    }));
  }
  card.append(choices);
}

async function pollQuestions(turn, generation) {
  const {questionAfter: after, questionThrough: through} = state;
  const path = code(turn, "questions");
  const page = await api(path + (after ? `?after=${after}&through=${through}` : ""));
  if (generation !== state.generation || after !== state.questionAfter || through !== state.questionThrough) return;
  const list = byId("question-list");
  const detail = byId("question-detail");
  const key = JSON.stringify([after, page.next_after, page.through, page.questions]);
  byId("questions").hidden = !page.questions.length && !detail.firstChild && !after;
  if (list.dataset.key === key) return;
  list.dataset.key = key;
  list.replaceChildren(...page.questions.map(item => button(item.title, () =>
    openQuestion(`${path}/${item.kind}/${item.question_id}`))));
  if (after) list.append(button("First questions", () => {
    state.questionAfter = 0;
    state.questionThrough = null;
    return pollQuestions(turn, generation);
  }));
  if (page.next_after != null) list.append(button("Next questions", () => {
    state.questionAfter = page.next_after;
    state.questionThrough = page.through;
    return pollQuestions(turn, generation);
  }));
}

function questionField(item, index) {
  const group = element("fieldset");
  group.append(element("legend", item.question));
  const choices = item.choices.map(choice => {
    const control = element("input");
    control.type = item.multi_select ? "checkbox" : "radio";
    control.name = "question-" + index;
    control.value = choice.id;
    const label = element("label");
    label.append(control, element("span", " " + choice.label));
    if (choice.description) label.append(element("small", choice.description));
    group.append(label);
    return control;
  });
  let textInput;
  if (item.allow_text) {
    const label = element("label", choices.length ? "Write your own answer" : "Your answer");
    textInput = element("textarea");
    textInput.maxLength = 4096;
    label.append(textInput);
    group.append(label);
  }
  return {group, answer() {
    const selected = choices.filter(choice => choice.checked).map(choice => choice.value);
    const text = textInput?.value;
    if (text?.trim()) {
      if (selected.length) throw Error("Use either a listed choice or your written answer for each question.");
      if (new TextEncoder().encode(text).length > 4096) throw Error("Keep each written answer within 4,096 bytes.");
      return {text};
    }
    if (!selected.length) throw Error("Answer every question before submitting.");
    return item.multi_select ? {choice_ids: selected} : {choice_id: selected[0]};
  }};
}

async function openQuestion(path) {
  const detail = byId("question-detail");
  const marker = element("p", "Opening question");
  detail.replaceChildren(marker);
  const record = await api(path);
  if (!marker.isConnected) return;
  const card = element("div");
  const close = button("Close question", () => detail.replaceChildren());
  detail.replaceChildren(card, close);
  if (!record.question && !record.questions?.length) {
    card.append(element("p", "Question " + pretty(record.state) + "."));
    return;
  }
  const deadline = new Date(record.answer_deadline_ms ?? record.deadline_ms);
  if (!isNaN(deadline.valueOf())) card.append(element("p", "Answer by " + deadline.toLocaleString()));
  const items = record.questions || [record];
  const fields = items.map(questionField);
  for (const field of fields) {
    field.group.disabled = !record.review;
    card.append(field.group);
  }
  if (!record.review) return;
  let staged;
  const send = button("Submit answer", async () => {
    if (!staged) {
      const answers = fields.map(field => field.answer());
      const answer = record.questions ? {answers: items.map((item, index) => ({id: item.id, answer: answers[index]}))} : answers[0];
      staged = {...record.review, command_id: crypto.randomUUID(), answer};
      for (const field of fields) field.group.disabled = true;
    }
    try {
      const receipt = await api(path, staged);
      if (card.isConnected) {
        notice(receipt.state === "queued" ? "Background answer queued." : "Answer recorded.");
        send.remove();
      }
    } catch (error) {
      if (card.isConnected) {
        send.textContent = "Retry the same answer";
        notice(error.message);
      }
    }
  });
  card.append(send);
}

const pauseWrites = new Set();
const pauseLabels = {
  queued: "Pause queued. Wairu is settling the active step.",
  paused: "Turn paused. Resume from the owning terminal or editor.",
  resumed: "The owner resumed this turn.",
  superseded: "This turn finished before the pause took effect.",
};

function renderPause(page, turn, generation) {
  const slot = byId("turn-pause");
  const storageKey = "wairu.pause." + turn;
  const stored = page.pause_control ? sessionStorage.getItem(storageKey) : null;
  const writing = pauseWrites.has(turn);
  const review = page.pause?.review;
  const label = pauseLabels[page.pause?.state];
  const key = JSON.stringify([generation, label, stored, review, writing]);
  if (slot.dataset.key === key) return;
  slot.dataset.key = key;
  slot.replaceChildren();
  if (label) slot.append(element("p", label));
  if (writing) {
    slot.append(element("p", "Requesting pause."));
  } else if (review || stored) {
    slot.append(button(stored ? "Retry the same pause" : "Pause turn", async () => {
      const saved = stored ? JSON.parse(stored) : {...review, command_id: crypto.randomUUID()};
      if (review?.at === saved.at) saved.tag = review.tag;
      sessionStorage.setItem(storageKey, JSON.stringify(saved));
      pauseWrites.add(turn);
      try {
        const receipt = await api(code(turn, "pause"), saved);
        sessionStorage.removeItem(storageKey);
        if (state.generation === generation) notice(pauseLabels[receipt.state]);
      } catch (error) {
        if (error.status >= 400 && error.status < 500 && error.status !== 401) sessionStorage.removeItem(storageKey);
        if (state.generation === generation) notice(error.message);
      } finally {
        pauseWrites.delete(turn);
      }
      if (state.generation === generation) await pollTurn().catch(() => status("Disconnected"));
    }));
  }
  slot.hidden = slot.childElementCount === 0;
}

const steeringWrites = new Set();
const steeringKey = turn => "wairu.steering." + turn;
const steeringLabels = {
  queued: "Correction queued for the next eligible model step.",
  admitted: "Correction included in the model request.",
  delivered: "Correction delivered.",
  unconfirmed: "Correction delivery could not be confirmed.",
  undelivered: "Turn ended before the correction was delivered.",
  rejected: "Correction rejected.",
};

function renderSteering() {
  const {turn, steeringControl, steeringReview} = state;
  const saved = steeringControl ? JSON.parse(sessionStorage.getItem(steeringKey(turn))) : null;
  const writing = steeringWrites.has(turn);
  const pending = saved?.pending;
  const input = byId("steering-text");
  const send = byId("steering-send");
  if (pending) input.value = pending.text;
  input.readOnly = Boolean(pending);
  send.disabled = writing || (!steeringReview && !pending);
  send.textContent = pending && !writing ? "Retry the same correction" : "Send correction";
  const label = writing ? "Sending correction." : pending ? "Correction receipt unavailable. Retry this submission." :
    steeringLabels[saved?.receipt?.state];
  const feedback = byId("steering-status");
  if (feedback.textContent !== (label || "")) feedback.textContent = label || "";
  feedback.hidden = !label;
  byId("steering-form").hidden = !steeringReview && !pending;
  byId("turn-steering").hidden = !steeringControl || (byId("steering-form").hidden && !label);
  return saved?.receipt;
}

async function pollSteering(page, turn, generation) {
  state.steeringControl = page.steering_control === true;
  state.steeringReview = page.steering;
  const receipt = renderSteering();
  if (!receipt || !["queued", "admitted"].includes(receipt.state)) return;
  const latest = await api(code(turn, "steering/" + receipt.command_id));
  const saved = JSON.parse(sessionStorage.getItem(steeringKey(turn)));
  if (saved?.receipt?.command_id === receipt.command_id) {
    sessionStorage.setItem(steeringKey(turn), JSON.stringify({receipt: latest}));
    if (state.generation === generation) renderSteering();
  }
}

byId("steering-form").addEventListener("submit", async event => {
  event.preventDefault();
  const {turn, generation, steeringReview, steeringControl} = state;
  if (!steeringControl || steeringWrites.has(turn) || document.body.classList.contains("offline")) return;
  const key = steeringKey(turn);
  const existing = JSON.parse(sessionStorage.getItem(key));
  let pending = existing?.pending;
  const input = byId("steering-text");
  if (!pending) {
    if (!steeringReview) return;
    const {at, tag, max_bytes} = steeringReview;
    const text = input.value;
    if (!text.trim() || text.includes("\0") || new TextEncoder().encode(text).length > max_bytes) {
      notice("Enter a correction with up to " + max_bytes + " UTF-8 bytes.");
      return;
    }
    pending = {at, tag, text, command_id: crypto.randomUUID()};
    sessionStorage.setItem(key, JSON.stringify({pending}));
  }
  steeringWrites.add(turn);
  renderSteering();
  try {
    const receipt = await api(code(turn, "steering"), pending);
    sessionStorage.setItem(key, JSON.stringify({receipt}));
    if (state.generation === generation) {
      input.value = "";
      notice();
    }
  } catch (error) {
    if (error.status >= 400 && error.status < 500 && error.status !== 401) {
      if (existing?.receipt) sessionStorage.setItem(key, JSON.stringify(existing));
      else sessionStorage.removeItem(key);
    }
    if (state.generation === generation) notice(error.message);
  } finally {
    steeringWrites.delete(turn);
    if (state.turn === turn) renderSteering();
  }
});

const promptWrites = new Set();
const promptKey = turn => "wairu.prompt." + turn;
const savedPrompt = turn => JSON.parse(sessionStorage.getItem(promptKey(turn)));
const promptLabels = {
  queued: "Prompt queued. Waiting for the owning client.",
  admitted: "Prompt admitted.",
  superseded: "Another turn superseded this prompt.",
  busy: "Wait for the current turn to settle.",
};

function renderPrompt() {
  const {turn, promptReceipts, promptTarget} = state;
  const saved = promptReceipts ? savedPrompt(turn) : null;
  const {pending, receipt} = saved || {};
  const writing = promptWrites.has(turn);
  const review = receipt?.state === "queued" || receipt?.state === "admitted" ? null : promptTarget?.review;
  const latest = promptTarget?.turn_id;
  const follow = receipt?.state === "admitted" ? receipt.turn_id : latest;
  const input = byId("prompt-text");
  if (pending) input.value = pending.text;
  input.readOnly = Boolean(pending);
  byId("prompt-form").hidden = !pending && !review;
  const send = byId("prompt-send");
  send.disabled = writing || (!pending && !review);
  send.textContent = pending && !writing ? "Check prompt receipt" : "Send prompt";
  const label = writing ? "Checking prompt submission." : pending ? "Prompt receipt unavailable." :
    promptLabels[receipt?.state || (!review && promptTarget?.state)];
  const feedback = byId("prompt-status");
  if (feedback.textContent !== (label || "")) feedback.textContent = label || "";
  feedback.hidden = !label;
  const open = byId("prompt-open");
  open.hidden = !follow || follow === turn || Boolean(pending);
  open.dataset.turn = follow || "";
  open.textContent = receipt?.state === "admitted" ? "Open admitted turn" : "Open latest turn";
  byId("turn-prompt").hidden = byId("prompt-form").hidden && feedback.hidden && open.hidden;
  return receipt;
}

async function pollPrompt(page, turn, generation) {
  state.promptReceipts = page.prompt_receipts === true;
  state.promptTarget = page.prompt_target;
  const receipt = renderPrompt();
  if (receipt?.state !== "queued" || promptWrites.has(turn)) return;
  const latest = await api(code(turn, "prompts/" + receipt.command_id));
  if (savedPrompt(turn)?.receipt?.command_id === receipt.command_id) {
    sessionStorage.setItem(promptKey(turn), JSON.stringify({receipt: latest}));
    if (state.generation === generation) renderPrompt();
  }
}

byId("prompt-open").addEventListener("click", event =>
  openRecord(event.currentTarget.dataset.turn).catch(error => notice(error.message)));

byId("prompt-form").addEventListener("submit", async event => {
  event.preventDefault();
  const {turn, generation, promptReceipts, promptTarget} = state;
  if (!promptReceipts || promptWrites.has(turn) || document.body.classList.contains("offline")) return;
  const input = byId("prompt-text");
  const key = promptKey(turn);
  const saved = savedPrompt(turn);
  const pending = saved?.pending;
  const review = promptTarget?.review;
  if (!pending && (!review || ["queued", "admitted"].includes(saved?.receipt?.state))) return;
  const text = pending?.text ?? input.value;
  if (!pending && (!text.trim() || text.includes("\0") || new TextEncoder().encode(text).length > review.max_bytes)) {
    notice("Enter a prompt with up to " + review.max_bytes + " UTF-8 bytes.");
    return;
  }
  const submission = pending || {at: review.at, text, command_id: crypto.randomUUID()};
  sessionStorage.setItem(key, JSON.stringify({pending: submission}));
  promptWrites.add(turn);
  renderPrompt();
  try {
    const receipt = pending
      ? await api(code(turn, "prompts/" + pending.command_id), {at: pending.at, text})
      : await api(code(turn, "prompts"), {...submission, tag: review.tag});
    sessionStorage.setItem(key, JSON.stringify({receipt}));
    if (state.generation === generation) {
      input.value = receipt.state === "superseded" ? text : "";
      notice();
    }
  } catch (error) {
    const missingOnReadOnly = pending && error.status === 404 && !state.promptTarget?.review;
    if (error.status >= 400 && error.status < 500 && error.status !== 401 && !missingOnReadOnly) {
      if (saved?.receipt) sessionStorage.setItem(key, JSON.stringify(saved));
      else sessionStorage.removeItem(key);
      if (state.generation === generation && pending && error.status === 404) {
        notice("No receipt found. Review the current turn and send again if needed.");
      } else if (state.generation === generation) notice(error.message);
    } else if (state.generation === generation) notice(error.message);
  } finally {
    promptWrites.delete(turn);
    if (state.turn === turn) renderPrompt();
  }
});

async function pollTurn() {
  const {turn, cursor, generation} = state;
  if (!turn) return;
  const page = await api(turnPath(turn) + (cursor === null ? "" : "?after=" + cursor));
  if (state.generation !== generation || state.cursor !== cursor) return;
  state.start ??= page.after;
  state.cursor = page.next_after;
  state.control = page.control;
  const darwin = page.engine === "darwin";
  byId("views").querySelector('[data-view="plan"]').hidden = darwin || state.shared === true;
  byId("views").querySelector('[data-view="jobs"]').hidden = state.shared === true || !page.jobs_view;
  byId("views").querySelector('[data-view="recovery"]').hidden = !page.provider_recovery;
  if (byId("views").querySelector('button[hidden][aria-pressed="true"]')) await showView("transcript");
  if (state.generation !== generation) return;
  byId("earlier").hidden = state.start === 0;
  const presence = page.owner_active === true ? "owner active" : page.owner_active === false ? "owner offline" : "";
  byId("turn-state").textContent = safe([darwin ? "Darwin" : "", page.turn_state, "through #" + page.through_seq,
    presence, page.local_review ? "Approval in the owning client" : ""].filter(Boolean).join(" · "));
  renderPause(page, turn, generation);
  byId("records").append(...page.records.map(row => eventRow(row, turn)));
  const reviewPath = darwin ? "darwin-approvals/" : "approvals/";
  approvals(page.pending.map(row => ({label: row.tool + " · #" + row.seq, path: code(turn, reviewPath + row.request_id)})));
  updateShareTarget();
  renderLive(page.live);
  await pollSteering(page, turn, generation);
  if (state.generation !== generation) return;
  await pollPrompt(page, turn, generation);
  if (state.generation !== generation) return;
  if (page.question_view) await pollQuestions(turn, generation);
}

async function earlier() {
  const {turn, start, generation} = state;
  if (!start) return;
  const first = Math.max(0, start - 60);
  const rows = [];
  let next = first;
  while (next < start) {
    const page = await api(turnPath(turn) + "?after=" + next + "&through=" + start);
    if (state.generation !== generation || state.start !== start) return;
    rows.push(...page.records.map(row => eventRow(row, turn)));
    if (page.next_after <= next) throw Error("Transcript cursor did not advance.");
    next = page.next_after;
  }
  state.start = first;
  byId("records").prepend(...rows);
  byId("earlier").hidden = first === 0;
}

function markSelection() {
  for (const node of byId("turns").querySelectorAll("button")) {
    node.setAttribute("aria-current", String(node.dataset.turn === (state.turn || state.run || state.catalog?.id)));
  }
}

function selectRecord(id) {
  const workflow = state.scope === "workflows";
  const deliverable = state.scope === "deliverables";
  Object.assign(state, {turn: workflow || deliverable ? null : id, run: workflow ? id : null, catalog: null, cursor: null, start: null,
    generation: state.generation + 1});
  byId("records").replaceChildren();
  const list = byId("workflow-steps");
  list.replaceChildren();
  delete list.dataset.key;
  byId("workflow-source").replaceChildren();
  byId("workflow-timeline").replaceChildren();
  byId("workflow-timeline").hidden = true;
  byId("earlier").hidden = true;
  byId("turn-state").textContent = "";
  byId("turn-pause").hidden = true;
  byId("turn-pause").replaceChildren();
  state.steeringControl = false;
  state.steeringReview = null;
  byId("steering-text").value = "";
  renderSteering();
  state.promptReceipts = false;
  state.promptTarget = null;
  byId("prompt-text").value = "";
  renderPrompt();
  byId("views").hidden = workflow || !id;
  byId("views").querySelector('[data-view="recovery"]').hidden = true;
  byId("workflow-views").hidden = !workflow || !id;
  byId("selection").textContent = id || (deliverable ? "Select a deliverable catalog" : workflow ? "Select a workflow" : "Select a recorded turn");
  const search = id ? "?" + (workflow ? "workflow" : "turn") + "=" + id : "";
  history.replaceState(null, "", location.pathname + search);
  markSelection();
  updateShareTarget();
  clearShareLink();
  notice();
  approvals([]);
  state.questionAfter = 0;
  state.questionThrough = null;
  byId("questions").hidden = true;
  byId("question-list").replaceChildren();
  delete byId("question-list").dataset.key;
  byId("question-detail").replaceChildren();
  renderLive(null);
  showView(id ? workflow ? "steps" : "transcript" : null);
}

async function openRecord(value) {
  const id = value.toLowerCase().replaceAll("-", "");
  if (!/^[0-9a-f]{32}$/.test(id)) throw Error("Enter a recorded ID.");
  if (state.scope === "deliverables") {
    const kind = byId("catalog-kind").value;
    if (!kind) throw Error("Select a producer for this catalog ID.");
    await openCatalog(kind, id);
    return;
  }
  selectRecord(id);
  await pollSelection();
}

function selectScope(scope) {
  state.scope = scope;
  for (const node of byId("scopes").querySelectorAll("button")) {
    node.setAttribute("aria-pressed", String(node.dataset.scope === scope));
  }
  const workflow = scope === "workflows";
  const deliverable = scope === "deliverables";
  byId("turn-heading").textContent = deliverable ? "Retained catalogs" : workflow ? "Recent workflows" : "Recorded turns";
  byId("record-label").textContent = deliverable ? "Open by catalog ID" : workflow ? "Open by workflow ID" : "Open by turn ID";
  byId("catalog-controls").hidden = !deliverable;
  state.catalogBefore = null;
  byId("turn-id").value = "";
  byId("turns").replaceChildren();
  delete byId("turns").dataset.key;
  selectRecord(null);
}

async function openCatalog(kind, id, label) {
  selectRecord(null);
  state.catalog = {kind, id};
  state.control = false;
  markSelection();
  byId("selection").textContent = safe(label || kind + " deliverables");
  byId("turn-state").textContent = id;
  history.replaceState(null, "", location.pathname + "?catalog=" + kind + ":" + id);
  await showView("artifacts");
}

async function listDeliverables(before = state.catalogBefore) {
  const kind = byId("catalog-kind").value;
  const {generation} = state;
  const params = new URLSearchParams();
  if (kind) params.set("kind", kind);
  if (before) params.set("before", before);
  const result = await api("deliverables?" + params);
  if (state.scope !== "deliverables" || kind !== byId("catalog-kind").value) return;
  state.catalogBefore = before;
  state.control = false;
  const list = byId("turns");
  const key = JSON.stringify([before, kind, result]);
  if (list.dataset.key !== key) {
    list.replaceChildren(...result.catalogs.map(row => {
      const entry = element("li");
      const select = button(row.label || row.kind, () => openCatalog(row.kind, row.catalog_id, row.label));
      select.dataset.turn = row.catalog_id;
      select.append(element("small", row.kind + " · " + row.count + (row.count === 1 ? " artifact" : " artifacts")));
      entry.append(select);
      return entry;
    }));
    const pages = byId("catalog-pages");
    pages.replaceChildren();
    if (before) pages.append(button("Most recent", () => listDeliverables(null)));
    if (result.next_before != null) pages.append(button("Older catalogs", () => listDeliverables(result.next_before)));
    list.dataset.key = key;
  }
  markSelection();
  if (!state.catalog && generation === state.generation && result.catalogs.length) {
    const first = result.catalogs[0];
    await openCatalog(first.kind, first.catalog_id, first.label);
  }
}

function renderLive(snapshot) {
  const live = byId("live");
  const progress = snapshot?.tool_progress;
  const active = snapshot?.state === "streaming" || snapshot?.state === "unavailable";
  live.hidden = !active && !progress;
  const heading = byId("live-heading");
  const offset = byId("live-offset");
  const text = byId("live-text");
  offset.hidden = !active || !snapshot.offset;
  offset.textContent = offset.hidden ? "" : "Showing live text from byte " + snapshot.offset;
  if (progress) {
    const value = progress.total == null ? progress.progress : progress.progress + " / " + progress.total;
    heading.textContent = safe(progress.name + " · " + value);
  } else if (active) {
    heading.textContent = snapshot.state === "streaming" && snapshot.text
      ? "Live model output · request #" + snapshot.attempt_seq : "Waiting for model output · request #" + snapshot.attempt_seq;
  } else {
    heading.textContent = "";
  }
  const visible = active && snapshot.text ? safe(snapshot.text) : "";
  if (text.textContent !== visible) text.textContent = visible;
  text.hidden = !visible;
}

async function pollSelection() {
  if (state.scope === "workflows") await pollWorkflow();
  else await pollTurn();
}

function structuredDetails(label, value) {
  const block = element("details");
  block.append(element("summary", label), element("pre", JSON.stringify(value, null, 2)));
  return block;
}

async function pollWorkflow() {
  const {run, generation} = state;
  if (!run) return;
  const graph = await api(runPath(run));
  if (generation !== state.generation) return;
  state.control = graph.control;
  updateShareTarget();
  byId("selection").textContent = safe(graph.plan.ritual);
  byId("turn-state").textContent = safe(pretty(graph.state) + " · through #" + graph.through_seq);
  const source = byId("workflow-source");
  if (!source.firstChild) {
    source.append(element("small", run + " · concurrency " + graph.plan.jobs));
    if (graph.coding_turn) source.append(button("Open originating turn", async () => {
      selectScope("turns");
      await openRecord(graph.coding_turn.id);
      await listWorkspace();
    }));
  }
  const pending = graph.plan.steps.filter(item => graph.steps[item.id].state === "awaiting_approval")
    .map(item => ({label: item.id + " · " + item.tool,
      path: stepPath(run, item.id) + "/approvals/" + graph.steps[item.id].approval}));
  approvals(pending);
  const list = byId("workflow-steps");
  const key = JSON.stringify([graph.plan.sha256, graph.steps]);
  if (key === list.dataset.key) return;
  const expanded = new Set([...list.querySelectorAll("[open][data-detail]")].map(node => node.dataset.detail));
  list.replaceChildren(...graph.plan.steps.map(spec => {
    const row = workflowStep(run, spec, graph.steps[spec.id]);
    for (const detail of row.querySelectorAll("[data-detail]")) detail.open = expanded.has(detail.dataset.detail);
    return row;
  }));
  list.dataset.key = key;
}

function workflowStep(run, spec, record) {
  const parent = record.map_step || record.program_step;
  const row = element("li", undefined, parent ? "event child-step" : "event");
  const header = element("header");
  header.append(element("strong", spec.id), element("span", pretty(record.state)), element("small", spec.tool));
  row.append(header);
  if (spec.needs.length) row.append(element("p", "Depends on " + spec.needs.join(", ")));
  if (parent) row.append(element("p", "Child of " + parent + (record.path ? " · " + record.path : "")));
  if (record.reason) row.append(element("p", record.reason));
  if (record.artifact) row.append(element("p", record.artifact.label + " · " + record.artifact.retained_bytes + " bytes"));
  if (record.export_names) row.append(element("small", "Exports " + record.export_names.join(", ")));
  if (record.model_activity) {
    const model = structuredDetails("Model activity", record.model_activity);
    model.dataset.detail = spec.id + "/model";
    row.append(model);
  }
  const members = record.live_roster?.members || record.service?.members;
  if (members?.length) {
    const list = element("ul");
    for (const worker of members) {
      const workerStatus = ["#" + worker.ordinal, worker.item, pretty(worker.state), worker.confirmed_reads + " reads"];
      const item = element("li", workerStatus.join(" · "));
      if (worker.summary) item.append(element("p", worker.summary));
      list.append(item);
    }
    const roster = element("details");
    roster.dataset.detail = spec.id + "/roster";
    roster.append(element("summary", "Workers · " + members.length), list);
    row.append(roster);
  }
  const council = spec.tool === "council.review";
  if ((council || spec.tool === "swarm.review") && record.call_id
      && (record.service || record.live_roster || record.state === "running")) {
    const actions = element("div", undefined, "row");
    actions.append(button(council ? "Council timeline" : "Swarm timeline",
      () => showWorkflowTimeline(run, spec.id, record.call_id)));
    row.append(actions);
  }
  return row;
}

async function showWorkflowTimeline(run, step, child) {
  const target = byId("workflow-timeline");
  const panel = element("div", undefined, "panel");
  target.replaceChildren(panel);
  target.hidden = false;
  panel.append(element("h3", step + " timeline"), element("p", "Loading"));
  const timeline = await api(stepPath(run, step) + "/children/" + child);
  if (!panel.isConnected) return;
  const header = element("div", undefined, "row");
  header.append(element("h3", step + " timeline"), button("Refresh timeline", () => showWorkflowTimeline(run, step, child)),
    button("Close timeline", () => { target.hidden = true; target.replaceChildren(); }));
  const raw = timeline.report;
  panel.replaceChildren(header, element("p", "Committed through #" + raw.journal_tail));
  for (const [label, items] of [["Council events", raw.events], ["Batch events", raw.batch_events],
                               ["Worker events", raw.worker_events], ["Board events", raw.tower_events]]) {
    if (items?.length) panel.append(structuredDetails(label + " · " + items.length, items));
  }
  target.scrollIntoView({block: "nearest"});
}

async function showDiff(panel, turn, operation, page = 1) {
  const query = "?page=" + page + (operation ? "&operation=" + operation : "");
  const result = await api(code(turn, "diff") + query);
  if (!panel.isConnected) return;
  panel.replaceChildren();
  if (!result.operations.length) {
    panel.append(element("p", "No recorded file edits."));
    return;
  }
  const current = result.selected;
  const select = element("select");
  select.setAttribute("aria-label", "Recorded edit operation");
  for (const row of result.operations) {
    const option = element("option", "#" + row.operation + " · " + row.tool + " · " + row.state);
    option.value = row.operation;
    select.append(option);
  }
  select.value = current.operation;
  select.addEventListener("change", () => showDiff(panel, turn, select.value).catch(error => notice(error.message)));
  const actions = element("div", undefined, "row");
  actions.append(select);
  if (current.page > 1) actions.append(button("Previous", () => showDiff(panel, turn, current.operation, page - 1)));
  if (page < current.page_count) actions.append(button("Next", () => showDiff(panel, turn, current.operation, page + 1)));
  actions.append(element("small", "Page " + page + " / " + current.page_count));
  panel.append(actions, ...current.files.map(file => element("p", file.path + " · " + file.state)),
    current.reviewed_diff == null ? element("p", "No reviewed patch for this operation.") : element("pre", current.reviewed_diff));
}

async function followJobOutput(container, load, updateJob, {poll_ms, max_chars}) {
  const progress = element("p", "Waiting for output");
  const gapNote = element("p");
  gapNote.hidden = true;
  const pre = element("pre");
  pre.tabIndex = 0;
  container.replaceChildren(progress, gapNote, pre);
  let decoder = new TextDecoder();
  let offset = 0;
  let text = "";
  let clipped = false;
  const wait = () => new Promise(resolve => setTimeout(resolve, poll_ms));
  while (token && container.isConnected) {
    let page;
    try {
      page = await load(offset);
    } catch (error) {
      if (!container.isConnected || !token) return;
      if (error.status && error.status < 500) {
        progress.textContent = safe(error.message);
        return;
      }
      progress.textContent = `Waiting for the host · byte ${offset.toLocaleString()}`;
      await wait();
      continue;
    }
    if (!container.isConnected) return;
    updateJob(page.job);
    const final = page.next_offset === page.total_bytes && !["queued", "running", "stopping"].includes(page.job.state);
    if (page.gap) {
      decoder = new TextDecoder();
      const [start, end] = page.gap;
      const gap = `Bytes ${start.toLocaleString()} to ${end.toLocaleString()} are unavailable.`;
      gapNote.textContent = gap;
      gapNote.hidden = false;
      if (text) text += `\n[${gap}]\n`;
    }
    const next = safe(decoder.decode(bytes(page.base64), {stream: !final}));
    if (next || page.gap) {
      const nearEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 4;
      text += next;
      const excess = text.length - max_chars;
      if (excess > 0) {
        const start = text.charCodeAt(excess);
        text = text.slice(excess + (start >= 0xdc00 && start <= 0xdfff ? 1 : 0));
        clipped = true;
      }
      pre.textContent = (clipped ? "[Earlier text omitted from this view]\n" : "") + text;
      if (nearEnd) pre.scrollTop = pre.scrollHeight;
    }
    offset = page.next_offset;
    progress.textContent = `${pretty(page.job.state)} · byte ${offset.toLocaleString()} of ${page.total_bytes.toLocaleString()}`;
    if (final) return;
    if (offset === page.total_bytes) await wait();
  }
}

async function showJobs(panel, turn) {
  const {jobs} = await api(code(turn, "jobs"));
  const list = element("ul", undefined, "list");
  const output = element("div");
  const summary = row => [row.label || row.id.slice(0, 12), row.state.replaceAll("_", " "),
    row.attachment, Number.isInteger(row.returncode) ? "exit " + row.returncode : null].filter(Boolean).join(" · ");
  for (const job of jobs) {
    const line = element("li", undefined, "row");
    const detail = element("span", summary(job));
    line.append(detail);
    for (const stream of ["stdout", "stderr"]) line.append(button(stream, async () => {
      const range = element("div");
      output.replaceChildren(element("h3", stream), range);
      await followJobOutput(range,
        offset => api(code(turn, "jobs/" + job.id) + "?stream=" + stream + "&offset=" + offset),
        row => { detail.textContent = safe(summary(row)); }, state.jobOutput);
    }));
    list.append(line);
  }
  panel.replaceChildren(jobs.length ? list : element("p", "No recorded jobs."), output);
}

const mediaExtensions = new Map([
  ["image/png", ".png"], ["image/jpeg", ".jpg"], ["image/gif", ".gif"], ["image/webp", ".webp"],
  ["audio/wav", ".wav"], ["audio/mpeg", ".mp3"], ["audio/ogg", ".ogg"], ["audio/flac", ".flac"],
]);
const documentTags = new Set([
  "p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "ul", "ol", "li", "table", "thead", "tbody",
  "tr", "th", "td", "strong", "em", "a", "pre", "code", "br", "hr",
]);
let mediaPreviewUrl;

function clearMediaPreview() {
  if (mediaPreviewUrl) URL.revokeObjectURL(mediaPreviewUrl);
  mediaPreviewUrl = null;
}

function renderMarkdown(container, nodes) {
  const article = element("article", undefined, "artifact-document");
  const stack = [article];
  for (const item of nodes) {
    if (item.nesting === -1) {
      if (stack.length > 1 && stack.at(-1).localName === item.tag) stack.pop();
    } else if (documentTags.has(item.tag)) {
      const node = element(item.tag, item.text);
      if (node.localName === "a" && item.href) {
        try {
          const href = new URL(item.href);
          if (["http:", "https:"].includes(href.protocol) && !href.username && !href.password) {
            node.href = href.href;
            node.rel = "noopener noreferrer";
            node.target = "_blank";
          }
        } catch (_) {
          // Unrecognized links retain their text.
        }
      }
      if (node.localName === "ol" && Number.isSafeInteger(item.start)) node.start = item.start;
      stack.at(-1).append(node);
      if (item.nesting === 1) stack.push(node);
    } else if (item.text !== undefined) {
      stack.at(-1).append(document.createTextNode(safe(item.text)));
    }
  }
  if (!article.hasChildNodes()) article.append(element("p", "Empty artifact."));
  container.replaceChildren(article);
}

async function artifactBlob(path, record, preview = false) {
  const response = await responseFor(path + "/content?expected=" + record.sha256 + (preview ? "&preview=1" : ""),
    undefined, "GET", 300000);
  if (response.headers.get("X-Wairu-Artifact-SHA256") !== record.sha256
      || response.headers.get("Content-Length") !== String(record.retained_bytes)) {
    throw Error("The retained artifact differs from its catalog receipt.");
  }
  const type = preview ? response.headers.get("X-Wairu-Preview-Type") : "application/octet-stream";
  if (preview && (type !== record.media_type || !mediaExtensions.has(type))) throw Error("This media preview could not be verified.");
  const data = await response.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  const digest = Array.from(hash, value => value.toString(16).padStart(2, "0")).join("");
  if (digest !== record.sha256 || data.byteLength !== record.retained_bytes) throw Error("Artifact transfer failed its final digest check.");
  return new Blob([data], {type});
}

function downloadArtifact(blob, record) {
  const extension = mediaExtensions.get(record.media_type) || ({"text/markdown": ".md", "text/plain": ".txt",
    "application/json": ".json", "application/pdf": ".pdf"})[record.media_type] || ".bin";
  const name = (record.label || "").replace(/[^\p{L}\p{N} ._-]+/gu, "-").trim().replace(/^[.]+|[.]+$/g, "").slice(0, 100);
  const base = name || "artifact-" + record.artifact_id.slice(0, 12);
  const link = element("a");
  link.href = URL.createObjectURL(blob);
  link.download = base.toLowerCase().endsWith(extension) ? base : base + extension;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

async function inspectArtifact(output, path, record, name) {
  clearMediaPreview();
  const controls = element("div", undefined, "row");
  const view = element("div", undefined, "artifact-view");
  output.replaceChildren(element("h3", name), controls, view);
  let revision = 0;
  const openBytes = () => {
    revision++;
    clearMediaPreview();
    return rangeReader(view, offset => api(path + "?expected=" + record.sha256 + "&offset=" + offset),
      {binary: !/^(text\/|application\/(json|xml))/.test(record.media_type || "")});
  };
  const markdown = record.media_type === "text/markdown" && record.retained_bytes <= 128 * 1024;
  const media = mediaExtensions.has(record.media_type) && record.retained_bytes <= 20 * 1024 * 1024;
  const preview = async () => {
    const loading = ++revision;
    clearMediaPreview();
    view.replaceChildren(element("p", "Verifying artifact"));
    try {
      if (markdown) {
        const document = await api(path + "/document?expected=" + record.sha256);
        if (document.sha256 !== record.sha256) throw Error("The document differs from its reviewed digest.");
        if (view.isConnected && loading === revision) renderMarkdown(view, document.elements);
      } else {
        const blob = await artifactBlob(path, record, true);
        if (!view.isConnected || loading !== revision) return;
        const mediaNode = element(blob.type.startsWith("image/") ? "img" : "audio");
        if (mediaNode.localName === "img") mediaNode.alt = name;
        else mediaNode.controls = true;
        mediaNode.addEventListener("error", () => {
          if (!mediaNode.isConnected) return;
          clearMediaPreview();
          view.replaceChildren(element("p", "Your browser could not decode this media. Open the verified bytes or download it."));
        });
        mediaPreviewUrl = URL.createObjectURL(blob);
        mediaNode.src = mediaPreviewUrl;
        view.replaceChildren(mediaNode);
      }
    } catch (error) {
      if (view.isConnected && loading === revision) view.replaceChildren(element("p", error.message));
    }
  };
  if (markdown || media) controls.append(button("Preview", preview));
  controls.append(button("View verified bytes", openBytes), button("Download", async () => {
    const blob = await artifactBlob(path, record);
    if (token && view.isConnected) downloadArtifact(blob, record);
  }));
  if (markdown || media) await preview();
  else await openBytes();
}

async function showArtifacts(panel, scopePath, after = 0, through) {
  clearMediaPreview();
  const query = "?after=" + after + (through ? "&through=" + through : "");
  const path = scopePath + "/artifacts";
  const page = await api(path + query);
  const list = element("ul", undefined, "list");
  const output = element("div");
  for (const record of page.artifacts) {
    const line = element("li", undefined, "row");
    const name = record.label || record.artifact_id.slice(0, 12);
    const open = button(name, () => inspectArtifact(output, path + "/" + record.artifact_id, record, name));
    open.disabled = record.state !== "available";
    line.append(open, element("small", record.retained_bytes + " bytes · " + record.state));
    list.append(line);
  }
  panel.replaceChildren(page.artifacts.length ? list : element("p", "No retained artifacts."));
  const actions = element("div", undefined, "row");
  if (after) actions.append(button("First page", () => showArtifacts(panel, scopePath, 0, page.through_seq)));
  if (page.next_after != null) actions.append(button("Next artifacts",
    () => showArtifacts(panel, scopePath, page.next_after, page.through_seq)));
  panel.append(actions, output);
}

async function showProviderRecovery(panel, turn) {
  const path = code(turn, "provider-retry");
  const view = await api(path);
  if (!panel.isConnected) return;
  const facts = [view.route, view.attempt && `Model attempt ${view.attempt}`, view.phase,
    view.step && `Step ${view.step}`, view.attempt_sequence && `Attempt #${view.attempt_sequence}`,
    `Reviewed through #${view.through_seq}`].filter(Boolean);
  panel.replaceChildren(element("h3", view.status), element("p", facts.join(" · ")));
  if (view.authorization_sequence) {
    const timeout = view.http_read_timeout ? ` · ${view.http_read_timeout}s read timeout` : "";
    panel.append(element("p", `Resend authorized at #${view.authorization_sequence}${timeout}. Resume from the owning client.`));
  }
  if (!view.control) return;
  const storageKey = "wairu.provider-retry." + turn;
  const actions = element("div", undefined, "row approval-actions");
  panel.append(actions);
  const saved = sessionStorage.getItem(storageKey);
  const reviews = view.reviews || {};

  async function authorize(proof) {
    sessionStorage.setItem(storageKey, JSON.stringify(proof));
    actions.replaceChildren(element("p", "Recording resend authorization."));
    try {
      const receipt = await api(path, proof);
      sessionStorage.removeItem(storageKey);
      if (panel.isConnected) {
        const timeout = receipt.http_read_timeout ? ` · ${receipt.http_read_timeout}s read timeout` : "";
        actions.replaceChildren(element("p", `Resend authorized at #${receipt.sequence}${timeout}. Resume from the owning client.`));
      }
    } catch (error) {
      if (error.status >= 400 && error.status < 500 && error.status !== 401) {
        sessionStorage.removeItem(storageKey);
        actions.replaceChildren(element("p", "Refresh the review before authorizing again."));
      } else {
        actions.replaceChildren(button("Retry the same authorization", () => authorize(proof)));
      }
      if (panel.isConnected) notice(error.message);
    }
  }

  if (saved) {
    const proof = JSON.parse(saved);
    const review = reviews[proof.http_read_timeout === undefined ? "plain" : "timeout"];
    if (review?.at === proof.at) proof.tag = review.tag;
    actions.append(button("Retry the same authorization", () => authorize(proof)));
    return;
  }
  if (reviews.plain) actions.append(button("Authorize one resend", () => authorize(reviews.plain)));
  if (reviews.timeout) {
    const label = element("label", "Read timeout in seconds");
    const input = element("input");
    input.type = "number";
    input.min = "1";
    input.max = "2147483647";
    input.step = "1";
    input.required = true;
    label.append(input);
    actions.append(label, button("Authorize with read timeout", async () => {
      if (!input.reportValidity()) return;
      await authorize({...reviews.timeout, http_read_timeout: input.valueAsNumber});
    }));
  }
}

async function showView(view) {
  clearMediaPreview();
  for (const node of document.querySelectorAll("#views button, #workflow-views button")) {
    node.setAttribute("aria-pressed", String(node.dataset.view === view));
  }
  byId("transcript").hidden = view !== "transcript";
  byId("workflow").hidden = view !== "steps";
  const inspector = byId("inspector");
  inspector.hidden = !view || view === "transcript" || view === "steps";
  if (inspector.hidden) {
    inspector.replaceChildren();
    return;
  }
  const turn = state.turn;
  const header = element("div", undefined, "row");
  const panel = element("div", undefined, "panel");
  header.append(button("Refresh", () => showView(view)));
  inspector.replaceChildren(header, panel);
  panel.append(element("p", "Loading"));
  try {
    if (view === "plan") {
      const plan = await api(code(turn, "plan"));
      panel.replaceChildren(element("h3", plan.state + (plan.revision ? " · Revision " + plan.revision : "")));
      if (plan.markdown) panel.append(element("pre", plan.markdown));
      if (plan.criteria?.length) {
        const criteria = element("ul");
        for (const item of plan.criteria) criteria.append(element("li", item.description + " · " + item.checks.join(", ")));
        panel.append(criteria);
      }
    }
    if (view === "diff") await showDiff(panel, turn);
    if (view === "jobs") await showJobs(panel, turn);
    if (view === "recovery") await showProviderRecovery(panel, turn);
    if (view === "artifacts") {
      const scopePath = state.catalog ? catalogPath(state.catalog.kind, state.catalog.id) : state.run ? runPath(state.run) : turnPath(turn);
      await showArtifacts(panel, scopePath);
    }
  } catch (error) {
    panel.replaceChildren(element("p", error.message));
  }
}

byId("open-turn").addEventListener("submit", event => {
  event.preventDefault();
  openRecord(byId("turn-id").value.trim()).catch(error => notice(error.message));
});
byId("scopes").addEventListener("click", event => {
  const scope = event.target.dataset.scope;
  if (scope && scope !== state.scope) {
    selectScope(scope);
    listWorkspace().catch(error => notice(error.message));
  }
});
for (const id of ["views", "workflow-views"]) {
  byId(id).addEventListener("click", event => {
    if (event.target.dataset.view) showView(event.target.dataset.view);
  });
}
byId("earlier").addEventListener("click", () => earlier().catch(error => notice(error.message)));
byId("catalog-kind").addEventListener("change", () => {
  selectRecord(null);
  listDeliverables(null).catch(error => notice(error.message));
});

function updateShareTarget() {
  const selected = state.turn || state.run;
  byId("share-target").textContent = selected ? (state.run ? "Workflow " : "Turn ") + selected.slice(0, 12) : "Select a record to share.";
  byId("create-share").disabled = !selected;
  const role = byId("share-role");
  role.querySelector('[value="controller"]').disabled = !state.control;
  if (!state.control) role.value = "observer";
}

function clearShareLink() {
  const target = byId("share-link");
  target.replaceChildren();
  delete target.dataset.grant;
  target.hidden = true;
}

function showShareLink(grant, url) {
  const target = byId("share-link");
  const label = element("label", "Share link");
  label.htmlFor = "new-share-link";
  const input = element("input");
  input.id = "new-share-link";
  input.readOnly = true;
  input.value = url;
  const copy = button("Copy link", async () => {
    input.select();
    if (navigator.clipboard) await navigator.clipboard.writeText(input.value);
  });
  target.replaceChildren(label, input, copy);
  target.dataset.grant = grant.id;
  target.hidden = false;
  input.select();
}

function showGrants(grants) {
  const list = byId("active-shares");
  list.replaceChildren(...grants.map(grant => {
    const row = element("li");
    const access = grant.role === "controller" ? "Reviewed approvals" : "Read only";
    const expiry = new Date(grant.expires_at * 1000).toLocaleString();
    row.append(element("p", access + " · " + grant.kind + " " + grant.record_id.slice(0, 12)),
      element("small", "Expires " + expiry), button("Revoke link", async () => {
        const result = await api("share/grants/" + grant.id, undefined, "DELETE");
        if (byId("share-link").dataset.grant === grant.id) clearShareLink();
        showGrants(result.grants);
        notice("Link revoked.");
      }));
    return row;
  }));
}

async function refreshGrants() {
  showGrants((await api("share/grants")).grants);
}

byId("share-panel").addEventListener("toggle", () => {
  if (byId("share-panel").open) refreshGrants().catch(error => notice(error.message));
});
byId("share-form").addEventListener("submit", async event => {
  event.preventDefault();
  const {run, turn, generation} = state;
  if (!run && !turn) return;
  byId("create-share").disabled = true;
  try {
    const result = await api("share/grants", {kind: run ? "workflow" : "turn", record_id: run || turn,
      role: byId("share-role").value, minutes: byId("share-minutes").valueAsNumber});
    if (generation === state.generation) showShareLink(result.grant, result.link);
    await refreshGrants();
  } catch (error) {
    notice(error.message);
  } finally {
    updateShareTarget();
  }
});

async function connectAccess() {
  const access = await api("access");
  state.jobOutput = access.job_output;
  byId("share-panel").hidden = !access.share_enabled;
  if (!access.scope) return;
  state.shared = true;
  document.body.classList.add("shared");
  byId("workspace-rail").hidden = true;
  byId("workspace").textContent = "Shared with you";
  byId("views").querySelector('[data-view="plan"]').hidden = true;
  byId("views").querySelector('[data-view="jobs"]').hidden = true;
  selectScope(access.scope.kind === "workflow" ? "workflows" : "turns");
  selectRecord(access.scope.record_id);
}

async function follow() {
  let ticks = 0;
  let access = false;
  while (token) {
    try {
      if (!access) {
        await connectAccess();
        access = true;
      }
      if (!state.shared && ticks % 5 === 0) await listWorkspace();
      await pollSelection();
      status(state.control ? "Connected · approval control" : "Connected · read-only");
      ticks++;
    } catch (error) {
      if (!token) break;
      status("Disconnected");
      ticks = 0;
    }
    await new Promise(resolve => setTimeout(resolve, 1500));
  }
}
const params = new URLSearchParams(location.search);
const [kind, catalog] = (params.get("catalog") || "").split(":");
if (token && producerKinds.has(kind) && /^[0-9a-f]{32}$/.test(catalog) && !params.has("workflow")) {
  selectScope("deliverables");
  openCatalog(kind, catalog).catch(error => notice(error.message));
} else {
  if (params.has("workflow")) selectScope("workflows");
  const fromLink = params.get(state.scope === "workflows" ? "workflow" : "turn");
  if (fromLink && /^[0-9a-f]{32}$/.test(fromLink)) selectRecord(fromLink);
}
if (!token) {
  status("Link required");
  notice("Open a Wairu companion link.");
}
follow();
