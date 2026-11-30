"use strict";

const byId = id => document.getElementById(id);
const tokenKey = "wairu.companion";
const fragment = location.hash.slice(1);
if (/^[0-9a-f]{64}$/.test(fragment)) {
  sessionStorage.setItem(tokenKey, fragment);
  history.replaceState(null, "", location.pathname);
}
const token = sessionStorage.getItem(tokenKey);
const state = {turn: null, view: "transcript", cursor: null, start: null, pending: [], control: false};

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

async function api(path, data) {
  if (!token) throw Error("Open the companion link printed by Wairu.");
  const headers = {Authorization: "Bearer " + token};
  const options = {headers, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(15000)};
  if (data !== undefined) {
    headers["Content-Type"] = "application/json";
    Object.assign(options, {method: "POST", body: JSON.stringify(data)});
  }
  const response = await fetch("/api/" + path, options);
  const reply = await response.json();
  if (!response.ok) throw Error(reply.error.message);
  return reply;
}

const turnPath = turn => "turns/" + turn;
const bytes = raw => Uint8Array.from(atob(raw), char => char.charCodeAt(0));
const status = text => byId("connection").textContent = text;
const code = (id, suffix) => turnPath(id) + "/" + suffix;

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
    "approval.requested": "Approval requested", "approval.decided": row.approved ? "Approved" : "Denied"};
  heading.append(element("strong", labels[row.kind] || row.kind.replace(".", " ")),
                 element("small", "#" + row.seq + (row.tool ? " · " + row.tool : "")));
  card.append(heading);
  if (row.text) {
    card.append(element("pre", row.text));
    if (new TextEncoder().encode(row.text).length < row.text_bytes) {
      const reading = element("div");
      card.append(button("Open full text", () => rangeReader(reading,
        offset => api(code(turn, "text/" + row.seq) + "?offset=" + offset))), reading);
    }
  }
  const facts = [row.state, row.error_code, row.required_check?.state].filter(Boolean);
  if (facts.length) card.append(element("p", facts.join(" · ")));
  return card;
}

async function listTurns() {
  const result = await api("turns");
  state.control = result.control;
  byId("workspace").textContent = result.workspace;
  const list = byId("turns");
  const key = JSON.stringify(result.streams.map(row => [row.id, row.created]));
  if (key !== list.dataset.key) {
    list.replaceChildren(...result.streams.map(row => {
      const item = element("li");
      const open = button(row.id.slice(0, 12), () => openTurn(row.id));
      open.dataset.turn = row.id;
      open.title = row.id;
      const date = new Date(row.created);
      if (!isNaN(date.valueOf())) open.append(element("small", date.toLocaleString()));
      item.append(open);
      return item;
    }));
    list.dataset.key = key;
  }
  for (const node of list.querySelectorAll("button")) node.setAttribute("aria-current", String(node.dataset.turn === state.turn));
  status(state.control ? "Connected · approval control" : "Connected · read-only");
  if (!state.turn && result.streams.length) await openTurn(result.streams[0].id);
}

function approvals(pending, turn) {
  const target = byId("approval-list");
  const key = JSON.stringify([turn, state.control, pending.map(row => row.request_id)]);
  byId("approvals").hidden = pending.length === 0;
  if (target.dataset.key === key) return;
  target.dataset.key = key;
  target.replaceChildren(...pending.map(row =>
    button(row.tool + " · #" + row.seq, () => reviewApproval(turn, row.request_id))));
  byId("approval-detail").replaceChildren();
}

async function reviewApproval(turn, id) {
  const target = byId("approval-detail");
  const marker = element("p", "Opening approval");
  target.replaceChildren(marker);
  const path = code(turn, "approvals/" + id);
  const offer = await api(path);
  if (state.turn !== turn || !marker.isConnected) return;
  const card = element("div");
  target.replaceChildren(card);
  if (offer.state !== "pending") {
    card.append(element("p", "This request is " + offer.state + "."));
    return;
  }
  card.append(element("pre", JSON.stringify(offer.arguments, null, 2)));
  if (offer.diff) card.append(element("pre", offer.diff));
  if (!offer.review) return;
  const choices = element("div", undefined, "row");
  for (const approved of [true, false]) {
    choices.append(button(approved ? "Approve this proposal" : "Deny this proposal", async () => {
      choices.replaceChildren(element("p", "Recording decision"));
      try {
        const receipt = await api(path, {...offer.review, approved});
        if (turn === state.turn) notice(receipt.approved ? "Approval recorded." : "Denial recorded.");
      } catch (error) {
        if (turn === state.turn) notice(error.message + " Check the transcript or reopen a pending approval.");
      } finally {
        choices.remove();
      }
      if (turn === state.turn) await pollTurn().catch(() => status("Disconnected"));
    }));
  }
  card.append(choices);
}

async function pollTurn() {
  const {turn, cursor} = state;
  if (!turn) return;
  const page = await api(turnPath(turn) + (cursor === null ? "" : "?after=" + cursor));
  if (state.turn !== turn || state.cursor !== cursor) return;
  state.start ??= page.after;
  state.cursor = page.next_after;
  byId("earlier").hidden = state.start === 0;
  byId("turn-state").textContent = safe(page.turn_state + " · through #" + page.through_seq);
  byId("records").append(...page.records.map(row => eventRow(row, turn)));
  approvals(page.pending, turn);
}

async function earlier() {
  const {turn, start} = state;
  if (!start) return;
  const first = Math.max(0, start - 60);
  const rows = [];
  let next = first;
  while (next < start) {
    const page = await api(turnPath(turn) + "?after=" + next + "&through=" + start);
    if (state.turn !== turn || state.start !== start) return;
    rows.push(...page.records.map(row => eventRow(row, turn)));
    if (page.next_after <= next) throw Error("Transcript cursor did not advance.");
    next = page.next_after;
  }
  state.start = first;
  byId("records").prepend(...rows);
  byId("earlier").hidden = first === 0;
}

async function openTurn(value) {
  const turn = value.toLowerCase().replaceAll("-", "");
  if (!/^[0-9a-f]{32}$/.test(turn)) throw Error("Enter a recorded turn ID.");
  Object.assign(state, {turn, cursor: null, start: null});
  byId("records").replaceChildren();
  byId("earlier").hidden = true;
  byId("turn-state").textContent = "";
  byId("views").hidden = false;
  byId("selection").textContent = turn;
  for (const node of byId("turns").querySelectorAll("button")) node.setAttribute("aria-current", String(node.dataset.turn === turn));
  notice();
  approvals([], turn);
  showView("transcript");
  await pollTurn();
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
  panel.append(actions, element("p", current.files.map(file => file.path).join(", ")),
    current.reviewed_diff == null ? element("p", "No reviewed patch for this operation.") : element("pre", current.reviewed_diff));
}

async function showJobs(panel, turn) {
  const {jobs} = await api(code(turn, "jobs"));
  const list = element("ul", undefined, "list");
  const output = element("div");
  for (const job of jobs) {
    const line = element("li", undefined, "row");
    line.append(element("span", (job.label || job.id.slice(0, 12)) + " · " + job.state));
    for (const stream of ["stdout", "stderr"]) line.append(button(stream, async () => {
      const range = element("div");
      output.replaceChildren(element("h3", stream), range);
      await rangeReader(range, offset => api(code(turn, "jobs/" + job.id) + "?stream=" + stream + "&offset=" + offset),
        {more: page => page.next_offset < page.total_bytes ? page.next_offset : null});
    }));
    list.append(line);
  }
  panel.replaceChildren(jobs.length ? list : element("p", "No recorded jobs."), output);
}

async function showArtifacts(panel, turn, after = 0, through) {
  const query = "?after=" + after + (through ? "&through=" + through : "");
  const page = await api(code(turn, "artifacts") + query);
  const list = element("ul", undefined, "list");
  const output = element("div");
  for (const record of page.artifacts) {
    const line = element("li", undefined, "row");
    const name = record.label || record.artifact_id.slice(0, 12);
    const open = button(name, async () => {
      const range = element("div");
      output.replaceChildren(element("h3", name), range);
      const path = code(turn, "artifacts/" + record.artifact_id) + "?expected=" + record.sha256;
      const binary = !/^(text\/|application\/(json|xml))/.test(record.media_type || "");
      await rangeReader(range, offset => api(path + "&offset=" + offset), {binary});
    });
    open.disabled = record.state !== "available";
    line.append(open, element("small", record.retained_bytes + " bytes · " + record.state));
    list.append(line);
  }
  panel.replaceChildren(page.artifacts.length ? list : element("p", "No retained artifacts."));
  const actions = element("div", undefined, "row");
  if (after) actions.append(button("First page", () => showArtifacts(panel, turn, 0, page.through_seq)));
  if (page.next_after != null) actions.append(button("Next artifacts",
    () => showArtifacts(panel, turn, page.next_after, page.through_seq)));
  panel.append(actions, output);
}

async function showView(view) {
  state.view = view;
  for (const node of byId("views").querySelectorAll("button")) node.setAttribute("aria-pressed", String(node.dataset.view === view));
  byId("transcript").hidden = view !== "transcript";
  const inspector = byId("inspector");
  inspector.hidden = view === "transcript";
  if (view === "transcript") {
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
    if (view === "artifacts") await showArtifacts(panel, turn);
  } catch (error) {
    panel.replaceChildren(element("p", error.message));
  }
}

byId("open-turn").addEventListener("submit", event => {
  event.preventDefault();
  openTurn(byId("turn-id").value.trim()).catch(error => notice(error.message));
});
byId("views").addEventListener("click", event => {
  if (event.target.dataset.view) showView(event.target.dataset.view);
});
byId("earlier").addEventListener("click", () => earlier().catch(error => notice(error.message)));

async function follow() {
  let ticks = 0;
  while (true) {
    try {
      if (ticks % 5 === 0) await listTurns();
      await pollTurn();
      status(state.control ? "Connected · approval control" : "Connected · read-only");
      ticks++;
    } catch (error) {
      status(token ? "Disconnected" : "Link required");
      if (!token) break;
      ticks = 0;
    }
    await new Promise(resolve => setTimeout(resolve, 1500));
  }
}
if (!token) notice("Open the companion link printed by Wairu.");
follow();
