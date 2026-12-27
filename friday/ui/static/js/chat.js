// Conversation: streaming replies, live tool steps, approvals, and the composer.

import { $, api, copyButton, fail, h, icon, leave, markdown, syncList, toast, when } from "./core.js";

const assistant = document.body.dataset.assistant;
const log = $("#chat-log");
const scroller = $("#scroller");
const input = $("#chat-input");
const act = $("#act");

const STEP_LABELS = {
  calculate: ["Calculating", "Calculated"],
  web_search: ["Searching the web", "Searched the web"],
  fetch_webpage_summary: ["Reading the page", "Read the page"],
  search_documents: ["Searching your files", "Searched your files"],
  add_document: ["Adding the file", "Added the file"],
  get_briefing: ["Preparing your briefing", "Prepared your briefing"],
  get_calendar_events: ["Checking your calendar", "Checked your calendar"],
  look_closely: ["Looking closely", "Looked closely"],
  describe_camera_view: ["Looking through the camera", "Looked through the camera"],
  create_task: ["Adding a task", "Added a task"],
  complete_task: ["Completing the task", "Completed the task"],
  create_reminder: ["Setting a reminder", "Set a reminder"],
  remember_fact: ["Remembering that", "Remembered that"],
  recall_fact: ["Checking memory", "Checked memory"],
  search_memories: ["Checking memory", "Checked memory"],
  search_past_conversations: ["Looking through past chats", "Looked through past chats"],
};
const PLACES = [
  [/task|reminder|briefing|calendar|daily_summary/, "today", "Open Today"],
  [/memor|fact|document|past_conversations/, "memory", "Open Memory"],
  [/camera|look_closely/, "vision", "Open Vision"],
  [/hardware/, "devices", "Open Devices"],
];

export const humanize = (name) => {
  const text = name.replace(/^mcp_/, "").replace(/_/g, " ");
  return text[0].toUpperCase() + text.slice(1);
};

let controller = null;
let openView = () => {};
export const chat = { busy: false, recording: false, speaking: false, onChange: () => {} };

export function initChat({ onOpenView, onTalk, onStopSpeaking }) {
  openView = onOpenView;
  input.addEventListener("input", () => {
    grow();
    refreshAct();
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (input.value.trim()) send(input.value);
    }
  });
  $("#chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const mode = act.dataset.mode;
    if (mode === "send") send(input.value);
    else if (mode === "stop") {
      if (chat.recording) onTalk();
      else {
        controller?.abort();
        onStopSpeaking();
      }
    } else onTalk();
  });
  // When an approval card or the keyboard takes space, the newest message stays in view.
  let atEnd = true;
  scroller.addEventListener("scroll", () => { $("#jump").hidden = atEnd = nearEnd(); }, { passive: true });
  new ResizeObserver(() => { if (atEnd && log.childElementCount) scrollToEnd(); }).observe(scroller);
  $("#jump").addEventListener("click", () => scrollToEnd(true));
  refreshAct();
}

function grow() {
  if (CSS.supports("field-sizing", "content")) return;
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

/** One button, three jobs: talk when empty, send when there is text, stop while something is running. */
export function refreshAct() {
  const mode = input.value.trim() ? "send" : chat.busy || chat.recording || chat.speaking ? "stop" : "mic";
  act.dataset.mode = mode;
  const label = mode === "send" ? "Send" : mode === "mic" ? `Talk to ${assistant}` : chat.recording ? "Finish and send" : "Stop";
  act.setAttribute("aria-label", label);
  act.title = label;
}

export function prefill(text) {
  input.value = text;
  input.focus();
  grow();
  refreshAct();
}

const nearEnd = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
function scrollToEnd(smooth = false) {
  scroller.scrollTo({ top: scroller.scrollHeight, behavior: smooth ? "smooth" : "instant" });
}
function keepAtEnd(change) {
  const follow = nearEnd();
  change();
  if (follow) scrollToEnd();
}

function add(el, animate = true) {
  document.body.classList.add("chatting");
  $("#new-chat").hidden = false;
  if (animate) el.classList.add("enter");
  log.append(el);
  scrollToEnd();
  return el;
}

export function clearChat() {
  controller?.abort();
  log.replaceChildren();
  document.body.classList.remove("chatting");
  $("#new-chat").hidden = true;
  scroller.scrollTop = 0;
}

function footer(text, tools = []) {
  const places = PLACES.filter(([pattern]) => tools.some((t) => pattern.test(t)));
  return h("div", { class: "msg-foot" },
    copyButton(() => text),
    places.map(([, view, label]) => h("button", { type: "button", class: "btn", onclick: () => openView(view) }, label)));
}

export function addMessage(role, text, { tools = [], animate = true } = {}) {
  if (role === "user") return add(h("div", { class: "msg msg-user" }, text), animate);
  return add(h("div", { class: "msg" }, h("div", { class: "prose" }, markdown(text)), footer(text, tools)), animate);
}

/** Today at a glance, shared by the welcome screen and briefing replies. */
export function glanceLines(b) {
  const strong = (text) => h("strong", {}, text);
  const lines = [];
  if (b.weather) {
    const w = b.weather;
    lines.push(["It’s ", strong(`${w.temperature_c}° and ${w.condition}`), ` in ${w.city}, up to ${w.high_c}° today`, w.rain_chance >= 30 ? ` with a ${w.rain_chance}% chance of rain.` : "."]);
  }
  const next = b.events.find((e) => !e.all_day && new Date(e.end) > new Date()) || b.events.find((e) => e.all_day);
  if (next) lines.push(["Next up: ", strong(next.title), next.all_day ? ", all day." : `, ${when(next.start)}.`]);
  if (b.overdue.length) lines.push([strong(b.overdue.length === 1 ? b.overdue[0].title : `${b.overdue.length} tasks`), b.overdue.length === 1 ? " is overdue." : " are overdue."]);
  if (b.due_soon.length) lines.push([strong(b.due_soon[0].title), ` is due ${when(b.due_soon[0].due_at).replace(/^(Today|Tomorrow)/, (d) => d.toLowerCase())}`, b.due_soon.length > 1 ? `, and ${b.due_soon.length - 1} more soon.` : "."]);
  if (!lines.length) lines.push([b.pending_count ? `Nothing is due soon. ${b.pending_count} open ${b.pending_count === 1 ? "task" : "tasks"} for whenever you’re ready.` : "Nothing on your list. Ask a question, talk, or drop in a file."]);
  return lines.map((parts) => h("p", {}, parts));
}

class Reply {
  constructor(prompt) {
    this.prompt = prompt;
    this.text = "";
    this.tools = [];
    this.steps = h("div", { class: "steps" });
    this.body = h("div", { class: "prose" });
    this.el = add(h("div", { class: "msg" }, this.steps, this.body));
  }
  token(text) {
    this.text += text;
    this.frame ||= requestAnimationFrame(() => {
      this.frame = 0;
      keepAtEnd(() => this.body.replaceChildren(markdown(this.text)));
      this.body.classList.add("streaming");
    });
  }
  tool(event) {
    if (event.status === "running" && this.text && !/\s$/.test(this.text)) this.text += "\n\n";
    const [doing, did] = STEP_LABELS[event.name] || [humanize(event.name), humanize(event.name)];
    const failed = event.status === "failed";
    const label = event.status === "running" ? doing : failed ? `${doing} didn’t work` : did;
    const step = h("details", { class: "step", data: { id: event.id, status: event.status } },
      h("summary", {}, h("span", { class: "mark" }, event.status === "running" ? null : icon(failed ? "warn" : "check")), h("span", {}, label)),
      event.preview ? h("p", {}, event.preview.replace(/^\[UNTRUSTED[^\]]*\]\s*/, "")) : null);
    const current = [...this.steps.children].find((el) => el.dataset.id === event.id && el.dataset.status === "running");
    keepAtEnd(() => (current ? current.replaceWith(step) : this.steps.append(step)));
  }
  async finish(event) {
    cancelAnimationFrame(this.frame);
    this.body.classList.remove("streaming");
    const text = event.text || this.text;
    this.tools = event.tools_used || [];
    keepAtEnd(() => {
      this.body.replaceChildren(markdown(text));
      if (event.error) this.problem(event.error, true);
      this.el.append(footer(text, this.tools));
    });
    if (this.tools.includes("get_briefing")) {
      const briefing = await api("/api/briefing").catch(() => null);
      if (briefing) keepAtEnd(() => this.steps.after(h("div", { class: "card" }, glanceLines(briefing))));
    }
  }
  problem(message, soft = false) {
    cancelAnimationFrame(this.frame);
    this.body.classList.remove("streaming");
    for (const step of this.steps.querySelectorAll('[data-status="running"]')) step.remove();
    this.el.append(h("div", { class: "msg-error" }, icon("warn"), h("span", {}, soft ? `The AI model couldn’t answer, so this is a built-in reply. ${message}` : message)));
    if (!soft) {
      this.el.append(h("div", { class: "msg-foot" }, h("button", { type: "button", class: "btn", onclick: () => { this.el.remove(); send(this.prompt, { echo: false }); } }, "Try again")));
      scrollToEnd();
    }
  }
  stopped() {
    cancelAnimationFrame(this.frame);
    this.body.classList.remove("streaming");
    for (const step of this.steps.querySelectorAll('[data-status="running"]')) step.remove();
    if (!this.text) this.el.remove();
    else {
      this.body.replaceChildren(markdown(this.text));
      this.el.append(h("div", { class: "msg-foot" }, copyButton(() => this.text), "Stopped"));
    }
  }
}

export async function send(raw, { echo = true } = {}) {
  const message = raw.trim();
  if (!message) return;
  controller?.abort();
  const own = (controller = new AbortController());
  if (echo) {
    addMessage("user", message);
    input.value = "";
    grow();
  }
  chat.busy = true;
  refreshAct();
  chat.onChange();
  const reply = new Reply(message);
  let finished = false;
  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
      signal: own.signal,
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || "The message could not be sent.");
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        if (!frame.startsWith("data: ")) continue;
        const event = JSON.parse(frame.slice(6));
        if (event.type === "token") reply.token(event.token);
        else if (event.type === "tool") reply.tool(event);
        else if (event.type === "done") {
          finished = true;
          reply.finish(event);
        } else if (event.type === "error") throw new Error(event.error);
      }
    }
    if (!finished) throw new Error("The reply was cut off. Check that the app is still running.");
  } catch (error) {
    if (own.signal.aborted) reply.stopped();
    else reply.problem(error instanceof TypeError ? "Can’t reach the app. Check that it is still running." : error.message);
  } finally {
    if (controller === own) {
      controller = null;
      chat.busy = false;
      refreshAct();
      chat.onChange();
    }
  }
}

// --- Approvals: each card is created once and stays put, so a click can never land on a moved button ---

export function renderApprovals(pending) {
  syncList($("#approvals"), pending, (p) => p.req_id, (p) => {
    const decide = async (approved) => {
      for (const button of card.querySelectorAll("button")) button.disabled = true;
      try {
        await api(`/api/confirmations/${encodeURIComponent(p.req_id)}`, { method: "POST", body: { approved } });
      } catch (error) {
        toast(error.message, { kind: "error" });
      }
      leave(card);
    };
    const args = Object.entries(p.arguments || {});
    const ring = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    ring.setAttribute("class", "ring");
    ring.setAttribute("viewBox", "0 0 36 36");
    ring.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 2; i += 1) {
      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      for (const [k, v] of Object.entries({ cx: 18, cy: 18, r: 15.9, pathLength: 100 })) circle.setAttribute(k, v);
      ring.append(circle);
    }
    const age = Math.max(0, (Date.now() - new Date(p.created_at)) / 1000);
    ring.style.setProperty("--left", `${Math.max(1, p.timeout_seconds - age)}s`);
    const card = h("section", { class: "approval enter", "aria-label": "Approval needed" },
      h("header", {}, h("h3", {}, `Allow “${humanize(p.name)}”?`), ring),
      h("p", {}, p.description.replace(/\s*\((requires|always requires)[^)]*\)/i, "")),
      args.length ? h("dl", {}, args.flatMap(([key, value]) => [h("dt", {}, humanize(key)), h("dd", {}, typeof value === "string" ? value : JSON.stringify(value))])) : null,
      h("div", { class: "row" },
        h("button", { type: "button", class: "btn btn-main", onclick: () => decide(true) }, "Allow once"),
        h("button", { type: "button", class: "btn", onclick: () => decide(false) }, "Don’t allow")));
    return card;
  });
}

export async function uploadFiles(files) {
  for (const file of files) {
    if (file.size > 25 * 1024 * 1024) {
      fail(new Error(`${file.name} is larger than 25 MB.`));
      continue;
    }
    const close = toast(`Adding ${file.name}…`, { duration: 120000 });
    try {
      const form = new FormData();
      form.append("file", file);
      const { document: doc } = await api("/api/documents", { method: "POST", form });
      toast(`Added ${doc.name}.`, { action: "Ask about it", onAction: () => prefill(`From ${doc.name}: `), duration: 9000 });
    } catch (error) {
      fail(error);
    } finally {
      close();
    }
  }
}
