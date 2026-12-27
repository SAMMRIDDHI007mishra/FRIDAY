// Dock, panel/sheet behaviour, and the content of each panel.

import { $, $$, Spring, ago, api, debounce, deleteWithUndo, fail, h, hiddenUrls, icon, leave, syncList, timeOf, toast, when } from "./core.js";
import { humanize, prefill, uploadFiles } from "./chat.js";

const panel = $("#panel");
const dock = $("#dock");
const blob = $(".dock-blob");
const phone = matchMedia("(max-width: 47.99rem)");
let current = null;
let opener = null;

// --- Dock indicator: its two edges are separate springs, so it stretches toward the new item ---

const edge = { start: 0, end: 0, cross: 0, size: 0 };
function paintBlob() {
  const length = Math.max(8, edge.end - edge.start);
  blob.style.transform = phone.matches ? `translate(${edge.start}px, ${edge.cross}px)` : `translate(${edge.cross}px, ${edge.start}px)`;
  blob.style.width = `${phone.matches ? length : edge.size}px`;
  blob.style.height = `${phone.matches ? edge.size : length}px`;
}
const startSpring = new Spring(0, (v) => { edge.start = v; paintBlob(); });
const endSpring = new Spring(0, (v) => { edge.end = v; paintBlob(); });

function moveBlob(animate = true) {
  const item = current && $(`[data-view="${current}"]`, dock);
  blob.classList.toggle("on", Boolean(item));
  if (!item) return;
  const [start, length] = phone.matches ? [item.offsetLeft, item.offsetWidth] : [item.offsetTop, item.offsetHeight];
  edge.cross = phone.matches ? item.offsetTop : item.offsetLeft;
  edge.size = phone.matches ? item.offsetHeight : item.offsetWidth;
  if (!animate) {
    startSpring.set(start);
    endSpring.set(start + length);
    return;
  }
  const forward = start > startSpring.target;
  startSpring.to(start, { response: forward ? 0.42 : 0.24 });
  endSpring.to(start + length, { response: forward ? 0.24 : 0.42 });
}

// --- Sheet (phones): follows the finger, keeps its velocity, and can be caught mid-flight ---

const sheet = new Spring(0, (y) => {
  // Past the top edge the sheet resists instead of detaching.
  const offset = y < 0 ? -(Math.abs(y) * 60) / (Math.abs(y) + 110) : y;
  panel.style.transform = phone.matches ? `translateY(${offset}px)` : "";
});
const sheetTravel = () => panel.offsetHeight + dock.offsetHeight;

const grabber = $("#grabber");
grabber.addEventListener("pointerdown", (event) => {
  if (!phone.matches) return;
  grabber.setPointerCapture(event.pointerId);
  const origin = event.clientY - sheet.value;
  let samples = [[event.timeStamp, event.clientY]];
  sheet.set(sheet.value);
  const move = (e) => {
    samples = [...samples.filter(([t]) => e.timeStamp - t < 90), [e.timeStamp, e.clientY]];
    sheet.set(e.clientY - origin);
  };
  const end = () => {
    grabber.removeEventListener("pointermove", move);
    grabber.removeEventListener("pointerup", end);
    grabber.removeEventListener("pointercancel", end);
    const [t0, y0] = samples[0];
    const [t1, y1] = samples.at(-1);
    const velocity = t1 > t0 ? ((y1 - y0) / (t1 - t0)) * 1000 : 0;
    const landing = sheet.value + (velocity / 1000) * (0.995 / 0.005);
    if (landing > sheetTravel() / 2) closePanel(velocity);
    else sheet.to(0, { velocity, response: 0.32, damping: Math.abs(velocity) > 300 ? 0.82 : 1 });
  };
  grabber.addEventListener("pointermove", move);
  grabber.addEventListener("pointerup", end);
  grabber.addEventListener("pointercancel", end);
});

const viewId = (name) => (name === "settings" ? "#settings-drawer" : `#view-${name}`);

export function openPanel(name, { focus = true } = {}) {
  if (current === name) return;
  const wasOpen = Boolean(current);
  const from = document.activeElement;
  if (!wasOpen) opener = from;
  current = name;
  for (const view of $$(".view")) view.hidden = `#${view.id}` !== viewId(name);
  for (const item of $$(".dock-item")) item.setAttribute("aria-expanded", String(item.dataset.view === name));
  $("#panel-title").textContent = $(viewId(name)).dataset.title;
  $(".panel-body").scrollTop = 0;
  panel.inert = false;
  panel.classList.add("open");
  document.body.classList.add("panel-open");
  moveBlob(wasOpen);
  if (phone.matches && !wasOpen) {
    if (sheet.value === 0) sheet.set(sheetTravel());
    sheet.to(0, { response: 0.36, damping: 1 });
  }
  if (focus) $("#panel-title").focus({ preventScroll: true });
  refresh(name);
}

export function closePanel(velocity = 0) {
  if (!current) return;
  current = null;
  for (const item of $$(".dock-item")) item.setAttribute("aria-expanded", "false");
  document.body.classList.remove("panel-open");
  panel.inert = true;
  moveBlob();
  const hide = () => { if (!current) panel.classList.remove("open"); };
  if (phone.matches) sheet.to(sheetTravel(), { velocity, response: 0.34, damping: 1, onRest: () => { hide(); } });
  else hide();
  syncCamera();
  opener?.focus?.({ preventScroll: true });
}

export const currentPanel = () => current;

// --- Data. A panel loads when opened, and again when the server says its data changed ---

const row = (lead, main, ...actions) => h("li", { class: "item" }, lead, h("div", { class: "item-main" }, main), ...actions);
const removeButton = (label, onclick) => h("button", { type: "button", class: "icon-btn", "aria-label": label, title: label, onclick }, icon("trash"));
const visible = (items, urlOf) => items.filter((item) => !hiddenUrls.has(urlOf(item)));

const taskUrl = (t) => `/api/tasks/${t.id}`;
function taskRow(t) {
  const late = t.due_at && new Date(t.due_at) < new Date();
  const meta = [t.due_at && when(t.due_at), t.recurrence !== "none" && `repeats ${t.recurrence}`].filter(Boolean).join(", ");
  const tick = h("button", { type: "button", class: "tick", data: { priority: t.priority }, "aria-label": `Complete ${t.title}`, onclick: async () => {
    if (el.classList.contains("done")) return;
    el.classList.add("done");
    try {
      await api(`${taskUrl(t)}/complete`, { method: "POST" });
      setTimeout(() => { leave(el); refresh("today"); }, 550);
    } catch (error) {
      el.classList.remove("done");
      fail(error);
    }
  } }, icon("check"));
  const el = row(tick, [h("b", {}, t.title), meta && h("small", { class: late ? "late" : "" }, late ? `Overdue. ${meta}` : meta)],
    removeButton(`Delete ${t.title}`, () => deleteWithUndo(el, `Deleted “${t.title}”`, taskUrl(t))));
  return el;
}

function reminderRow(r) {
  const act = (path, body) => async () => {
    try {
      await api(`/api/reminders/${r.id}/${path}`, { method: "POST", body: body || {} });
      refresh("today");
    } catch (error) { fail(error); }
  };
  return row(icon("bell"), [h("b", {}, r.message), h("small", {}, when(r.remind_at) + (r.recurrence !== "none" ? `, repeats ${r.recurrence}` : ""))],
    h("button", { type: "button", class: "btn", "aria-label": `Move ${r.message} one hour later`, onclick: act("snooze", { minutes: Math.max(60, Math.round((new Date(r.remind_at) - Date.now()) / 60000) + 60) }) }, "+1 h"),
    h("button", { type: "button", class: "icon-btn", "aria-label": `Dismiss ${r.message}`, title: "Dismiss", onclick: act("dismiss") }, icon("close")));
}

function renderAgenda(b) {
  const rows = b.events.map((e) => row(icon("today"), [h("b", {}, e.title), h("small", {}, (e.all_day ? "All day" : `${timeOf(e.start)} to ${timeOf(e.end)}`) + (e.location ? `, ${e.location}` : ""))]));
  const w = b.weather;
  if (w) rows.unshift(row(icon("place"), [h("b", {}, `${w.temperature_c}° and ${w.condition} in ${w.city}`), h("small", {}, `${w.low_c}° to ${w.high_c}°, ${w.rain_chance ?? 0}% chance of rain`)]));
  const setup = !b.has_city || !b.has_calendar
    ? h("button", { type: "button", class: "btn btn-plain", onclick: () => openPanel("settings") }, !b.has_city && !b.has_calendar ? "Add weather and calendar" : b.has_city ? "Connect your calendar" : "Add weather")
    : null;
  $("#agenda").replaceChildren(...[
    (rows.length || b.has_calendar) && h("h3", {}, "Your day"),
    rows.length ? h("ul", { class: "list" }, rows) : b.has_calendar && !b.notes.length && h("p", { class: "hint" }, "Your calendar is clear today."),
    ...b.notes.map((n) => h("p", { class: "note" }, n)),
    setup,
  ].filter(Boolean));
}

const memoryUrl = (r) => `/api/memory/${encodeURIComponent(r.key)}`;
const documentUrl = (d) => `/api/documents/${d.id}`;
const size = (bytes) => (bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1048576).toFixed(1)} MB`);

const loaders = {
  async today() {
    const [{ tasks }, { reminders }] = await Promise.all([api("/api/tasks"), api("/api/reminders")]);
    syncList($("#tasks"), visible(tasks, taskUrl), (t) => t.id, taskRow);
    syncList($("#reminders"), reminders, (r) => r.id, reminderRow);
    api("/api/briefing").then(renderAgenda).catch(() => {});
  },
  async memory() {
    const kind = $('input[name="mem"]:checked').value;
    if (kind === "facts") {
      const { records, enabled } = await api(`/api/memory?q=${encodeURIComponent($("#memory-query").value.trim())}`);
      if (!enabled) $("#memories").dataset.empty = "Memory is turned off.";
      syncList($("#memories"), visible(records, memoryUrl), (r) => r.key, (r) => {
        const el = row(null, [h("b", {}, r.key.replace(/_/g, " ")), h("small", {}, r.sensitive ? "Hidden because it is sensitive" : r.value)],
          removeButton(`Forget ${r.key}`, () => deleteWithUndo(el, `Forgot “${r.key.replace(/_/g, " ")}”`, memoryUrl(r))));
        return el;
      });
    } else if (kind === "files") {
      const { documents } = await api("/api/documents");
      syncList($("#documents"), visible(documents, documentUrl), (d) => d.id, (d) => {
        const el = row(icon("file"), [h("b", {}, d.name), h("small", {}, `${size(d.size)}, added ${ago(d.added_at).toLowerCase()}`)],
          h("button", { type: "button", class: "btn", onclick: () => { if (phone.matches) closePanel(); prefill(`From ${d.name}: `); } }, "Ask"),
          removeButton(`Remove ${d.name}`, () => deleteWithUndo(el, `Removed ${d.name}`, documentUrl(d))));
        return el;
      });
    } else {
      const { episodes } = await api(`/api/memory/episodes?q=${encodeURIComponent($("#episode-query").value.trim())}`);
      syncList($("#episodes"), episodes, (e) => e.id, (e) =>
        row(null, [h("span", { class: "clamp" }, e.content), h("small", {}, `${e.role === "user" ? "You" : document.body.dataset.assistant}, ${when(e.created_at)}`)]));
    }
  },
  async vision() { syncCamera(); },
  async activity() {
    const [{ history, tools }, { mcp }, diagnostics] = await Promise.all([api("/api/tools"), api("/api/integrations"), loadDiagnostics()]);
    syncList($("#history"), history.slice(0, 40), (r) => r.timestamp + r.tool_name, (r) => {
      const state = r.success ? "" : r.approved ? "Failed. " : "Not allowed. ";
      const mark = icon(r.success ? "check" : "warn");
      if (!r.success) mark.classList.add("bad");
      return row(mark, [h("b", {}, humanize(r.tool_name)), h("small", { class: "clamp" }, state + (r.error || r.output_preview || "").replace(/^\[UNTRUSTED[^\]]*\]\s*/, "")), h("small", {}, ago(r.timestamp))]);
    });
    $("#mcp-block").hidden = !mcp.length;
    syncList($("#mcp"), mcp, (s) => s.name, (s) => row(null, [h("b", {}, s.name), h("small", { class: s.status === "error" ? "late" : "" }, s.status === "connected" ? `${s.tools.length} tools ready` : s.error || humanize(s.status))]));
    $("#tools-count").textContent = `All ${tools.length} tools`;
    syncList($("#tools"), tools, (t) => t.name, (t) => row(null, [h("b", {}, humanize(t.name)), h("small", {}, t.description), t.permission.includes("confirm") && h("small", {}, "Always asks first")]));
    renderVitals(diagnostics);
  },
  async devices() {
    const { devices, serial_ports: ports } = await api("/api/hardware/status");
    syncList($("#devices"), devices, (d) => d.device_id, deviceRow);
    const select = $("#serial-port");
    const chosen = select.value;
    select.replaceChildren(...(ports.length ? ports.map((p) => h("option", { value: p.device }, `${p.device} ${p.description}`)) : [h("option", { value: "" }, "No USB boards found")]));
    if (ports.some((p) => p.device === chosen)) select.value = chosen;
    $("#device-form button").disabled = !ports.length;
  },
  async settings() {
    // Each part fills in on its own: finding voices and audio devices can take seconds.
    await Promise.all([
      api("/api/settings").then((settings) => {
        for (const field of $$("[data-setting]")) {
          if (field === document.activeElement) continue;
          if (field.type === "checkbox") field.checked = settings[field.dataset.setting];
          else field.value = settings[field.dataset.setting] ?? "";
        }
      }),
      api("/api/brain/status").then((brain) => renderBrain(brain.active)),
      api("/api/voice/status").then(renderVoice),
      loadDiagnostics().then((d) => { $("#proactive").checked = d.proactive.enabled; }),
    ]);
  },
};

export async function refresh(name) {
  if (name !== current) return;
  try {
    await loaders[name]();
  } catch (error) {
    fail(error);
  }
}

const CHANGES = {
  task_updated: "today", reminder_triggered: "today", memory_updated: "memory", documents_updated: "memory",
  tool_completed: "activity", integration_updated: "activity", settings_updated: "today",
};
const queued = new Set();
const flush = debounce(() => { for (const name of queued) refresh(name); queued.clear(); }, 150);
export function onServerEvents(events) {
  for (const { event_type: type } of events) if (CHANGES[type]) queued.add(CHANGES[type]);
  flush();
  if (events.some((e) => /^brain_|task_updated|reminder_triggered|settings_updated/.test(e.event_type))) refreshSoon();
}

// --- Status shared across the page ---

let onDiagnostics = () => {};
export async function loadDiagnostics() {
  const data = await api("/api/diagnostics");
  const state = $("#brain");
  state.dataset.state = data.brain_connected ? "on" : "off";
  $("span", state).textContent = data.brain_connected ? data.brain_model || humanize(data.brain_provider) : "Built-in commands only";
  state.title = data.brain_connected ? `Connected to ${data.brain_provider}` : data.brain_error || "No AI model connected";
  state.setAttribute("aria-label", `AI model: ${$("span", state).textContent}. Open settings`);
  const today = $('[data-view="today"]', dock);
  if (data.overdue_tasks_count) today.dataset.badge = data.overdue_tasks_count;
  else delete today.dataset.badge;
  $("#alerts").replaceChildren(...data.alerts.map((a) => h("p", {}, icon("warn"), a.message)));
  if (current === "activity") renderVitals(data);
  onDiagnostics(data);
  return data;
}
const refreshSoon = debounce(() => loadDiagnostics().catch(() => {}), 400);

function renderVitals(d) {
  const s = d.system || {};
  const gauge = (label, value) => value == null ? null : h("div", {}, h("dt", {}, label), h("dd", {}, `${Math.round(value)}%`), h("div", { class: "meter" }, h("i", { class: value > 90 ? "hot" : "", style: `transform:scaleX(${value / 100})` })));
  $("#vitals").replaceChildren(...[
    gauge("Processor", s.cpu_percent), gauge("Memory in use", s.memory_percent), gauge("Disk in use", s.disk_percent),
    s.battery?.percent != null && h("div", {}, h("dt", {}, "Battery"), h("dd", {}, `${Math.round(s.battery.percent)}%`)),
  ].filter(Boolean));
}

function renderBrain(active) {
  $("#brain-note").textContent = active.connected ? `Connected to ${active.provider}${active.model ? ` (${active.model})` : ""}.` : active.last_error || "";
}

function options(select, items, value) {
  select.replaceChildren(...items.map(([v, label]) => h("option", { value: v }, label)));
  select.value = value ?? "";
}
function renderVoice(v) {
  $("#voice-mode").value = v.mode;
  $("#speak-replies").checked = v.speak_replies;
  $("#voice-rate").value = v.speech_rate;
  $("#voice-volume").value = v.volume;
  $("#voice-threshold").value = v.energy_threshold;
  if (v.voices) options($("#voice-id"), v.voices.map((o) => [o.id, o.name]), v.voice_id);
  if (v.input_devices) options($("#mic-device"), [["", "System default"], ...v.input_devices.map((d) => [d.index, d.name])], v.input_device_index);
  if (v.output_devices) options($("#speaker-device"), [["", "System default"], ...v.output_devices.map((d) => [d.index, d.name])], v.output_device_index);
  $("#voice-note").textContent = v.last_error || "";
}

// --- Camera: the stream runs only while its panel is on screen ---

let cameraOn = false;
export function setCamera(vision) {
  cameraOn = vision.camera_active;
  $("#cam-toggle").textContent = cameraOn ? "Turn camera off" : "Turn camera on";
  $("#cam-toggle").classList.toggle("btn-main", !cameraOn);
  $("#vision-notes").textContent = cameraOn ? vision.last_summary : "";
  for (const button of $$("#vision-asks button")) button.disabled = !cameraOn;
  $('[data-view="vision"]', dock).classList.toggle("live", cameraOn);
  syncCamera();
}
function syncCamera() {
  const image = $("#vision-preview");
  const show = cameraOn && current === "vision" && !document.hidden;
  $("#camera").dataset.on = String(cameraOn);
  image.hidden = !cameraOn;
  if (show && !image.getAttribute("src")) image.src = `/api/vision/stream?t=${Date.now()}`;
  else if (!show) image.removeAttribute("src");
}

// --- Hardware ---

function deviceRow(d) {
  const run = (command, params) => async () => {
    const note = $("#device-note");
    note.textContent = "Waiting for the board…";
    try {
      const result = await api("/api/hardware/command", { method: "POST", body: { device_id: d.device_id, command, params } });
      const data = Object.entries(result.data || {}).map(([k, v]) => `${humanize(k)}: ${v}`).join(", ");
      note.textContent = data || result.message || "Done.";
    } catch (error) {
      note.textContent = error.message;
    }
  };
  const button = (label, command, params) => h("button", { type: "button", class: "btn", onclick: run(command, params) }, label);
  return h("li", { class: "item" }, h("div", { class: "item-main" },
    h("b", {}, d.device_id), h("small", { class: d.connected ? "" : "late" }, `${d.endpoint}, ${d.connected ? "connected" : "disconnected"}`),
    h("div", { class: "row", style: "margin-top:.6rem" }, button("Ping", "PING"), button("Temperature", "READ_TEMP"), button("Light on", "SET_LED", { state: "ON" }), button("Light off", "SET_LED", { state: "OFF" }))),
    h("button", { type: "button", class: "icon-btn", "aria-label": `Disconnect ${d.device_id}`, title: "Disconnect", onclick: async () => {
      try { await api("/api/hardware/disconnect", { method: "POST", body: { device_id: d.device_id } }); refresh("devices"); } catch (error) { fail(error); }
    } }, icon("close")));
}

export async function setTheme(choice) {
  const apply = () => {
    if (choice === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = choice;
    try { localStorage.setItem("friday-theme", choice); } catch { /* storage blocked */ }
    const radio = $(`#theme input[value="${choice}"]`);
    if (radio) radio.checked = true;
    dispatchEvent(new Event("themechange"));
  };
  if (document.startViewTransition) await document.startViewTransition(apply).finished.catch(() => {});
  else apply();
}

export function initPanels({ diagnostics }) {
  onDiagnostics = diagnostics;
  dock.addEventListener("click", (event) => {
    const item = event.target.closest(".dock-item");
    if (!item) return;
    if (item.dataset.view === current) closePanel();
    else openPanel(item.dataset.view, { focus: event.detail === 0 });
  });
  $("#panel-close").addEventListener("click", () => closePanel());
  $("#scrim").addEventListener("click", () => closePanel());
  $("#brain").addEventListener("click", () => openPanel("settings"));
  phone.addEventListener("change", () => { sheet.set(0); moveBlob(false); });
  addEventListener("resize", debounce(() => moveBlob(false), 80));
  document.fonts?.ready.then(() => moveBlob(false));
  document.addEventListener("visibilitychange", () => { syncCamera(); if (!document.hidden && current) refresh(current); });

  // Today
  const quick = $("#quick-add");
  quick.addEventListener("change", () => {
    const reminder = quick.elements.kind.value === "reminder";
    quick.classList.toggle("is-reminder", reminder);
    $("#quick-title").placeholder = reminder ? "Remind me to…" : "What needs doing?";
    $("#quick-when").required = reminder;
  });
  quick.addEventListener("submit", async (event) => {
    event.preventDefault();
    const [title, due, recurrence] = [$("#quick-title").value, $("#quick-when").value, $("#quick-repeat").value];
    const button = $("button", quick);
    button.disabled = true;
    try {
      if (quick.elements.kind.value === "reminder") await api("/api/reminders", { method: "POST", body: { message: title, when: due, recurrence } });
      else await api("/api/tasks", { method: "POST", body: { title, due, recurrence, priority: $("#quick-priority").value } });
      $("#quick-title").value = $("#quick-when").value = "";
      $("#quick-title").focus();
      refresh("today");
    } catch (error) { fail(error); } finally { button.disabled = false; }
  });

  // Memory
  for (const radio of $$('input[name="mem"]')) radio.addEventListener("change", () => {
    for (const block of $$("[data-mem]")) block.hidden = block.dataset.mem !== radio.value;
    refresh("memory");
  });
  const search = debounce(() => refresh("memory"), 200);
  $("#memory-query").addEventListener("input", search);
  $("#episode-query").addEventListener("input", search);
  $("#memory-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await api("/api/memory", { method: "POST", body: { key: $("#mem-key").value, value: $("#mem-value").value } });
      event.target.reset();
      $("#mem-key").focus();
      refresh("memory");
    } catch (error) { fail(error); }
  });
  $("#consolidate").addEventListener("click", async () => {
    try {
      const result = await api("/api/memory/consolidate", { method: "POST" });
      const merged = Object.values(result).find((v) => typeof v === "number") || 0;
      toast(merged ? `Merged ${merged} ${merged === 1 ? "duplicate" : "duplicates"}.` : "No duplicates found.");
      refresh("memory");
    } catch (error) { fail(error); }
  });
  const picker = $("#file-input");
  for (const id of ["#attach", "#add-files"]) $(id).addEventListener("click", () => picker.click());
  picker.addEventListener("change", () => { uploadFiles([...picker.files]); picker.value = ""; });

  // Vision
  $("#cam-toggle").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    if (!cameraOn) button.textContent = "Starting…";
    try {
      setCamera(await api(cameraOn ? "/api/vision/stop" : "/api/vision/start", { method: "POST", body: { camera_index: Number($("#camera-index").value) } }));
    } catch (error) {
      setCamera({ camera_active: false });
      fail(error);
    } finally { button.disabled = false; }
  });
  $("#vision-asks").addEventListener("click", async (event) => {
    const { focus } = event.target.dataset;
    if (!focus) return;
    event.target.disabled = true;
    try {
      // The answer itself arrives in the conversation over the live connection.
      await api("/api/vision/describe", { method: "POST", body: { focus } });
      if (phone.matches) closePanel();
    } catch (error) { fail(error); } finally { event.target.disabled = !cameraOn; }
  });

  // Devices
  $("#device-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $("button", event.target);
    button.disabled = true;
    button.textContent = "Connecting…";
    try {
      await api("/api/hardware/connect", { method: "POST", body: { port: $("#serial-port").value, device_id: $("#device-id").value } });
    } catch (error) { fail(error); }
    button.textContent = "Connect board";
    button.disabled = false;
    refresh("devices");
  });

  // Settings save as soon as a field changes
  for (const field of $$("[data-setting]")) field.addEventListener("change", async () => {
    const key = field.dataset.setting;
    try {
      const saved = await api("/api/settings", { method: "POST", body: { [key]: field.type === "checkbox" ? field.checked : field.value } });
      if (field.type !== "checkbox") {
        field.value = saved[key];
        field.classList.remove("saved");
        void field.offsetWidth;
        field.classList.add("saved");
      }
      if (key === "assistant_name") toast("Reload the page to see the new name everywhere.", { action: "Reload", onAction: () => location.reload() });
    } catch (error) {
      fail(error);
      if (field.type === "checkbox") field.checked = !field.checked;
    }
  });
  $("#brain-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $("button", event.target);
    button.disabled = true;
    $("#brain-note").textContent = "Connecting…";
    try {
      const { active } = await api("/api/brain/switch", { method: "POST", body: { provider: $("#brain-provider").value, model: $("#brain-model").value } });
      renderBrain(active);
      await loadDiagnostics();
    } catch (error) { $("#brain-note").textContent = error.message; } finally { button.disabled = false; }
  });
  const voiceFields = {
    "#speak-replies": (el) => ({ speak_replies: el.checked }), "#voice-id": (el) => ({ voice_id: el.value }),
    "#voice-rate": (el) => ({ speech_rate: Number(el.value) }), "#voice-volume": (el) => ({ volume: Number(el.value) }),
    "#voice-threshold": (el) => ({ energy_threshold: Number(el.value) }),
    "#mic-device": (el) => ({ input_device_index: el.value === "" ? null : Number(el.value) }),
    "#speaker-device": (el) => ({ output_device_index: el.value === "" ? null : Number(el.value) }),
  };
  for (const [selector, body] of Object.entries(voiceFields)) $(selector).addEventListener("change", (event) =>
    api("/api/voice/config", { method: "POST", body: body(event.target) }).catch(fail));
  $("#voice-mode").addEventListener("change", async (event) => {
    try { renderVoice(await api("/api/voice/mode", { method: "POST", body: { mode: event.target.value } })); } catch (error) { fail(error); }
  });
  $("#scan-cameras").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    button.textContent = "Looking…";
    try {
      const { available_cameras: found } = await api("/api/vision/status?probe=1");
      options($("#camera-index"), (found.length ? found : [0]).map((i) => [i, `Camera ${i + 1}`]), found[0] ?? 0);
      toast(found.length ? `Found ${found.length} ${found.length === 1 ? "camera" : "cameras"}.` : "No cameras found.");
    } catch (error) { fail(error); }
    button.textContent = "Find other cameras";
    button.disabled = false;
  });
  $("#proactive").addEventListener("change", (event) =>
    api("/api/proactive/toggle", { method: "POST", body: { enabled: event.target.checked } }).then(refreshSoon).catch(fail));
  const theme = document.documentElement.dataset.theme || "auto";
  $(`#theme input[value="${theme}"]`).checked = true;
  $("#theme").addEventListener("change", (event) => setTheme(event.target.value));
}
