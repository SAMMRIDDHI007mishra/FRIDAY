// Start-up: live connection, presence, voice, command palette and shortcuts.

import { $, $$, api, fail, h, icon, toast } from "./core.js";
import { addMessage, chat, clearChat, glanceLines, initChat, refreshAct, renderApprovals, send, uploadFiles } from "./chat.js";
import { closePanel, currentPanel, initPanels, loadDiagnostics, onServerEvents, openPanel, setCamera, setTheme } from "./panels.js";
import { Presence } from "./presence.js";

const assistant = document.body.dataset.assistant;
const presence = new Presence($("#presence"));
let voice = { state: "idle", current_level: 0 };
let estop = false;
let online = true;

// --- What the assistant is doing right now ---

function renderState() {
  chat.recording = Boolean(voice.ptt_active);
  chat.speaking = Boolean(voice.is_speaking);
  const listening = voice.ptt_active || voice.state === "listening";
  let state = "idle";
  let line = "";
  if (!online) state = "off";
  else if (voice.ptt_active) [state, line] = ["listening", "Listening. Press the button when you’re done."];
  else if (chat.busy || voice.state === "processing") [state, line] = ["thinking", ""];
  else if (voice.is_speaking) [state, line] = ["speaking", ""];
  else if (listening) [state, line] = ["listening", voice.mode === "wake_word" ? `Say “${assistant}” to start.` : "Listening."];
  const level = Math.min(1, (voice.current_level || 0) / Math.max(0.02, (voice.energy_threshold || 0.005) * 7));
  presence.set(state, listening ? level : 0);
  const el = $("#live-line");
  if (el.textContent !== line) el.textContent = line;
  refreshAct();
}
chat.onChange = renderState;

async function talk() {
  try {
    if (!voice.ptt_active) voice = { ...voice, ...(await api("/api/voice/ptt/start", { method: "POST" })) };
    else {
      voice = { ...voice, ptt_active: false, state: "processing" };
      renderState();
      const result = await api("/api/voice/ptt/stop", { method: "POST" });
      voice = { ...voice, ...result.voice };
      if (!result.transcript) toast(result.voice.last_error || "No speech was picked up. Try again closer to the mic.");
    }
  } catch (error) {
    voice = { ...voice, ptt_active: false, state: "idle" };
    fail(error);
  }
  renderState();
}
const stopSpeaking = () => api("/api/voice/interrupt", { method: "POST" }).catch(() => {});

// --- Live connection ---

let cursor = { seq: 0, bus: 0 };
let source;
let retry = 1000;

function setNotice(text, action, onAction) {
  const el = $("#notice");
  el.hidden = !text;
  if (text) el.replaceChildren(h("span", {}, text), action ? h("button", { type: "button", onclick: onAction }, action) : "");
}

function renderNotice() {
  if (!online) setNotice(`${assistant} isn’t responding. Reconnecting…`);
  else if (estop) setNotice("All devices are stopped.", "Allow devices again", () => api("/api/hardware/estop/clear", { method: "POST" }).catch(fail));
  else setNotice("");
  $("#estop-btn").dataset.latched = String(estop);
  $("#estop-btn").textContent = estop ? "Devices stopped" : "Stop devices";
}

function connect() {
  source?.close();
  source = new EventSource(`/api/live?since=${cursor.seq}&bus_since=${cursor.bus}`);
  source.onmessage = (message) => {
    const update = JSON.parse(message.data);
    retry = 1000;
    if (!online) {
      online = true;
      renderNotice();
      loadDiagnostics().catch(() => {});
    }
    cursor = { seq: update.latest_seq, bus: update.latest_bus_seq };
    for (const event of update.events || []) {
      addMessage(event.role, event.text, { tools: event.tools_used });
      if (event.source === "scheduler") toast(event.intent === "briefing" ? "Your daily briefing is ready." : event.text, { duration: 15000 });
    }
    if (update.system_events) onServerEvents(update.system_events);
    if (update.confirmations) {
      // On narrow screens an open panel would cover the question.
      if (update.confirmations.length && matchMedia("(max-width: 71.99rem)").matches) closePanel();
      renderApprovals(update.confirmations);
    }
    if (update.vision) setCamera(update.vision);
    if ("estop_active" in update) {
      estop = update.estop_active;
      renderNotice();
    }
    if (update.voice) voice = update.voice;
    renderState();
  };
  source.onerror = () => {
    source.close();
    setTimeout(reconnect, retry);
    if (retry > 1000) {
      online = false;
      renderNotice();
      renderState();
    }
    retry = Math.min(retry * 1.7, 4000);
  };
}

async function reconnect() {
  try {
    // After an app restart the server counts from zero again, so an old cursor would hide new events.
    const now = await api("/api/conversation");
    if (now.latest_seq < cursor.seq || now.latest_bus_seq < cursor.bus) cursor = { seq: now.latest_seq, bus: now.latest_bus_seq };
    connect();
  } catch {
    online = false;
    renderNotice();
    renderState();
    retry = Math.min(retry * 1.7, 4000);
    setTimeout(reconnect, retry);
  }
}

// --- Welcome ---

function renderStarters(briefing) {
  const starters = [
    briefing.overdue.length || briefing.due_soon.length ? ["Plan my day", "Look at my tasks and calendar and suggest a plan for today."] : ["Brief me", "Brief me on today."],
    ["Quiz me from my notes", "Quiz me with five questions from my documents."],
    ["What do you remember about me?", "What do you remember about me?"],
  ];
  $("#starters").replaceChildren(...starters.map(([label, prompt]) => h("button", { type: "button", class: "btn", onclick: () => send(prompt) }, label)));
}

async function welcome() {
  const hour = new Date().getHours();
  const part = hour < 5 ? "Still up" : hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";
  $("#greeting").textContent = `${part}, ${document.body.dataset.user}`;
  try {
    const briefing = await api("/api/briefing");
    $("#glance").replaceChildren(...glanceLines(briefing));
    renderStarters(briefing);
  } catch { /* the live connection reports outages */ }
}

async function newChat() {
  try {
    await api("/api/conversation", { method: "DELETE" });
    clearChat();
    welcome();
    $("#chat-input").focus();
  } catch (error) { fail(error); }
}

// --- Command palette ---

const palette = $("#palette");
const paletteInput = $("#palette-input");
const commands = [
  ["today", "Open Today", "tasks reminders calendar", () => openPanel("today")],
  ["memory", "Open Memory", "facts files past chats", () => openPanel("memory")],
  ["vision", "Open Vision", "camera", () => openPanel("vision")],
  ["activity", "Open Activity", "history tools system", () => openPanel("activity")],
  ["devices", "Open Devices", "arduino hardware usb", () => openPanel("devices")],
  ["settings", "Open Settings", "voice model preferences", () => openPanel("settings")],
  ["new", "New chat", "clear reset conversation", newChat],
  ["mic", "Talk", "voice microphone speak", talk],
  ["file", "Add a file", "upload document pdf", () => $("#file-input").click()],
  ["today", "Brief me on today", "weather summary", () => send("Brief me on today.")],
  ["settings", "Use light theme", "appearance", () => setTheme("light")],
  ["settings", "Use dark theme", "appearance night", () => setTheme("dark")],
  ["stop", "Stop speaking", "quiet silence interrupt", stopSpeaking],
];
let matches = [];
let selected = 0;

function renderPalette() {
  const query = paletteInput.value.trim();
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  matches = commands.filter(([, label, extra]) => words.every((w) => `${label} ${extra}`.toLowerCase().includes(w)));
  if (query) matches = [...matches, ["send", `Ask “${query}”`, "", () => send(query)], ["plus", `Add task “${query}”`, "", async () => {
    try { await api("/api/tasks", { method: "POST", body: { title: query } }); toast(`Added “${query}”.`); } catch (error) { fail(error); }
  }]];
  selected = Math.min(selected, matches.length - 1);
  $("#palette-list").replaceChildren(...matches.map(([name, label], i) =>
    h("li", { role: "option", id: `cmd-${i}`, "aria-selected": String(i === selected), onclick: () => run(i), onpointermove: () => select(i) }, icon(name), h("span", {}, label))));
  paletteInput.setAttribute("aria-activedescendant", `cmd-${selected}`);
}
function select(i) {
  if (i === selected) return;
  selected = i;
  $$("#palette-list li").forEach((li, n) => li.setAttribute("aria-selected", String(n === i)));
  paletteInput.setAttribute("aria-activedescendant", `cmd-${i}`);
}
function run(i) {
  palette.close();
  matches[i]?.[3]();
}
function openPalette() {
  if (palette.open) return palette.close();
  paletteInput.value = "";
  selected = 0;
  renderPalette();
  palette.showModal();
  paletteInput.focus();
}
paletteInput.addEventListener("input", () => { selected = 0; renderPalette(); });
paletteInput.addEventListener("keydown", (event) => {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (step) {
    event.preventDefault();
    select((selected + step + matches.length) % matches.length);
    $("#palette-list").children[selected].scrollIntoView({ block: "nearest" });
  } else if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    run(selected);
  }
});
palette.addEventListener("click", (event) => { if (event.target === palette) palette.close(); });

// --- Wiring ---

initChat({
  onOpenView: openPanel,
  onTalk: talk,
  onStopSpeaking: stopSpeaking,
});
initPanels({ diagnostics: () => {} });
$("#presence").addEventListener("click", () => (voice.is_speaking ? stopSpeaking() : talk()));
$("#new-chat").addEventListener("click", newChat);
$("#open-palette").addEventListener("click", openPalette);
$("#estop-btn").addEventListener("click", async () => {
  try {
    estop = (await api("/api/hardware/estop", { method: "POST" })).estop_active;
    renderNotice();
  } catch (error) { fail(error); }
});

addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    openPalette();
  } else if (event.key === "Escape" && !palette.open) {
    if (voice.is_speaking) stopSpeaking();
    else if (currentPanel()) closePanel();
  } else if (event.key === "/" && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) {
    event.preventDefault();
    $("#chat-input").focus();
  }
});

let dragDepth = 0;
const hasFiles = (event) => event.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (event) => { if (hasFiles(event)) { dragDepth += 1; $("#dropzone").classList.add("on"); } });
addEventListener("dragleave", (event) => { if (hasFiles(event) && (dragDepth -= 1) <= 0) { dragDepth = 0; $("#dropzone").classList.remove("on"); } });
addEventListener("dragover", (event) => { if (hasFiles(event)) event.preventDefault(); });
addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth = 0;
  $("#dropzone").classList.remove("on");
  uploadFiles([...event.dataTransfer.files]);
});

const paintTheme = () => {
  presence.readColors();
  $('meta[name="theme-color"]').content = getComputedStyle(document.documentElement).getPropertyValue("--ground").trim();
};
addEventListener("themechange", paintTheme);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paintTheme);
paintTheme();

setInterval(() => { if (!document.hidden && online) loadDiagnostics().catch(() => {}); }, 60000);

(async function start() {
  try {
    const saved = await api("/api/conversation");
    cursor = { seq: saved.latest_seq, bus: saved.latest_bus_seq };
    for (const message of saved.messages) addMessage(message.role, message.text, { animate: false });
  } catch { /* connect() reports it */ }
  connect();
  welcome();
  loadDiagnostics().catch(() => {});
  if (matchMedia("(hover: hover)").matches) $("#chat-input").focus();
})();
