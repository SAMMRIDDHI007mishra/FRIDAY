const chatLog = document.getElementById("chat-log");
const welcomeMsg = document.getElementById("welcome-msg");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const pttBtn = document.getElementById("ptt-btn");
const micBar = document.getElementById("mic-bar");
const micBarLabel = document.getElementById("mic-bar-label");
const micLevelBar = document.getElementById("mic-level-bar");
const lastIntent = document.getElementById("last-intent");
const voiceHint = document.getElementById("voice-hint");
const brainDot = document.getElementById("brain-dot");
const brainBadge = document.getElementById("brain-badge");
const voiceStateBadge = document.getElementById("voice-state-badge");
const cameraIndicator = document.getElementById("camera-indicator");
const confirmBanner = document.getElementById("confirm-banner");

const sbBrain = document.getElementById("sb-brain");
const sbMemory = document.getElementById("sb-memory");
const sbVoice = document.getElementById("sb-voice");
const sbHardware = document.getElementById("sb-hardware");
const sbPerf = document.getElementById("sb-perf");
const sbBattery = document.getElementById("sb-battery");
const alertsBox = document.getElementById("alerts-box");

const cameraSelect = document.getElementById("camera-select");
const visionPreview = document.getElementById("vision-preview");
const camEmpty = document.getElementById("cam-empty");
const visionNotes = document.getElementById("vision-notes");

const diagnosticsBox = document.getElementById("diagnostics-box");
const proactiveToggle = document.getElementById("proactive-toggle");
const voiceBox = document.getElementById("voice-box");
const voiceModeSelect = document.getElementById("voice-mode-select");
const speakRepliesToggle = document.getElementById("speak-replies-toggle");
const micDeviceSelect = document.getElementById("mic-device-select");
const spkDeviceSelect = document.getElementById("spk-device-select");
const voiceIdSelect = document.getElementById("voice-id-select");
const voiceRate = document.getElementById("voice-rate");
const voiceVol = document.getElementById("voice-vol");
const voiceSens = document.getElementById("voice-sens");
const hardwareBox = document.getElementById("hardware-box");
const serialPortSelect = document.getElementById("serial-port-select");
const hwDeviceIdInput = document.getElementById("hw-device-id");
const memoryList = document.getElementById("memory-list");
const toolsList = document.getElementById("tools-list");
const toolsSummary = document.getElementById("tools-summary");
const tasksList = document.getElementById("tasks-list");
const brainProviderSelect = document.getElementById("brain-provider-select");
const brainModelInput = document.getElementById("brain-model-input");

const settingsDrawer = document.getElementById("settings-drawer");
const drawerBackdrop = document.getElementById("drawer-backdrop");

let visionTimer = null;
let lastEventSeq = 0;
let lastBusSeq = 0;
let pttRecording = false;
let voiceControlsHydrated = false;

function hideWelcome() {
  if (welcomeMsg) welcomeMsg.hidden = true;
}

function appendMessage(role, text, meta = "") {
  hideWelcome();
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;
  div.appendChild(document.createTextNode(text));
  if (meta) {
    const m = document.createElement("span");
    m.className = "msg-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return div;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const panel = document.getElementById(`tab-${btn.dataset.tab}`);
    if (panel) panel.classList.add("active");
  });
});

// Settings Drawer
function setDrawer(open) {
  settingsDrawer.hidden = !open;
  drawerBackdrop.hidden = !open;
}
document.getElementById("settings-toggle-btn").addEventListener("click", () => {
  setDrawer(settingsDrawer.hidden);
});
document.getElementById("settings-close-btn").addEventListener("click", () => setDrawer(false));
drawerBackdrop.addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !settingsDrawer.hidden) setDrawer(false);
});

function renderVoiceSummary(v) {
  const st = String(v.state || "idle");
  const labelMap = {
    idle: "Idle",
    listening: "Listening",
    recording_ptt: "Recording",
    processing: "Thinking",
    speaking: "Speaking",
    error: "Error",
  };
  const label = labelMap[st] || st;
  voiceStateBadge.textContent = `Voice: ${label}`;
  voiceStateBadge.className =
    st === "recording_ptt" || st === "error"
      ? "pill pill-live"
      : st === "listening" || st === "speaking" || st === "processing"
      ? "pill pill-active"
      : "pill";
  sbVoice.textContent = `${label} (${v.tts_backend || "local"})`;

  const showMic = st === "listening" || st === "recording_ptt";
  micBar.hidden = !showMic;
  if (showMic) {
    micBarLabel.textContent = st === "recording_ptt" ? "Recording… click Mic to send" : "Listening for voice…";
    const pct = Math.min(100, Math.round((Number(v.current_level || 0) / 0.03) * 100));
    micLevelBar.style.width = `${pct}%`;
  }

  pttRecording = Boolean(v.ptt_active);
  pttBtn.textContent = pttRecording ? "Send" : "Mic";
  pttBtn.className = pttRecording ? "btn btn-icon recording" : "btn btn-icon";

  voiceHint.textContent = v.last_transcript ? `Heard: "${v.last_transcript}"` : "";

  const lines = [
    `State: ${label} | Mode: ${v.mode}`,
    `STT: ${v.stt_backend || "auto"} | TTS: ${v.tts_backend || "sapi5"}`,
  ];
  if (v.last_error) lines.push(`Notice: ${v.last_error}`);
  voiceBox.textContent = lines.join("\n");
}

function renderConfirmations(items) {
  if (!items || !items.length) {
    confirmBanner.hidden = true;
    confirmBanner.innerHTML = "";
    return;
  }
  confirmBanner.hidden = false;
  confirmBanner.innerHTML = "";
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "confirm-card";

    const msg = document.createElement("span");
    msg.textContent = `Permission required: ${item.name} — ${item.description}`;

    const btns = document.createElement("div");
    btns.className = "btn-group";

    const allowBtn = document.createElement("button");
    allowBtn.className = "btn btn-accent btn-xs";
    allowBtn.textContent = "Approve";
    allowBtn.addEventListener("click", async () => {
      await fetchJson(`/api/confirmations/${encodeURIComponent(item.req_id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved: true }),
      });
      pollEvents();
    });

    const denyBtn = document.createElement("button");
    denyBtn.className = "btn btn-danger btn-xs";
    denyBtn.textContent = "Deny";
    denyBtn.addEventListener("click", async () => {
      await fetchJson(`/api/confirmations/${encodeURIComponent(item.req_id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved: false }),
      });
      pollEvents();
    });

    btns.appendChild(allowBtn);
    btns.appendChild(denyBtn);
    card.appendChild(msg);
    card.appendChild(btns);
    confirmBanner.appendChild(card);
  }
}

async function pollEvents() {
  try {
    const data = await fetchJson(`/api/events?since=${lastEventSeq}&bus_since=${lastBusSeq}`);
    lastEventSeq = data.latest_seq;
    if (typeof data.latest_bus_seq === "number") lastBusSeq = data.latest_bus_seq;

    for (const ev of data.events) {
      const meta = ev.tools_used && ev.tools_used.length
        ? `${ev.source} · ${ev.tools_used.join(", ")}`
        : ev.source;
      appendMessage(ev.role, ev.text, meta);
      if (ev.role === "assistant" && ev.intent) {
        lastIntent.textContent = `${ev.intent} · ${ev.provider || "rules"}`;
        refreshTools();
        refreshMemories(document.getElementById("memory-query").value.trim());
      }
    }
    for (const sev of data.system_events || []) {
      if (sev.event_type === "task_updated" || sev.event_type === "reminder_triggered") refreshTasks();
      else if (sev.event_type === "memory_updated") refreshMemories(document.getElementById("memory-query").value.trim());
      else if (sev.event_type === "brain_error" || sev.event_type === "brain_switched") refreshDiagnostics();
    }
    if (data.voice) renderVoiceSummary(data.voice);
    renderConfirmations(data.confirmations);
  } catch (_err) {
    // quiet retry
  }
}

async function refreshDiagnostics() {
  try {
    const data = await fetchJson("/api/diagnostics");
    const brain = data.brain || {};
    const sys = data.system || {};

    if (data.brain_connected) {
      brainDot.className = "status-dot ok";
      brainBadge.textContent = data.brain_model || data.brain_provider;
      brainBadge.className = "pill pill-ok";
      sbBrain.textContent = data.brain_model || data.brain_provider;
    } else if (brain.configured && data.brain_error) {
      brainDot.className = "status-dot err";
      brainBadge.textContent = `${data.brain_provider} fallback`;
      brainBadge.className = "pill pill-live";
      sbBrain.textContent = "Fallback";
    } else {
      brainDot.className = "status-dot";
      brainBadge.textContent = "Offline rules";
      brainBadge.className = "pill";
      sbBrain.textContent = "Offline";
    }

    sbMemory.textContent = `${data.memory_count ?? 0} facts · ${data.episode_count ?? 0} turns`;
    if (typeof sys.cpu_percent === "number") {
      sbPerf.textContent = `${Math.round(sys.cpu_percent)}% · ${Math.round(sys.memory_percent)}%`;
    }
    if (sys.battery && typeof sys.battery.percent === "number") {
      sbBattery.textContent = `${Math.round(sys.battery.percent)}%${sys.battery.power_plugged ? " ⚡" : ""}`;
    } else {
      sbBattery.textContent = "AC";
    }

    const lines = [
      `Provider: ${brain.provider || data.brain_provider} | Connected: ${Boolean(data.brain_connected)}`,
      `Model: ${data.brain_model || "none"}`,
      `Tasks: ${data.pending_tasks_count ?? 0} pending (${data.overdue_tasks_count ?? 0} overdue) | Reminders: ${data.active_reminders_count ?? 0}`,
    ];
    if (brain.notice) lines.push(`Notice: ${brain.notice}`);
    if (data.brain_error) lines.push(`Error: ${data.brain_error}`);
    diagnosticsBox.textContent = lines.join("\n");

    proactiveToggle.checked = Boolean(data.proactive && data.proactive.enabled);
    if (data.alerts && data.alerts.length) {
      alertsBox.hidden = false;
      alertsBox.textContent = data.alerts.map((a) => a.message).join("\n");
    } else {
      alertsBox.hidden = true;
      alertsBox.textContent = "";
    }
  } catch (err) {
    diagnosticsBox.textContent = `Diagnostics unavailable: ${err.message}`;
  }
}

async function refreshTools() {
  try {
    const data = await fetchJson("/api/tools");
    toolsSummary.textContent = `${data.tools.length} tools · ${data.history.length} runs`;
    toolsList.innerHTML = "";
    if (!data.history.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "No tool executions yet.";
      toolsList.appendChild(empty);
      return;
    }
    for (const rec of data.history.slice(0, 18)) {
      const row = document.createElement("div");
      row.className = "list-item";
      const txt = document.createElement("div");
      txt.className = "list-item-text";
      txt.textContent = rec.tool_name;
      const sub = document.createElement("span");
      sub.className = "list-item-sub";
      sub.textContent = `${rec.success ? "Verified" : "Failed"} · ${Math.round(rec.duration_ms || 0)} ms`;
      txt.appendChild(sub);
      row.appendChild(txt);
      toolsList.appendChild(row);
    }
  } catch (err) {
    toolsList.textContent = err.message;
  }
}

async function refreshMemories(query = "") {
  try {
    const data = await fetchJson(`/api/memory?q=${encodeURIComponent(query)}`);
    memoryList.innerHTML = "";
    if (!data.records.length) {
      memoryList.innerHTML = '<div class="muted">No memories found.</div>';
      return;
    }
    for (const rec of data.records) {
      const row = document.createElement("div");
      row.className = "list-item";
      const txt = document.createElement("div");
      txt.className = "list-item-text";
      txt.textContent = rec.value;
      const sub = document.createElement("span");
      sub.className = "list-item-sub";
      sub.textContent = `${rec.key} · ${rec.category}`;
      txt.appendChild(sub);
      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-ghost btn-xs";
      delBtn.textContent = "×";
      delBtn.title = "Delete memory";
      delBtn.addEventListener("click", async () => {
        await fetchJson(`/api/memory/${encodeURIComponent(rec.key)}`, { method: "DELETE" });
        refreshMemories(query);
        refreshDiagnostics();
      });
      row.appendChild(txt);
      row.appendChild(delBtn);
      memoryList.appendChild(row);
    }
  } catch (err) {
    memoryList.textContent = err.message;
  }
}

async function refreshEpisodes(query = "") {
  try {
    const data = await fetchJson(`/api/memory/episodes?q=${encodeURIComponent(query)}`);
    memoryList.innerHTML = "";
    if (!data.episodes.length) {
      memoryList.innerHTML = '<div class="muted">No matching past chats.</div>';
      return;
    }
    for (const ep of data.episodes) {
      const row = document.createElement("div");
      row.className = "list-item";
      const txt = document.createElement("div");
      txt.className = "list-item-text";
      txt.textContent = ep.content;
      const sub = document.createElement("span");
      sub.className = "list-item-sub";
      sub.textContent = `${ep.role} · ${ep.created_at.slice(0, 16).replace("T", " ")}`;
      txt.appendChild(sub);
      row.appendChild(txt);
      memoryList.appendChild(row);
    }
  } catch (err) {
    memoryList.textContent = err.message;
  }
}

async function refreshTasks() {
  try {
    const [tData, rData] = await Promise.all([
      fetchJson("/api/tasks?status=pending"),
      fetchJson("/api/reminders?status=active"),
    ]);
    tasksList.innerHTML = "";
    const tasks = tData.tasks || [];
    const rems = rData.reminders || [];
    if (!tasks.length && !rems.length) {
      tasksList.innerHTML = '<div class="muted">All clear. No pending items.</div>';
      return;
    }
    for (const t of tasks) {
      const row = document.createElement("div");
      row.className = "list-item";
      const txt = document.createElement("div");
      txt.className = "list-item-text";
      txt.textContent = t.title;
      const sub = document.createElement("span");
      sub.className = "list-item-sub";
      const due = t.due_at ? t.due_at.slice(0, 16).replace("T", " ") : "no due date";
      sub.textContent = `${t.priority} · ${due}`;
      txt.appendChild(sub);
      const doneBtn = document.createElement("button");
      doneBtn.className = "btn btn-accent btn-xs";
      doneBtn.textContent = "Done";
      doneBtn.addEventListener("click", async () => {
        await fetchJson(`/api/tasks/${t.id}/complete`, { method: "POST" });
        refreshTasks();
        refreshDiagnostics();
      });
      row.appendChild(txt);
      row.appendChild(doneBtn);
      tasksList.appendChild(row);
    }
    for (const r of rems) {
      const row = document.createElement("div");
      row.className = "list-item";
      const txt = document.createElement("div");
      txt.className = "list-item-text";
      txt.textContent = r.message;
      const sub = document.createElement("span");
      sub.className = "list-item-sub";
      sub.textContent = `Reminder · ${r.remind_at.slice(0, 16).replace("T", " ")}`;
      txt.appendChild(sub);
      const acts = document.createElement("div");
      acts.className = "item-actions";
      const snzBtn = document.createElement("button");
      snzBtn.className = "btn btn-ghost btn-xs";
      snzBtn.textContent = "+30m";
      snzBtn.addEventListener("click", async () => {
        await fetchJson(`/api/reminders/${r.id}/snooze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ minutes: 30 }),
        });
        refreshTasks();
      });
      const disBtn = document.createElement("button");
      disBtn.className = "btn btn-ghost btn-xs";
      disBtn.textContent = "×";
      disBtn.addEventListener("click", async () => {
        await fetchJson(`/api/reminders/${r.id}/dismiss`, { method: "POST" });
        refreshTasks();
        refreshDiagnostics();
      });
      acts.appendChild(snzBtn);
      acts.appendChild(disBtn);
      row.appendChild(txt);
      row.appendChild(acts);
      tasksList.appendChild(row);
    }
  } catch (err) {
    tasksList.textContent = err.message;
  }
}

async function refreshVoiceAndHardware() {
  try {
    const v = await fetchJson("/api/voice/status");
    renderVoiceSummary(v);
    if (!voiceControlsHydrated) {
      voiceControlsHydrated = true;
      voiceModeSelect.value = v.mode || "off";
      speakRepliesToggle.checked = Boolean(v.speak_replies);
      voiceRate.value = v.speech_rate || 185;
      document.getElementById("rate-val").textContent = voiceRate.value;
      voiceVol.value = Math.round((v.volume ?? 0.95) * 100);
      document.getElementById("vol-val").textContent = `${voiceVol.value}%`;
      voiceSens.value = v.energy_threshold || 0.005;
      document.getElementById("sens-val").textContent = voiceSens.value;

      micDeviceSelect.innerHTML = '<option value="">System Default Mic</option>';
      for (const d of v.input_devices || []) {
        const opt = document.createElement("option");
        opt.value = String(d.index);
        opt.textContent = `${d.name} (${d.hostapi})`;
        if (v.input_device_index === d.index) opt.selected = true;
        micDeviceSelect.appendChild(opt);
      }
      spkDeviceSelect.innerHTML = '<option value="">System Default Speaker</option>';
      for (const d of v.output_devices || []) {
        const opt = document.createElement("option");
        opt.value = String(d.index);
        opt.textContent = `${d.name} (${d.hostapi})`;
        if (v.output_device_index === d.index) opt.selected = true;
        spkDeviceSelect.appendChild(opt);
      }
      voiceIdSelect.innerHTML = "";
      for (const vo of v.voices || []) {
        const opt = document.createElement("option");
        opt.value = vo.id;
        opt.textContent = vo.name;
        if (v.voice_id === vo.id) opt.selected = true;
        voiceIdSelect.appendChild(opt);
      }
    }
  } catch (err) {
    voiceBox.textContent = err.message;
  }

  try {
    const hw = await fetchJson("/api/hardware/status");
    const prevPort = serialPortSelect.value;
    serialPortSelect.innerHTML = "";
    if (!hw.serial_ports.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No serial ports";
      serialPortSelect.appendChild(opt);
    } else {
      for (const p of hw.serial_ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        opt.textContent = p.device;
        if (p.device === prevPort) opt.selected = true;
        serialPortSelect.appendChild(opt);
      }
    }
    sbHardware.textContent = hw.estop_active
      ? "ESTOP"
      : hw.devices.length
      ? `${hw.devices.length} connected`
      : "None";
    const lines = [
      `ESTOP: ${hw.estop_active ? "ACTIVE" : "Clear"}`,
      `Devices: ${hw.devices.map((d) => d.device_id).join(", ") || "none"}`,
    ];
    hardwareBox.textContent = lines.join("\n");
  } catch (err) {
    hardwareBox.textContent = err.message;
  }
}

async function refreshVisionStatus(probe = false) {
  const status = await fetchJson(`/api/vision/status?probe=${probe ? "1" : "0"}`);
  if (Array.isArray(status.available_cameras)) {
    cameraSelect.innerHTML = "";
    const cams = status.available_cameras.length ? status.available_cameras : [0];
    for (const idx of cams) {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `Camera ${idx}`;
      cameraSelect.appendChild(opt);
    }
  }
  cameraIndicator.textContent = status.camera_active ? "Camera live" : "Camera off";
  cameraIndicator.className = status.camera_active ? "pill pill-live" : "pill pill-subtle";
  visionNotes.textContent = status.camera_active
    ? status.last_summary
    : "Enable the camera to analyze objects or expressions locally.";

  if (status.camera_active) {
    visionPreview.hidden = false;
    camEmpty.hidden = true;
    visionPreview.src = `/api/vision/frame.jpg?t=${Date.now()}`;
    if (!visionTimer) {
      visionTimer = setInterval(async () => {
        visionPreview.src = `/api/vision/frame.jpg?t=${Date.now()}`;
        try {
          const s = await fetchJson("/api/vision/status");
          visionNotes.textContent = s.last_summary;
        } catch (_e) {}
      }, 750);
    }
  } else {
    visionPreview.hidden = true;
    camEmpty.hidden = false;
    if (visionTimer) {
      clearInterval(visionTimer);
      visionTimer = null;
    }
  }
}

async function pushVoiceConfig() {
  const payload = {
    speech_rate: Number(voiceRate.value),
    volume: Number(voiceVol.value) / 100.0,
    energy_threshold: Number(voiceSens.value),
    speak_replies: speakRepliesToggle.checked,
    voice_id: voiceIdSelect.value || null,
    input_device_index: micDeviceSelect.value ? Number(micDeviceSelect.value) : null,
    output_device_index: spkDeviceSelect.value ? Number(spkDeviceSelect.value) : null,
  };
  const status = await fetchJson("/api/voice/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  renderVoiceSummary(status);
}

// Chat Streaming
chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = chatInput.value.trim();
  if (!msg) return;
  appendMessage("user", msg);
  chatInput.value = "";
  const streamDiv = appendMessage("assistant", "…");
  let streamed = "";
  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg }),
    });
    if (!res.ok || !res.body) throw new Error(`Request failed (${res.status})`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        if (!part.startsWith("data:")) continue;
        const payload = JSON.parse(part.slice(5).trim());
        if (payload.type === "token") {
          streamed += payload.token;
          streamDiv.textContent = streamed;
          chatLog.scrollTop = chatLog.scrollHeight;
        } else if (payload.type === "done") {
          streamDiv.innerHTML = "";
          streamDiv.appendChild(document.createTextNode(payload.text));
          if (payload.tools_used && payload.tools_used.length) {
            const m = document.createElement("span");
            m.className = "msg-meta";
            m.textContent = payload.tools_used.join(" · ");
            streamDiv.appendChild(m);
          }
          lastIntent.textContent = `${payload.intent} · ${payload.model || payload.provider}`;
        }
      }
    }
    refreshDiagnostics();
    refreshTools();
    refreshTasks();
    refreshMemories(document.getElementById("memory-query").value.trim());
  } catch (err) {
    streamDiv.textContent = `Error: ${err.message}`;
  }
});

// Voice Controls
pttBtn.addEventListener("click", async () => {
  try {
    if (!pttRecording) {
      const s = await fetchJson("/api/voice/ptt/start", { method: "POST" });
      voiceModeSelect.value = "push_to_talk";
      renderVoiceSummary(s);
    } else {
      pttBtn.disabled = true;
      pttBtn.textContent = "…";
      const res = await fetchJson("/api/voice/ptt/stop", { method: "POST" });
      if (!res.transcript) {
        appendMessage("assistant", "I didn't hear speech clearly. Try again closer to the mic.");
      }
      if (res.voice) renderVoiceSummary(res.voice);
      await pollEvents();
    }
  } catch (err) {
    appendMessage("assistant", `Voice error: ${err.message}`);
  } finally {
    pttBtn.disabled = false;
  }
});

voiceModeSelect.addEventListener("change", async () => {
  try {
    const status = await fetchJson("/api/voice/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: voiceModeSelect.value }),
    });
    renderVoiceSummary(status);
  } catch (err) {
    voiceBox.textContent = err.message;
  }
});

[speakRepliesToggle, micDeviceSelect, spkDeviceSelect, voiceIdSelect].forEach((el) =>
  el.addEventListener("change", pushVoiceConfig)
);
voiceRate.addEventListener("input", () => { document.getElementById("rate-val").textContent = voiceRate.value; });
voiceRate.addEventListener("change", pushVoiceConfig);
voiceVol.addEventListener("input", () => { document.getElementById("vol-val").textContent = `${voiceVol.value}%`; });
voiceVol.addEventListener("change", pushVoiceConfig);
voiceSens.addEventListener("input", () => { document.getElementById("sens-val").textContent = voiceSens.value; });
voiceSens.addEventListener("change", pushVoiceConfig);

document.getElementById("voice-interrupt-btn").addEventListener("click", async () => {
  await fetchJson("/api/voice/interrupt", { method: "POST" });
  pollEvents();
});

// Camera Controls
document.getElementById("cam-start-btn").addEventListener("click", async () => {
  try {
    await fetchJson("/api/vision/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_index: Number(cameraSelect.value || 0) }),
    });
    await refreshVisionStatus(false);
  } catch (err) {
    visionNotes.textContent = err.message;
  }
});
document.getElementById("cam-stop-btn").addEventListener("click", async () => {
  await fetchJson("/api/vision/stop", { method: "POST" });
  await refreshVisionStatus(false);
});
async function describeVision(focus) {
  try {
    await fetchJson("/api/vision/describe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ focus }),
    });
    await pollEvents();
  } catch (err) {
    visionNotes.textContent = err.message;
  }
}
document.getElementById("cam-describe-btn").addEventListener("click", () => describeVision("general"));
document.getElementById("cam-held-btn").addEventListener("click", () => describeVision("held_object"));
document.getElementById("cam-expr-btn").addEventListener("click", () => describeVision("expression"));

// Hardware & ESTOP
document.getElementById("estop-btn").addEventListener("click", async () => {
  await fetchJson("/api/hardware/estop", { method: "POST" });
  refreshVoiceAndHardware();
  refreshDiagnostics();
});
document.getElementById("estop-clear-btn").addEventListener("click", async () => {
  await fetchJson("/api/hardware/estop/clear", { method: "POST" });
  refreshVoiceAndHardware();
  refreshDiagnostics();
});
document.getElementById("hw-connect-btn").addEventListener("click", async () => {
  const port = serialPortSelect.value;
  const deviceId = hwDeviceIdInput.value.trim() || "desk_node";
  if (!port) { hardwareBox.textContent = "No serial port selected."; return; }
  try {
    await fetchJson("/api/hardware/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port, device_id: deviceId }),
    });
    refreshVoiceAndHardware();
  } catch (err) {
    hardwareBox.textContent = err.message;
  }
});
async function sendHwCmd(command, params = {}) {
  const deviceId = hwDeviceIdInput.value.trim() || "desk_node";
  try {
    const res = await fetchJson("/api/hardware/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_id: deviceId, command, params }),
    });
    hardwareBox.textContent = res.raw_reply || JSON.stringify(res.data);
  } catch (err) {
    hardwareBox.textContent = err.message;
  }
}
document.getElementById("hw-ping-btn").addEventListener("click", () => sendHwCmd("PING"));
document.getElementById("hw-temp-btn").addEventListener("click", () => sendHwCmd("READ_TEMP"));
document.getElementById("hw-led-on-btn").addEventListener("click", () => sendHwCmd("SET_LED", { state: "ON" }));
document.getElementById("hw-led-off-btn").addEventListener("click", () => sendHwCmd("SET_LED", { state: "OFF" }));

// Brain & Proactive
proactiveToggle.addEventListener("change", async () => {
  await fetchJson("/api/proactive/toggle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: proactiveToggle.checked }),
  });
  refreshDiagnostics();
});
document.getElementById("brain-switch-btn").addEventListener("click", async () => {
  try {
    await fetchJson("/api/brain/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: brainProviderSelect.value,
        model: brainModelInput.value.trim() || null,
      }),
    });
    refreshDiagnostics();
  } catch (err) {
    appendMessage("assistant", `Provider error: ${err.message}`);
  }
});

// Tasks & Reminders
document.getElementById("task-add-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const title = document.getElementById("task-title").value.trim();
  const due = document.getElementById("task-due").value.trim();
  const priority = document.getElementById("task-priority").value;
  try {
    await fetchJson("/api/tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, due, priority }),
    });
    document.getElementById("task-title").value = "";
    document.getElementById("task-due").value = "";
    refreshTasks();
    refreshDiagnostics();
  } catch (err) {
    appendMessage("assistant", `Task error: ${err.message}`);
  }
});
document.getElementById("reminder-add-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = document.getElementById("rem-msg").value.trim();
  const when = document.getElementById("rem-when").value.trim();
  try {
    await fetchJson("/api/reminders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, when }),
    });
    document.getElementById("rem-msg").value = "";
    document.getElementById("rem-when").value = "";
    refreshTasks();
    refreshDiagnostics();
  } catch (err) {
    appendMessage("assistant", `Reminder error: ${err.message}`);
  }
});
document.getElementById("daily-summary-btn").addEventListener("click", async () => {
  const data = await fetchJson("/api/summary/daily");
  appendMessage("assistant", data.summary_text, "summary");
});

// Memory
document.getElementById("memory-search-form").addEventListener("submit", (e) => {
  e.preventDefault();
  refreshMemories(document.getElementById("memory-query").value.trim());
});
document.getElementById("episodes-btn").addEventListener("click", () => {
  refreshEpisodes(document.getElementById("memory-query").value.trim());
});
document.getElementById("mem-consolidate-btn").addEventListener("click", async () => {
  const res = await fetchJson("/api/memory/consolidate", { method: "POST" });
  appendMessage("assistant", `Consolidated memory: removed ${res.removed_duplicates} duplicate(s).`);
  refreshMemories(document.getElementById("memory-query").value.trim());
  refreshDiagnostics();
});
document.getElementById("memory-add-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const key = document.getElementById("mem-key").value.trim();
  const value = document.getElementById("mem-value").value.trim();
  const category = document.getElementById("mem-category").value;
  try {
    await fetchJson("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key, value, category }),
    });
    document.getElementById("mem-key").value = "";
    document.getElementById("mem-value").value = "";
    refreshMemories(document.getElementById("memory-query").value.trim());
    refreshDiagnostics();
  } catch (err) {
    if (String(err.message).toLowerCase().includes("sensitive")) {
      if (window.confirm(`${err.message}\n\nStore this sensitive memory anyway?`)) {
        await fetchJson("/api/memory", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ key, value, category, allow_sensitive: true }),
        });
        document.getElementById("mem-key").value = "";
        document.getElementById("mem-value").value = "";
        refreshMemories(document.getElementById("memory-query").value.trim());
        refreshDiagnostics();
      }
    } else {
      appendMessage("assistant", `Memory error: ${err.message}`);
    }
  }
});

// Boot
refreshDiagnostics();
refreshTools();
refreshTasks();
refreshMemories();
refreshVoiceAndHardware();
refreshVisionStatus(true);
pollEvents();
setInterval(pollEvents, 500);
setInterval(refreshDiagnostics, 5000);
