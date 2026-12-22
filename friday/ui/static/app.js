const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const pttBtn = document.getElementById("ptt-btn");
const lastIntent = document.getElementById("last-intent");
const brainBadge = document.getElementById("brain-badge");
const voiceStateBadge = document.getElementById("voice-state-badge");
const confirmBanner = document.getElementById("confirm-banner");
const diagnosticsBox = document.getElementById("diagnostics-box");
const alertsBox = document.getElementById("alerts-box");
const proactiveToggle = document.getElementById("proactive-toggle");
const cameraSelect = document.getElementById("camera-select");
const cameraIndicator = document.getElementById("camera-indicator");
const visionPreview = document.getElementById("vision-preview");
const visionNotes = document.getElementById("vision-notes");
const voiceBox = document.getElementById("voice-box");
const voiceModeSelect = document.getElementById("voice-mode-select");
const speakRepliesToggle = document.getElementById("speak-replies-toggle");
const micDeviceSelect = document.getElementById("mic-device-select");
const spkDeviceSelect = document.getElementById("spk-device-select");
const voiceIdSelect = document.getElementById("voice-id-select");
const voiceRate = document.getElementById("voice-rate");
const voiceVol = document.getElementById("voice-vol");
const voiceSens = document.getElementById("voice-sens");
const micLevelBar = document.getElementById("mic-level-bar");
const hardwareBox = document.getElementById("hardware-box");
const serialPortSelect = document.getElementById("serial-port-select");
const hwDeviceIdInput = document.getElementById("hw-device-id");
const memoryList = document.getElementById("memory-list");
const toolsList = document.getElementById("tools-list");
const tasksList = document.getElementById("tasks-list");
const brainProviderSelect = document.getElementById("brain-provider-select");
const brainModelInput = document.getElementById("brain-model-input");

let visionTimer = null;
let lastEventSeq = 0;
let lastBusSeq = 0;
let pttRecording = false;
let voiceControlsHydrated = false;

function appendMessage(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;
  div.textContent = meta ? `${text}\n[${meta}]` : text;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function renderVoiceSummary(v) {
  const stateLabel = String(v.state || "idle").toUpperCase();
  voiceStateBadge.textContent = `Voice: ${stateLabel}`;
  voiceStateBadge.className =
    v.state === "listening" || v.state === "recording_ptt"
      ? "badge badge-live"
      : v.state === "speaking" || v.state === "processing"
      ? "badge badge-active"
      : "badge";

  const pct = Math.min(100, Math.round((Number(v.current_level || 0) / 0.08) * 100));
  micLevelBar.style.width = `${pct}%`;

  const lines = [
    `State: ${stateLabel} | Mode: ${v.mode} | STT: ${v.stt_backend || "unknown"}`,
    `Mic Active: ${v.mic_active} | Speaking: ${v.is_speaking} | Level: ${v.current_level}`,
  ];
  if (v.last_transcript) lines.push(`Last Transcript: "${v.last_transcript}"`);
  if (v.last_error) lines.push(`Audio Notice: ${v.last_error}`);
  voiceBox.textContent = lines.join("\n");

  pttRecording = Boolean(v.ptt_active);
  pttBtn.textContent = pttRecording ? "Stop & Send" : "Talk (Mic)";
  pttBtn.className = pttRecording ? "btn btn-danger" : "btn btn-ptt";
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

    const msg = document.createElement("div");
    msg.textContent = `[PERMISSION REQUIRED] ${item.source.toUpperCase()} '${item.name}': ${item.description} | args=${JSON.stringify(item.arguments)}`;

    const btns = document.createElement("div");
    btns.className = "controls-row";

    const allowBtn = document.createElement("button");
    allowBtn.className = "btn btn-primary";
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
    denyBtn.className = "btn btn-danger";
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
    if (typeof data.latest_bus_seq === "number") {
      lastBusSeq = data.latest_bus_seq;
    }
    for (const ev of data.events) {
      const meta = ev.tools_used && ev.tools_used.length
        ? `${ev.source} | tools: ${ev.tools_used.join(", ")}`
        : ev.source;
      appendMessage(ev.role, ev.text, meta);
      if (ev.role === "assistant" && ev.intent) {
        lastIntent.textContent = `Intent: ${ev.intent} (${ev.provider || "rules"})`;
        refreshTools();
        refreshMemories(document.getElementById("memory-query").value.trim());
      }
    }
    for (const sev of data.system_events || []) {
      if (sev.event_type === "task_updated" || sev.event_type === "reminder_triggered") {
        refreshTasks();
      } else if (sev.event_type === "memory_updated") {
        refreshMemories(document.getElementById("memory-query").value.trim());
      } else if (sev.event_type === "brain_error" || sev.event_type === "brain_switched") {
        refreshDiagnostics();
      }
    }
    if (data.voice) renderVoiceSummary(data.voice);
    renderConfirmations(data.confirmations);
  } catch (_err) {
    // Keep polling quietly
  }
}

async function refreshDiagnostics() {
  try {
    const data = await fetchJson("/api/diagnostics");
    const brain = data.brain || {};
    const modelSuffix = data.brain_model ? ` (${data.brain_model})` : "";
    if (data.brain_connected) {
      brainBadge.textContent = `Brain: ${data.brain_provider}${modelSuffix} • Connected`;
      brainBadge.className = "badge badge-active";
    } else if (brain.configured && data.brain_error) {
      brainBadge.textContent = `Brain: ${data.brain_provider} FAILED (Fallback: rules)`;
      brainBadge.className = "badge badge-live";
    } else {
      brainBadge.textContent = `Brain: ${data.brain_provider} (Offline Rules)`;
      brainBadge.className = "badge";
    }

    const lines = [
      data.system_text,
      `Brain: ${brain.provider || data.brain_provider} | Connected: ${Boolean(data.brain_connected)} | Model: ${data.brain_model || "none"}`,
      `Context: ${data.conversation_turns ?? 0} turns | Memories: ${data.memory_count ?? 0} | Episodes: ${data.episode_count ?? 0}`,
      `Tasks: ${data.pending_tasks_count ?? 0} pending (${data.overdue_tasks_count ?? 0} overdue) | Reminders: ${data.active_reminders_count ?? 0} active`,
    ];
    if (brain.notice) lines.push(`Model Notice: ${brain.notice}`);
    if (data.brain_error) lines.push(`Brain Error: ${data.brain_error}`);
    diagnosticsBox.textContent = lines.join("\n");

    proactiveToggle.checked = Boolean(data.proactive.enabled);
    alertsBox.textContent = data.alerts.length
      ? data.alerts.map((a) => `[${a.severity.toUpperCase()}] ${a.message}`).join("\n")
      : "";
  } catch (err) {
    diagnosticsBox.textContent = `Diagnostics unavailable: ${err.message}`;
  }
}

async function refreshTools() {
  try {
    const data = await fetchJson("/api/tools");
    toolsList.innerHTML = "";
    const recentTitle = document.createElement("div");
    recentTitle.className = "subtle";
    recentTitle.textContent = `Allowlisted tools: ${data.tools.length} | Recent executions: ${data.history.length}`;
    toolsList.appendChild(recentTitle);

    for (const rec of data.history.slice(0, 8)) {
      const row = document.createElement("div");
      row.className = "list-item";
      row.textContent = `${rec.tool_name} (${rec.permission}) -> ${rec.success ? "OK" : "FAIL"} [${rec.duration_ms}ms]`;
      toolsList.appendChild(row);
    }
    for (const tool of data.tools) {
      const row = document.createElement("div");
      row.className = "list-item";
      row.textContent = `${tool.name} [${tool.permission}]`;
      toolsList.appendChild(row);
    }
  } catch (err) {
    toolsList.textContent = `Tools unavailable: ${err.message}`;
  }
}

async function refreshMemories(query = "") {
  try {
    const data = await fetchJson(`/api/memory?q=${encodeURIComponent(query)}`);
    memoryList.innerHTML = "";
    if (!data.records.length) {
      memoryList.textContent = "No matching memories.";
      return;
    }
    for (const rec of data.records) {
      const row = document.createElement("div");
      row.className = "list-item";
      const span = document.createElement("span");
      span.textContent = `[${rec.category}] ${rec.key}: ${rec.value}`;
      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-muted";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await fetchJson(`/api/memory/${encodeURIComponent(rec.key)}`, { method: "DELETE" });
        refreshMemories(query);
      });
      row.appendChild(span);
      row.appendChild(delBtn);
      memoryList.appendChild(row);
    }
  } catch (err) {
    memoryList.textContent = `Memory unavailable: ${err.message}`;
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
      voiceSens.value = v.energy_threshold || 0.015;
      document.getElementById("sens-val").textContent = voiceSens.value;

      micDeviceSelect.innerHTML = '<option value="">System Default Mic</option>';
      for (const d of v.input_devices || []) {
        const opt = document.createElement("option");
        opt.value = String(d.index);
        opt.textContent = `[${d.index}] ${d.name} (${d.hostapi})`;
        if (v.input_device_index === d.index) opt.selected = true;
        micDeviceSelect.appendChild(opt);
      }

      spkDeviceSelect.innerHTML = '<option value="">System Default Speaker</option>';
      for (const d of v.output_devices || []) {
        const opt = document.createElement("option");
        opt.value = String(d.index);
        opt.textContent = `[${d.index}] ${d.name} (${d.hostapi})`;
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
    voiceBox.textContent = `Voice status unavailable: ${err.message}`;
  }

  try {
    const hw = await fetchJson("/api/hardware/status");
    const prevPort = serialPortSelect.value;
    serialPortSelect.innerHTML = "";
    if (!hw.serial_ports.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No serial ports detected";
      serialPortSelect.appendChild(opt);
    } else {
      for (const p of hw.serial_ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        opt.textContent = `${p.device} (${p.description})`;
        if (p.device === prevPort) opt.selected = true;
        serialPortSelect.appendChild(opt);
      }
    }
    const devLines = hw.devices.map((d) => `- ${d.device_id} (${d.platform}@${d.endpoint}): ${d.connected ? "ONLINE" : "OFFLINE"}`);
    const portNames = hw.serial_ports.map((p) => p.device).join(", ") || "none detected";
    hardwareBox.textContent = `ESTOP Latched: ${hw.estop_active}\nSerial Ports: ${portNames}\nConnected Devices:\n${devLines.join("\n") || "(none)"}`;
  } catch (err) {
    hardwareBox.textContent = `Hardware status unavailable: ${err.message}`;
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
  cameraIndicator.textContent = status.indicator_text;
  cameraIndicator.className = status.camera_active ? "badge badge-live" : "badge";
  visionNotes.textContent = status.camera_active
    ? `${status.last_summary}\nBackends: ${status.backends.join(" | ")}`
    : `Camera is off for privacy. Backends ready: ${status.backends.join(" | ")}`;
  if (status.camera_active) {
    visionPreview.hidden = false;
    visionPreview.src = `/api/vision/frame.jpg?t=${Date.now()}`;
    if (!visionTimer) {
      visionTimer = setInterval(async () => {
        visionPreview.src = `/api/vision/frame.jpg?t=${Date.now()}`;
        try {
          const s = await fetchJson("/api/vision/status");
          visionNotes.textContent = `${s.last_summary}\nBackends: ${s.backends.join(" | ")}`;
        } catch (_e) {}
      }, 650);
    }
  } else {
    visionPreview.hidden = true;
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

async function refreshTasks() {
  if (!tasksList) return;
  try {
    const [tData, rData] = await Promise.all([
      fetchJson("/api/tasks?status=pending"),
      fetchJson("/api/reminders?status=active"),
    ]);
    tasksList.innerHTML = "";
    const hasItems = (tData.tasks && tData.tasks.length) || (rData.reminders && rData.reminders.length);
    if (!hasItems) {
      tasksList.textContent = "No pending tasks or active reminders.";
      return;
    }
    for (const t of tData.tasks || []) {
      const row = document.createElement("div");
      row.className = "list-item";
      const dueStr = t.due_at ? ` | due ${t.due_at.slice(0, 16).replace("T", " ")} UTC` : "";
      const span = document.createElement("span");
      span.textContent = `[TASK #${t.id} ${t.priority}] ${t.title}${dueStr}`;
      const doneBtn = document.createElement("button");
      doneBtn.className = "btn btn-primary";
      doneBtn.textContent = "Done";
      doneBtn.addEventListener("click", async () => {
        await fetchJson(`/api/tasks/${t.id}/complete`, { method: "POST" });
        refreshTasks();
        refreshDiagnostics();
      });
      row.appendChild(span);
      row.appendChild(doneBtn);
      tasksList.appendChild(row);
    }
    for (const r of rData.reminders || []) {
      const row = document.createElement("div");
      row.className = "list-item";
      const span = document.createElement("span");
      span.textContent = `[REM #${r.id}] ${r.message} (${r.remind_at.slice(0, 16).replace("T", " ")} UTC)`;
      const btns = document.createElement("div");
      const snzBtn = document.createElement("button");
      snzBtn.className = "btn btn-muted";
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
      disBtn.className = "btn btn-muted";
      disBtn.textContent = "Dismiss";
      disBtn.addEventListener("click", async () => {
        await fetchJson(`/api/reminders/${r.id}/dismiss`, { method: "POST" });
        refreshTasks();
        refreshDiagnostics();
      });
      btns.appendChild(snzBtn);
      btns.appendChild(disBtn);
      row.appendChild(span);
      row.appendChild(btns);
      tasksList.appendChild(row);
    }
  } catch (err) {
    tasksList.textContent = `Tasks unavailable: ${err.message}`;
  }
}

async function refreshEpisodes(query = "") {
  try {
    const data = await fetchJson(`/api/memory/episodes?q=${encodeURIComponent(query)}`);
    memoryList.innerHTML = "";
    if (!data.episodes.length) {
      memoryList.textContent = "No matching past conversations.";
      return;
    }
    for (const ep of data.episodes) {
      const row = document.createElement("div");
      row.className = "list-item";
      row.textContent = `[${ep.created_at.slice(0, 16).replace("T", " ")} ${ep.role}] ${ep.content}`;
      memoryList.appendChild(row);
    }
  } catch (err) {
    memoryList.textContent = `Episodes unavailable: ${err.message}`;
  }
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = chatInput.value.trim();
  if (!msg) return;
  appendMessage("user", msg);
  chatInput.value = "";
  const streamDiv = document.createElement("div");
  streamDiv.className = "msg msg-assistant";
  streamDiv.textContent = "...";
  chatLog.appendChild(streamDiv);
  chatLog.scrollTop = chatLog.scrollHeight;
  let streamed = "";
  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg }),
    });
    if (!res.ok || !res.body) {
      throw new Error(`Request failed (${res.status})`);
    }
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
          const tools = payload.tools_used && payload.tools_used.length ? `\n[tools: ${payload.tools_used.join(", ")}]` : "";
          const modelLabel = payload.model ? ` / ${payload.model}` : "";
          streamDiv.textContent = `${payload.text}${tools}`;
          lastIntent.textContent = `Intent: ${payload.intent} (${payload.provider}${modelLabel})`;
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

pttBtn.addEventListener("click", async () => {
  try {
    if (!pttRecording) {
      const s = await fetchJson("/api/voice/ptt/start", { method: "POST" });
      voiceModeSelect.value = "push_to_talk";
      renderVoiceSummary(s);
    } else {
      pttBtn.disabled = true;
      pttBtn.textContent = "Transcribing...";
      const res = await fetchJson("/api/voice/ptt/stop", { method: "POST" });
      if (!res.transcript) {
        appendMessage("assistant", "No speech detected. Try speaking clearly closer to the microphone.");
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
    voiceBox.textContent = `Voice mode error: ${err.message}`;
  }
});

[speakRepliesToggle, micDeviceSelect, spkDeviceSelect, voiceIdSelect].forEach((el) => {
  el.addEventListener("change", pushVoiceConfig);
});

voiceRate.addEventListener("input", () => {
  document.getElementById("rate-val").textContent = voiceRate.value;
});
voiceRate.addEventListener("change", pushVoiceConfig);

voiceVol.addEventListener("input", () => {
  document.getElementById("vol-val").textContent = `${voiceVol.value}%`;
});
voiceVol.addEventListener("change", pushVoiceConfig);

voiceSens.addEventListener("input", () => {
  document.getElementById("sens-val").textContent = voiceSens.value;
});
voiceSens.addEventListener("change", pushVoiceConfig);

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

document.getElementById("cam-describe-btn").addEventListener("click", async () => {
  try {
    await fetchJson("/api/vision/describe", { method: "POST" });
    await pollEvents();
  } catch (err) {
    visionNotes.textContent = err.message;
  }
});

document.getElementById("voice-interrupt-btn").addEventListener("click", async () => {
  await fetchJson("/api/voice/interrupt", { method: "POST" });
  pollEvents();
});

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
  if (!port) {
    hardwareBox.textContent = "No serial port selected.";
    return;
  }
  try {
    await fetchJson("/api/hardware/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port, device_id: deviceId }),
    });
    refreshVoiceAndHardware();
  } catch (err) {
    hardwareBox.textContent = `Connect failed: ${err.message}`;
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
    hardwareBox.textContent = `Reply (${command}): ${res.raw_reply || JSON.stringify(res.data)}`;
  } catch (err) {
    hardwareBox.textContent = `Hardware error (${command}): ${err.message}`;
  }
}

document.getElementById("hw-ping-btn").addEventListener("click", () => sendHwCmd("PING"));
document.getElementById("hw-temp-btn").addEventListener("click", () => sendHwCmd("READ_TEMP"));
document.getElementById("hw-led-on-btn").addEventListener("click", () => sendHwCmd("SET_LED", { state: "ON" }));
document.getElementById("hw-led-off-btn").addEventListener("click", () => sendHwCmd("SET_LED", { state: "OFF" }));

proactiveToggle.addEventListener("change", async () => {
  await fetchJson("/api/proactive/toggle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: proactiveToggle.checked }),
  });
  refreshDiagnostics();
});

document.getElementById("memory-search-form").addEventListener("submit", (e) => {
  e.preventDefault();
  refreshMemories(document.getElementById("memory-query").value.trim());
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
  } catch (err) {
    if (String(err.message).toLowerCase().includes("sensitive")) {
      const ok = window.confirm(`${err.message}\n\nStore this sensitive memory anyway?`);
      if (ok) {
        await fetchJson("/api/memory", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ key, value, category, allow_sensitive: true }),
        });
        document.getElementById("mem-key").value = "";
        document.getElementById("mem-value").value = "";
        refreshMemories(document.getElementById("memory-query").value.trim());
      }
    } else {
      appendMessage("assistant", `Memory error: ${err.message}`);
    }
  }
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
    appendMessage("assistant", `Brain switch error: ${err.message}`);
  }
});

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
  try {
    const data = await fetchJson("/api/summary/daily");
    appendMessage("assistant", data.summary_text, "daily summary");
  } catch (err) {
    appendMessage("assistant", `Summary error: ${err.message}`);
  }
});

document.getElementById("episodes-btn").addEventListener("click", () => {
  refreshEpisodes(document.getElementById("memory-query").value.trim());
});

document.getElementById("mem-consolidate-btn").addEventListener("click", async () => {
  const res = await fetchJson("/api/memory/consolidate", { method: "POST" });
  appendMessage("assistant", `Memory consolidated: scanned ${res.scanned}, removed ${res.removed_duplicates} duplicate(s), ${res.remaining} remaining.`);
  refreshMemories(document.getElementById("memory-query").value.trim());
  refreshDiagnostics();
});

refreshDiagnostics();
refreshTools();
refreshTasks();
refreshMemories();
refreshVoiceAndHardware();
refreshVisionStatus(true);
pollEvents();
setInterval(pollEvents, 450);
setInterval(refreshDiagnostics, 5000);
