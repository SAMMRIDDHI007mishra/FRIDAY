const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const lastIntent = document.getElementById("last-intent");
const brainBadge = document.getElementById("brain-badge");
const diagnosticsBox = document.getElementById("diagnostics-box");
const alertsBox = document.getElementById("alerts-box");
const proactiveToggle = document.getElementById("proactive-toggle");
const cameraIndicator = document.getElementById("camera-indicator");
const visionPreview = document.getElementById("vision-preview");
const visionNotes = document.getElementById("vision-notes");
const voiceBox = document.getElementById("voice-box");
const hardwareBox = document.getElementById("hardware-box");
const memoryList = document.getElementById("memory-list");
const toolsList = document.getElementById("tools-list");

let visionTimer = null;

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

async function refreshDiagnostics() {
  try {
    const data = await fetchJson("/api/diagnostics");
    brainBadge.textContent = `Brain: ${data.brain_provider}`;
    diagnosticsBox.textContent = data.system_text;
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
    const voice = await fetchJson("/api/voice/status");
    voiceBox.textContent = `Voice Mode: ${voice.mode} | Mic Active: ${voice.mic_active} | Speaking: ${voice.is_speaking}\nInputs: ${voice.input_devices.length} | Outputs: ${voice.output_devices.length}`;
  } catch (err) {
    voiceBox.textContent = `Voice status unavailable: ${err.message}`;
  }

  try {
    const hw = await fetchJson("/api/hardware/status");
    const portNames = hw.serial_ports.map((p) => p.device).join(", ") || "none detected";
    hardwareBox.textContent = `ESTOP Latched: ${hw.estop_active}\nRegistered HAL Devices: ${hw.devices.length}\nSerial Ports: ${portNames}`;
  } catch (err) {
    hardwareBox.textContent = `Hardware status unavailable: ${err.message}`;
  }
}

async function refreshVisionStatus() {
  const status = await fetchJson("/api/vision/status");
  cameraIndicator.textContent = status.indicator_text;
  cameraIndicator.className = status.camera_active ? "badge badge-live" : "badge";
  visionNotes.textContent = status.backends.join(" | ");
  if (status.camera_active) {
    visionPreview.hidden = false;
    visionPreview.src = `/api/vision/frame.jpg?t=${Date.now()}`;
    if (!visionTimer) {
      visionTimer = setInterval(() => {
        visionPreview.src = `/api/vision/frame.jpg?t=${Date.now()}`;
      }, 600);
    }
  } else {
    visionPreview.hidden = true;
    if (visionTimer) {
      clearInterval(visionTimer);
      visionTimer = null;
    }
  }
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = chatInput.value.trim();
  if (!msg) return;
  appendMessage("user", msg);
  chatInput.value = "";
  try {
    const res = await fetchJson("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg }),
    });
    const toolsText = res.tools_used.length ? `tools: ${res.tools_used.join(", ")}` : "";
    lastIntent.textContent = `Intent: ${res.intent} (${res.provider})`;
    appendMessage("assistant", res.text, toolsText);
    refreshTools();
    refreshMemories(document.getElementById("memory-query").value.trim());
  } catch (err) {
    appendMessage("assistant", `Error: ${err.message}`);
  }
});

document.getElementById("cam-start-btn").addEventListener("click", async () => {
  try {
    await fetchJson("/api/vision/start", { method: "POST" });
    await refreshVisionStatus();
  } catch (err) {
    visionNotes.textContent = err.message;
  }
});

document.getElementById("cam-stop-btn").addEventListener("click", async () => {
  await fetchJson("/api/vision/stop", { method: "POST" });
  await refreshVisionStatus();
});

document.getElementById("voice-interrupt-btn").addEventListener("click", async () => {
  await fetchJson("/api/voice/interrupt", { method: "POST" });
  refreshVoiceAndHardware();
});

document.getElementById("estop-btn").addEventListener("click", async () => {
  await fetchJson("/api/hardware/estop", { method: "POST" });
  refreshVoiceAndHardware();
  refreshDiagnostics();
});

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

refreshDiagnostics();
refreshTools();
refreshMemories();
refreshVoiceAndHardware();
refreshVisionStatus();
setInterval(refreshDiagnostics, 5000);
