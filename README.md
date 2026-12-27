# FRIDAY — Personal AI Assistant

> A modular, multimodal personal AI assistant built in Python, combining real-time voice interaction, bounded LLM tool orchestration, structured SQLite memory, local computer vision, physical hardware control, and a live local Workstation UI.

**Current Version:** `v2.0`

---

## Implemented Capabilities & Status

| Subsystem | Status | Implementation Details |
| :--- | :--- | :--- |
| **Core Engine & CLI** | **Working** | [friday/engine.py](friday/engine.py), [main.py](main.py) — Decoupled `FridayEngine` supporting text CLI (`python main.py`), voice CLI (`python main.py --voice`), and local Web Workstation (`python main.py --web`). |
| **AI Brain (LLM Layer)** | **Working (Key/Ollama Required for Cloud/Local LLM)** | [friday/brain/](friday/brain/) — Provider-independent `LLMProvider` interface with `GeminiProvider` (REST), `OllamaProvider` (local), `ConversationContext`, personality prompts, and offline rule fallback. |
| **Agent Loop & Tool Registry** | **Working** | [friday/core/agent.py](friday/core/agent.py), [friday/tools/](friday/tools/) — Bounded loop (`max_steps`, loop guard), 4-tier permissions (`READ_ONLY`, `REVERSIBLE`, `REQUIRES_CONFIRMATION`, `PROHIBITED`), timeouts, verification, and audit log. |
| **OS, Research & App Tools** | **Working** | [friday/tools/os_tools.py](friday/tools/os_tools.py) — `psutil` system/battery & running process inspection, AST-safe math, path-sandboxed file list/search/read/write/mkdir/move, `pypdf` PDF extraction, SSRF-guarded HTTPS web research, and allowlisted Windows app/folder launching. |
| **Structured Memory** | **Working** | [friday/memory/store.py](friday/memory/store.py) — SQLite `MemoryStore` with categories, relevance search, duplicate upsert, sensitivity confirmation guards, and non-destructive migration from `memory.json`. |
| **Real-Time Voice** | **Working** | [friday/audio/](friday/audio/) — `sounddevice` capture with automatic sample-rate negotiation & resampling, RMS `EnergyVAD` + pre-roll buffering, `AutoSTT` (`onnx-asr` Whisper `onnx-community/whisper-tiny.en` + offline `System.Speech` fallback), and `UnifiedWindowsTTS` (Edge Neural + offline SAPI5 `SpMemoryStream` via `sounddevice` with <50ms barge-in interruption). |
| **Computer Vision** | **Working** | [friday/vision/](friday/vision/) — Privacy-first (`camera_active=False` by default, no continuous saving), OpenCV YuNet face + 5-landmark head-pose/gaze, ONNX 21-point HandPose + gesture classifier, ONNX YOLOX 80-class object detector, plus OpenCV cascade fallback. |
| **Physical Hardware HAL** | **Working (Requires Arduino/ESP32 Hardware)** | [friday/hardware/](friday/hardware/), [hardware_firmware/friday_node/friday_node.ino](hardware_firmware/friday_node/friday_node.ino) — USB Serial (`pyserial`) & MQTT (`paho-mqtt`), command allowlist, safety limits, threshold alerts, confirmation gate, Emergency Stop latch. |
| **Multi-Agent & Proactive** | **Working (Proactive Opt-In)** | [friday/agents/](friday/agents/), [friday/proactive/](friday/proactive/) — `AgentOrchestrator` + `VerificationAgent` + specialized domain agents; opt-in `ProactiveMonitor`. |
| **Workstation UI** | **Working** | [friday/ui/](friday/ui/) — Conversation-first workspace (`python main.py --web`, or `--desktop` for a tray app) in plain Flask + JavaScript with no build step. Live push over SSE, streaming replies with tool steps, approvals, command palette (Ctrl+K), light/dark themes, phone layout, and an always-visible device stop. |
| **Documents** | **Working** | [friday/knowledge/](friday/knowledge/) — Local full-text index of PDF, Word, text and code files; answers cite document and page. |
| **Briefing & Calendar** | **Working (setup in Settings)** | [friday/briefing.py](friday/briefing.py) — Tasks and reminders, weather for a chosen city (Open-Meteo), and any private iCal link. Optional daily time. |
| **MCP Tools** | **Working (servers defined in `config.json`)** | [friday/tools/mcp_client.py](friday/tools/mcp_client.py) — External tools ask for approval on every use unless listed in `auto_approve`. |
| **AI Vision** | **Off by default** | [friday/tools/extended.py](friday/tools/extended.py) — Sends one camera frame or screenshot to the AI model, after asking each time. |

---

## Setup Instructions

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Download Local ONNX Vision Models (MIT / Apache-2.0)
OpenCV Haar cascades work with zero downloads. To enable YuNet face/head-pose, 21-point hand gestures, and YOLOX object detection locally:
```powershell
python -m friday.vision.setup_models
```
Models are saved in `models/vision/` (ignored by Git).

### 3. Configure Secrets (Optional for Cloud LLM)
Copy `.env.example` to `.env` and add your Gemini API key (`.env` is gitignored):
```powershell
Copy-Item .env.example .env
```
Edit `.env`:
```env
FRIDAY_LLM_PROVIDER=auto
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
```
If no API key is set and Ollama is not running locally, FRIDAY automatically runs in offline `rules` mode.

### 4. Optional Arduino / ESP32 Setup
Flash [hardware_firmware/friday_node/friday_node.ino](hardware_firmware/friday_node/friday_node.ino) onto an Arduino Uno or ESP32 using the Arduino IDE (`115200` baud).

---

## Running FRIDAY

### Voice-First Terminal Mode
```powershell
python main.py --voice
# Or wake-word / continuous listening:
python main.py --voice --voice-mode wake_word
python main.py --voice --voice-mode continuous
```

### Classic CLI Mode (supports `/listen` and `/voice`)
```powershell
python main.py
```

### Workstation (`http://127.0.0.1:5000`)
```powershell
python main.py --web
```

### Desktop app (Windows tray, opens with Ctrl+Alt+Space)
```powershell
python main.py --desktop
```

### Optional: search by meaning
Without this, search matches words. With [Ollama](https://ollama.com) running, everything stays on this computer:
```powershell
ollama pull nomic-embed-text
```
Set `FRIDAY_EMBEDDINGS=gemini` in `.env` to use Google instead; that sends memories (except sensitive ones) and document text to Google.

### Optional: MCP servers
Add them to `config.json` and restart. They can run programs, so only add servers you trust:
```json
"mcp_servers": {
  "notes": {"command": "npx", "args": ["-y", "your-mcp-server"], "auto_approve": ["search"]}
}
```

### Automated Tests
```powershell
python -m pytest -v
```
