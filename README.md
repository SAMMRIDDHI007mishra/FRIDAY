# FRIDAY — Personal AI Assistant

> A modular, multimodal personal AI assistant built incrementally in Python, evolving from a rule-based CLI into an extensible AI workstation with tool orchestration, structured memory, voice, local computer vision, physical hardware control, and a real-time web interface.

**Current Version:** `v1.3` (Full Modular Foundation Complete)

---

## Implemented Capabilities & Status

| Subsystem | Status | Implementation Details |
| :--- | :--- | :--- |
| **Core Engine & CLI** | **Working** | [friday/engine.py](friday/engine.py), [main.py](main.py) — Decoupled `FridayEngine` returning `EngineResponse`, backwards-compatible with all v0.5 commands. |
| **AI Brain (LLM Layer)** | **Working (Key/Ollama Required for Cloud/Local LLM)** | [friday/brain/](friday/brain/) — Provider-independent `LLMProvider` interface with `GeminiProvider` (REST), `OllamaProvider` (local), `ConversationContext`, personality prompts, and offline rule fallback. |
| **Agent Loop & Tool Registry** | **Working** | [friday/core/agent.py](friday/core/agent.py), [friday/tools/](friday/tools/) — Bounded loop (`max_steps`, loop guard), 4-tier permissions (`READ_ONLY`, `REVERSIBLE`, `REQUIRES_CONFIRMATION`, `PROHIBITED`), timeouts, verification, and audit log. |
| **OS & Document Tools** | **Working** | [friday/tools/os_tools.py](friday/tools/os_tools.py) — `psutil` CPU/RAM/disk/battery check, AST-safe math evaluator, path-sandboxed file list/search/read/move, `pypdf` PDF extraction, allowlisted Windows app launcher. |
| **Structured Memory** | **Working** | [friday/memory/store.py](friday/memory/store.py) — SQLite `MemoryStore` with categories, relevance search, duplicate upsert, sensitivity confirmation guards, and non-destructive migration from `memory.json`. |
| **Real-Time Voice** | **Working (Model Download on First STT Use)** | [friday/audio/](friday/audio/) — `sounddevice` capture & device discovery, RMS `EnergyVAD`, wake-word parsing, interruptible `pyttsx3` TTS, `faster-whisper` local STT. |
| **Computer Vision** | **Working (Optional `.task` Bundles for Full Landmarks)** | [friday/vision/](friday/vision/) — Privacy-first (`camera_active=False` by default, no continuous saving), built-in OpenCV face/eye/smile detection, geometric 21-point hand gesture classifier, `solvePnP` head orientation, optional MediaPipe Tasks (`FaceLandmarker`, `HandLandmarker`, `PoseLandmarker`, `ObjectDetector`). |
| **Physical Hardware HAL** | **Working (Requires Arduino/ESP32 Hardware)** | [friday/hardware/](friday/hardware/), [hardware_firmware/friday_node/friday_node.ino](hardware_firmware/friday_node/friday_node.ino) — USB Serial (`pyserial`) & MQTT (`paho-mqtt`), command allowlist, safety limits, threshold alerts, confirmation gate, Emergency Stop latch. |
| **Multi-Agent & Proactive** | **Working (Proactive Opt-In)** | [friday/agents/](friday/agents/), [friday/proactive/](friday/proactive/) — `AgentOrchestrator` + `VerificationAgent` + specialized domain agents; opt-in `ProactiveMonitor`. |
| **Workstation UI** | **Working** | [friday/ui/](friday/ui/) — Dark cyan-accented Flask workstation (`python main.py --web`) wired directly to real engine, tools, memory, vision, voice, diagnostics, and hardware ESTOP. |

---

## Setup Instructions

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Configure Secrets (Optional for Cloud LLM)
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

### 3. Optional MediaPipe Vision `.task` Bundles
Built-in OpenCV face/eye/smile detection works offline immediately. To unlock 478-point facial landmarks, 21-point hand gestures, pose estimation, and object detection, place official MediaPipe `.task`/`.tflite` bundles in `models/vision/`:
* `face_landmarker.task`
* `hand_landmarker.task`
* `pose_landmarker.task`
* `efficientdet_lite0.tflite`

### 4. Optional Arduino / ESP32 Setup
Flash [hardware_firmware/friday_node/friday_node.ino](hardware_firmware/friday_node/friday_node.ino) onto an Arduino Uno or ESP32 using the Arduino IDE (`115200` baud).

---

## Running FRIDAY

### Classic CLI Mode
```powershell
python main.py
```

### Futuristic Workstation Web UI (`http://127.0.0.1:5000`)
```powershell
python main.py --web
```

### Automated Regression Tests
```powershell
python -m pytest -v
```
