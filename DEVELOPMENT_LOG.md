# FRIDAY Development Log

## v0.1 – v0.5 (Baseline Repository)
* Built initial CLI loop, modular `commands/` package, rule-based intent classifier, JSON key-value memory (`memory.py`), and JSON identity/personality configuration (`config.py`).

## v0.6 — Core Architecture, Reliability, & AI Brain
* **Stage 1**: Extracted `FridayEngine` (`friday/engine.py`) and `EngineResponse` (`friday/models.py`) to decouple terminal I/O from logic. Added `if __name__ == "__main__":` guard in `main.py`. Fixed atomic writes, UTF-8 encoding, config key merging, value capitalization in `remember`, and corrupt `memory.json` backup recovery. Added `requirements.txt`, `.env.example`, and initial `pytest` regression suite (13 tests).
* **Stage 2**: Implemented provider-independent `LLMProvider` (`friday/brain/base.py`), `GeminiProvider` (`httpx` REST client), `OllamaProvider`, `ConversationContext` sliding window, and personality-driven `build_system_prompt()` with automatic offline rule fallback (20 tests).

## v0.7 — Autonomous Agent Loop & OS Tools
* Implemented 4-tier `PermissionLevel`, `ToolRegistry` with schema validation, confirmation callbacks, timeouts, and execution audit history (`friday/tools/`).
* Implemented bounded `AgentLoop` (`friday/core/agent.py`) with `max_steps` and repeated-call loop detection.
* Built real OS tools (`friday/tools/os_tools.py`): `psutil` system/battery status, AST-safe calculator, path-sandboxed file search/read/move, `pypdf` PDF extraction, and allowlisted Windows app launching (28 tests).

## v0.8 — Structured SQLite Memory System
* Built `MemoryStore` (`friday/memory/store.py`) using Python's built-in `sqlite3` with categories, relevance search, duplicate key upsert, sensitive-data confirmation guards, and automatic legacy `memory.json` migration (31 tests).

## v0.9 & v1.1 — Real-Time Voice & Physical Hardware HAL
* Built `friday/audio/` with `sounddevice` device enumeration, RMS `EnergyVAD`, wake-word parsing, interruptible `pyttsx3` TTS, and `faster-whisper` STT.
* Built `friday/hardware/` HAL with `SerialTransport` (`pyserial`), `MqttTransport` (`paho-mqtt`), command allowlists, safety bounds, water/temperature threshold checks, confirmation gates, and latched `ESTOP`, plus starter Arduino/ESP32 sketch in `hardware_firmware/friday_node/friday_node.ino` (39 tests).

## v1.0 & v1.2 — Computer Vision, Multi-Agent Orchestrator, & Proactive Monitor
* Built `friday/vision/` with strict privacy defaults (`camera_active=False`), OpenCV face/eye/smile baseline, 21-point hand gesture classifier, wave detector, `solvePnP` head pose estimation, and optional MediaPipe Tasks integration.
* Built `AgentOrchestrator` with `VerificationAgent` (`friday/agents/`) and opt-in `ProactiveMonitor` (`friday/proactive/`) (45 tests).

## v1.3 — Unified Workstation Web Interface
* Built `friday/ui/` Flask application (`python main.py --web`) with dark cyan HUD styling wired exclusively to real subsystem endpoints, plus full integration tests in `tests/test_ui.py`.
