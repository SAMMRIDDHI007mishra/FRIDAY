# FRIDAY Architecture Overview

## Design Philosophy

FRIDAY is engineered as a **layered, modular AI operating system** rather than a monolithic script. Every subsystem communicates through explicit Python interfaces and dataclasses so I/O channels (CLI, Web UI, Voice, Vision) can evolve independently of core reasoning, safety, and persistence.

```text
+-------------------------------------------------------------------+
|                   I/O & PERCEPTION INTERFACES                     |
|   CLI (main.py)  |  Flask Workstation (friday/ui)                 |
|   Voice (friday/audio)  |  Computer Vision (friday/vision)        |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                     CORE ENGINE & AGENT LOOP                      |
|   FridayEngine (friday/engine.py)                                 |
|   AgentLoop (friday/core/agent.py):                               |
|   OBSERVE -> UNDERSTAND -> PLAN -> TOOL -> CONFIRM -> VERIFY      |
+--------+----------------------------------------+-----------------+
         |                                        |
         v                                        v
+--------------------------------+  +-------------------------------+
|        AI BRAIN LAYER          |  |    PERMISSIONED TOOL SYSTEM   |
|  LLMProvider (friday/brain/)   |  |  ToolRegistry (friday/tools/) |
|  - GeminiProvider (HTTPS)      |  |  - READ_ONLY                  |
|  - OllamaProvider (Local)      |  |  - REVERSIBLE                 |
|  - RuleFallback (Offline)      |  |  - REQUIRES_CONFIRMATION      |
|  - ConversationContext         |  |  - PROHIBITED                 |
+--------------------------------+  +-------+---------------+-------+
                                            |               |
                                            v               v
                                 +---------------+  +---------------+
                                 | MemoryStore   |  | Hardware HAL  |
                                 | (SQLite +     |  | (Serial/MQTT  |
                                 | JSON migrate) |  | + ESTOP)      |
                                 +---------------+  +---------------+
```

## Module Breakdown

* **`friday/engine.py` (`FridayEngine`)**: Central coordinator separating deterministic fast-paths (`exit`, `time`, `date`, `system_status`, `calculate`, `remember`/`recall`/`forget`) from open-ended LLM reasoning via `AgentLoop`.
* **`friday/brain/`**: Abstract `LLMProvider` contract, `GeminiProvider` (sending API key via `x-goog-api-key` header), `OllamaProvider` (local inference), bounded `ConversationContext`, and personality-aware `build_system_prompt()`.
* **`friday/tools/`**: Explicit allowlist `ToolRegistry` enforcing argument schema validation, confirmation callbacks, `ThreadPoolExecutor` execution timeouts, post-run verification, and `ToolExecutionRecord` audit logs. File tools resolve paths strictly against `allowed_roots` and block `.env`/`.git`. Math uses `ast` parsing instead of `eval()`.
* **`friday/memory/store.py` (`MemoryStore`)**: SQLite-backed long-term memory with categories, relevance token scoring, `ON CONFLICT(key)` duplicate prevention, heuristic sensitive-data confirmation, and automatic one-time import from `memory.json`.
* **`friday/audio/`**: Device discovery (`sounddevice`), RMS `EnergyVAD`, wake-word extraction, interruptible offline `pyttsx3` TTS, and lazy-loaded `faster-whisper` STT.
* **`friday/vision/`**: Privacy-first local pipeline (`camera_active=False` at startup, zero continuous video recording), OpenCV Haar cascade baseline, geometric 21-point hand gesture classification, `solvePnP` head pose estimation, and optional MediaPipe Tasks integration.
* **`friday/hardware/`**: `HardwareAbstractionLayer` mediating USB Serial and MQTT commands through allowlists, configurable `SafetyLimits`, threshold alerts, confirmation gates, and latched `ESTOP`.
* **`friday/agents/` & `friday/proactive/`**: Specialized domain agents coordinated by `AgentOrchestrator` with mandatory `VerificationAgent` auditing, plus opt-in `ProactiveMonitor`.
* **`friday/ui/`**: Local Flask server wired to live subsystem state. `security.py` holds the cross-site guard and input validation; `/api/live` pushes changes over SSE; `static/js/` holds plain ES modules (`core`, `presence`, `chat`, `panels`, `app`).
* **`friday/knowledge/`**: SQLite FTS5 document index, fused with embeddings when available.
* **`friday/briefing.py`**: Weather, calendar, tasks and reminders. A failing source becomes a note.
* **`friday/tools/mcp_client.py`**: External MCP servers exposed through the permissioned registry.
* **`friday/desktop.py`**: Windows tray icon, app window and global hotkey.
