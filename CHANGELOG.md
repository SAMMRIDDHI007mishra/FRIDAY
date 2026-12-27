# Changelog

## [v2.0] - 2026-12-27
### Added
- Redesigned workstation: conversation-first layout, dock and panels, live presence, command palette, light/dark themes, phone layout, bundled Google Sans Flex (SIL OFL).
- Document search with citations, meaning-based memory search, daily briefing, iCal calendar, weather, MCP servers, opt-in AI vision, and a Windows tray app.
- Replies stream with live tool steps and are spoken sentence by sentence.
### Changed
- The UI receives changes over one SSE connection (`/api/live`) instead of polling; camera analysis runs in a background worker, and only while watched.
### Fixed
- Other websites could call the local API, including clearing the emergency stop.
- Tool timeouts did not stop waiting; restarting voice left old threads running; "in 30m" and unreadable due dates were silently dropped; times were shown in UTC; bad input returned HTML error pages; loading the page opened every webcam.

## [v1.3] - 2026-12-16
### Added
- Unified local Flask Workstation UI (`friday/ui/`) launched via `python main.py --web`.
- Live REST endpoints for chat, system diagnostics, tool audit log, memory search/delete, voice status/interruption, opt-in camera feed, hardware ESTOP, and proactive toggle.

## [v1.2] - 2026-12-16
### Added
- Multi-agent orchestrator (`friday/agents/orchestrator.py`) with `MemoryAgent`, `HardwareAgent`, `VisionAgent`, `ProductivityAgent`, `CodingResearchAgent`, and `VerificationAgent`.
- Opt-in `ProactiveMonitor` (`friday/proactive/monitor.py`) for battery, task, tool-failure, and hardware ESTOP alerts.

## [v1.1] - 2026-12-16
### Added
- Hardware Abstraction Layer (`friday/hardware/`) supporting USB Serial (`pyserial`), MQTT (`paho-mqtt`), allowlisted commands, safety bounds, threshold checks, and Emergency Stop.
- Sample Arduino/ESP32 JSON-over-serial firmware (`hardware_firmware/friday_node/friday_node.ino`).

## [v1.0] - 2026-12-16
### Added
- Privacy-first Computer Vision subsystem (`friday/vision/`) with OpenCV cascades, geometric hand gesture classification, wave detector, head orientation estimation, and optional MediaPipe Tasks support.

## [v0.9] - 2026-12-16
### Added
- Real-time audio & voice subsystem (`friday/audio/`) with device enumeration, RMS VAD, wake-word parsing, interruptible `pyttsx3` TTS, and `faster-whisper` STT.

## [v0.8] - 2026-12-16
### Added
- SQLite `MemoryStore` (`friday/memory/store.py`) with categories, relevance search, sensitivity guards, and legacy `memory.json` migration.

## [v0.7] - 2026-12-16
### Added
- Permissioned `ToolRegistry` (`friday/tools/`), bounded `AgentLoop` (`friday/core/agent.py`), and safe OS/file/PDF/math tools.

## [v0.6] - 2026-12-16
### Added
- Decoupled `FridayEngine` (`friday/engine.py`), `LLMProvider` abstraction (`friday/brain/`), `GeminiProvider`, `OllamaProvider`, `ConversationContext`, personality system prompts, `.env.example`, `requirements.txt`, and `pytest` regression suite.
### Fixed
- Entry-point guard (`if __name__ == "__main__":`) in `main.py`.
- Atomic file writes, UTF-8 encoding, config default merging, and corrupt memory backup recovery.

## [v0.5] - 2026-10-19
- Configurable identity and personality (`config.py`, `config.json`).
