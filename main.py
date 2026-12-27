"""Command-line, voice-first, and workstation entrypoint for FRIDAY."""

from __future__ import annotations

import argparse
import logging
import os
import threading
from typing import Any

from dotenv import load_dotenv

from friday.engine import FridayEngine
from friday.tools.base import ToolDefinition


def configure_logging() -> None:
    """Configure application logging using FRIDAY_LOG_LEVEL (default: WARNING)."""
    level_name = os.getenv("FRIDAY_LOG_LEVEL", "WARNING").upper()
    level = getattr(logging, level_name, logging.WARNING)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def cli_confirmation_prompt(tool: ToolDefinition, arguments: dict[str, Any]) -> bool:
    """Prompt the user in the terminal before running a confirmation-gated tool."""
    print(f"\n[PERMISSION REQUIRED] Tool '{tool.name}' wants to run with arguments: {arguments}")
    try:
        answer = input("Approve? [y/N]: ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return False
    return answer in ("y", "yes")


def _build_runtime_engine(start_scheduler: bool = True) -> tuple[FridayEngine, Any, Any]:
    from friday.hardware import HardwareAbstractionLayer
    from friday.vision import VisionSubsystem

    vision = VisionSubsystem()
    hal = HardwareAbstractionLayer()
    engine = FridayEngine(
        confirmation_callback=cli_confirmation_prompt,
        vision=vision,
        hal=hal,
        start_scheduler=start_scheduler,
    )
    vision.event_bus = engine.event_bus
    return engine, vision, hal


def _print_brain_banner(engine: FridayEngine) -> None:
    ok, err = engine.verify_brain()
    status = engine.brain_status()
    if ok:
        print(f"AI Brain: {status['provider']} ({status['model']}) — connected")
    elif status.get("configured"):
        print(f"AI Brain warning: {err} (falling back to offline rules)")
    else:
        print("AI Brain: offline rules mode (no API key or local Ollama detected)")


def run_cli(engine: FridayEngine | None = None) -> None:
    """Run the interactive terminal conversation loop (with optional /listen & /voice)."""
    if engine is not None:
        active_engine = engine
        active_engine.set_confirmation_callback(cli_confirmation_prompt)
    else:
        active_engine, _, _ = _build_runtime_engine()
        _print_brain_banner(active_engine)

    voice = None
    speak_enabled = False

    for line in active_engine.greeting().splitlines():
        if line.startswith("Type 'help'"):
            print(line)
        else:
            print(f"{active_engine.assistant_name}: {line}")
    print("Tip: Type '/listen' to speak into your mic, '/voice' to toggle spoken replies, or launch '--voice' / '--web'.")

    while True:
        try:
            command = input("\nYou: ")
        except (KeyboardInterrupt, EOFError):
            print(f"\n{active_engine.assistant_name}: Goodbye. Shutting down.")
            break

        cmd_lower = command.strip().lower()
        if cmd_lower == "/voice":
            if voice is None:
                from friday.audio import VoiceSubsystem

                voice = VoiceSubsystem(engine=active_engine)
            speak_enabled = not speak_enabled
            voice.configure(speak_replies=speak_enabled)
            print(f"{active_engine.assistant_name}: Spoken replies {'enabled' if speak_enabled else 'disabled'}.")
            continue

        if cmd_lower == "/listen":
            from friday.audio import VoiceSubsystem

            if voice is None:
                voice = VoiceSubsystem(engine=active_engine)
            voice.configure(speak_replies=True)
            print("Press Enter to start speaking, then Enter again to stop...")
            try:
                input()
            except (KeyboardInterrupt, EOFError):
                continue
            if not voice.start_ptt_recording():
                print(f"{active_engine.assistant_name}: {voice.last_error or 'Microphone unavailable.'}")
                continue
            print("Listening... press Enter when done.")
            try:
                input()
            except (KeyboardInterrupt, EOFError):
                pass
            transcript, response = voice.stop_ptt_recording(speak_reply=True)
            if not transcript:
                print(f"{active_engine.assistant_name}: I didn't hear any speech.")
            else:
                print(f"You (voice): {transcript}")
                if response is not None:
                    print(f"{active_engine.assistant_name}: {response.text}")
                    if response.should_exit:
                        break
            continue

        response = active_engine.process_command(command)
        print(f"{active_engine.assistant_name}: {response.text}")
        if voice is not None and speak_enabled:
            voice.speak_reply(response.text, blocking=False)

        if response.should_exit:
            break
    if voice is not None:
        voice.stop_listening()
    active_engine.shutdown()


def run_voice(mode_name: str = "push_to_talk") -> None:
    """Run FRIDAY in voice-first terminal mode with real microphone capture and spoken output."""
    from friday.audio import VoiceConfig, VoiceMode, VoiceSubsystem

    engine, vision, _hal = _build_runtime_engine()
    _print_brain_banner(engine)
    exit_event = threading.Event()

    def _on_transcript(transcript: str, response) -> None:
        print(f"\nYou (voice): {transcript}")
        if response is not None:
            print(f"{engine.assistant_name}: {response.text}")
            if response.should_exit:
                exit_event.set()

    voice = VoiceSubsystem(
        engine=engine,
        config=VoiceConfig(wake_word=engine.assistant_name.lower(), speak_replies=True),
        on_transcript=_on_transcript,
    )
    print(f"Initializing local STT ({voice.stt.name})...")
    if hasattr(voice.stt, "warmup"):
        voice.stt.warmup()

    greeting_line = f"Hello {engine.user_name}, I am {engine.assistant_name}. Voice mode is ready."
    print(f"{engine.assistant_name}: {greeting_line}")
    voice.speak_reply(greeting_line, blocking=False)

    try:
        if mode_name in ("wake_word", "continuous"):
            selected = VoiceMode(mode_name)
            voice.start_listening(selected)
            print(f"Listening in {selected.value} mode. Press Ctrl+C or type 'quit' + Enter to exit.")
            while not exit_event.is_set():
                try:
                    typed = input()
                except EOFError:
                    break
                if typed.strip().lower() in ("quit", "exit", "stop"):
                    break
                if typed.strip():
                    resp = engine.process_command(typed)
                    print(f"{engine.assistant_name}: {resp.text}")
                    voice.speak_reply(resp.text, blocking=False)
                    if resp.should_exit:
                        break
        else:
            print("Push-to-Talk mode: press Enter to record, Enter again to send (or type text / 'exit').")
            while not exit_event.is_set():
                try:
                    cmd = input("\n[Press Enter to talk, or type command]: ")
                except EOFError:
                    break
                if cmd.strip():
                    resp = engine.process_command(cmd)
                    print(f"{engine.assistant_name}: {resp.text}")
                    voice.speak_reply(resp.text, blocking=False)
                    if resp.should_exit:
                        break
                    continue
                if not voice.start_ptt_recording():
                    print(f"{engine.assistant_name}: {voice.last_error or 'Microphone unavailable.'}")
                    continue
                print("Recording... press Enter to stop.")
                input()
                transcript, resp = voice.stop_ptt_recording(speak_reply=True)
                if not transcript:
                    print(f"{engine.assistant_name}: No speech detected.")
                elif resp is not None and resp.should_exit:
                    break
    except KeyboardInterrupt:
        print(f"\n{engine.assistant_name}: Shutting down voice mode.")
    finally:
        voice.stop_listening()
        vision.stop_camera()
        engine.shutdown()


def run_web(host: str = "127.0.0.1", port: int = 5000, desktop: bool = False) -> None:
    """Launch FRIDAY's local workstation, optionally as a tray app with its own window."""
    from friday.audio import VoiceSubsystem
    from friday.hardware import HardwareAbstractionLayer
    from friday.ui import create_workstation_app
    from friday.vision import VisionSubsystem

    vision = VisionSubsystem()
    hal = HardwareAbstractionLayer()
    engine = FridayEngine(vision=vision, hal=hal, start_scheduler=True)
    vision.event_bus = engine.event_bus
    # Checking the AI provider can take seconds; the UI should not wait for it.
    threading.Thread(target=_print_brain_banner, args=(engine,), daemon=True).start()
    voice = VoiceSubsystem(engine=engine)
    if hasattr(voice.stt, "warmup"):
        threading.Thread(target=voice.stt.warmup, daemon=True).start()

    app = create_workstation_app(engine=engine, vision=vision, hal=hal, voice=voice, allowed_hosts=(host,))
    print(f"FRIDAY Workstation UI running at http://{host}:{port}")
    try:
        if desktop:
            from werkzeug.serving import make_server

            from friday.desktop import TrayApp, open_app_window

            url = f"http://127.0.0.1:{port}/"
            server = make_server("127.0.0.1", port, app, threaded=True)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()

            def _show() -> None:
                open_app_window(url, engine.assistant_name)

            _show()
            print("Running in the system tray. Ctrl+Alt+Space opens FRIDAY.")
            TrayApp(engine.assistant_name, _show).run()
        else:
            app.run(host=host, port=port, debug=False, threaded=True)
    finally:
        voice.stop_listening()
        vision.stop_camera()
        engine.shutdown()


def main(argv: list[str] | None = None) -> None:
    """Initialize environment, logging, and start FRIDAY CLI, Voice, or Workstation UI."""
    load_dotenv()
    configure_logging()

    parser = argparse.ArgumentParser(description="FRIDAY Personal AI Assistant")
    parser.add_argument("--web", action="store_true", help="Launch the local Flask workstation UI.")
    parser.add_argument("--desktop", action="store_true", help="Run as a Windows tray app with its own window.")
    parser.add_argument("--voice", action="store_true", help="Launch FRIDAY in voice-first mode.")
    parser.add_argument(
        "--voice-mode",
        choices=["push_to_talk", "wake_word", "continuous"],
        default="push_to_talk",
        help="Voice capture mode when using --voice (default: push_to_talk).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for --web mode (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=5000, help="Port for --web mode (default: 5000).")
    args = parser.parse_args(argv)

    if args.web or args.desktop:
        run_web(host=args.host, port=args.port, desktop=args.desktop)
    elif args.voice:
        run_voice(mode_name=args.voice_mode)
    else:
        run_cli()


if __name__ == "__main__":
    main()
