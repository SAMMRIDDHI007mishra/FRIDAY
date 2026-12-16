"""Command-line and workstation entrypoint for FRIDAY."""

from __future__ import annotations

import argparse
import logging
import os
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


def run_cli(engine: FridayEngine | None = None) -> None:
    """Run the interactive terminal conversation loop."""
    active_engine = engine or FridayEngine(confirmation_callback=cli_confirmation_prompt)
    if engine is not None:
        active_engine.set_confirmation_callback(cli_confirmation_prompt)

    for line in active_engine.greeting().splitlines():
        if line.startswith("Type 'help'"):
            print(line)
        else:
            print(f"{active_engine.assistant_name}: {line}")

    while True:
        try:
            command = input("\nYou: ")
        except (KeyboardInterrupt, EOFError):
            print(f"\n{active_engine.assistant_name}: Goodbye. Shutting down.")
            break

        response = active_engine.process_command(command)
        print(f"{active_engine.assistant_name}: {response.text}")

        if response.should_exit:
            break


def run_web(host: str = "127.0.0.1", port: int = 5000) -> None:
    """Launch FRIDAY's local workstation web interface."""
    from friday.ui import create_workstation_app

    app = create_workstation_app()
    print(f"FRIDAY Workstation UI running at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)


def main(argv: list[str] | None = None) -> None:
    """Initialize environment, logging, and start FRIDAY CLI or Workstation UI."""
    load_dotenv()
    configure_logging()

    parser = argparse.ArgumentParser(description="FRIDAY Personal AI Assistant")
    parser.add_argument("--web", action="store_true", help="Launch the local Flask workstation UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host for --web mode (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=5000, help="Port for --web mode (default: 5000).")
    args = parser.parse_args(argv)

    if args.web:
        run_web(host=args.host, port=args.port)
    else:
        run_cli()


if __name__ == "__main__":
    main()
