"""Command-line interface entrypoint for FRIDAY."""

from __future__ import annotations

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


def main() -> None:
    """Initialize environment, logging, and start the FRIDAY CLI."""
    load_dotenv()
    configure_logging()
    run_cli()


if __name__ == "__main__":
    main()
