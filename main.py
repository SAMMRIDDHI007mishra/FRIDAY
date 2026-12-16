"""Command-line interface entrypoint for FRIDAY."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

from friday.engine import FridayEngine


def configure_logging() -> None:
    """Configure application logging using FRIDAY_LOG_LEVEL (default: WARNING)."""
    level_name = os.getenv("FRIDAY_LOG_LEVEL", "WARNING").upper()
    level = getattr(logging, level_name, logging.WARNING)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def run_cli(engine: FridayEngine | None = None) -> None:
    """Run the interactive terminal conversation loop."""
    active_engine = engine or FridayEngine()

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
