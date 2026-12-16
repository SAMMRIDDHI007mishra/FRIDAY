"""Greeting helpers for FRIDAY."""

from __future__ import annotations


def get_greeting(assistant_name: str) -> str:
    """Return the startup greeting message without printing directly."""
    return (
        f"Hello! I am {assistant_name}.\n"
        "How can I assist you today?\n"
        "Type 'help' to see available commands."
    )


def greet(assistant_name: str) -> None:
    """Print the startup greeting to standard output (backwards-compatible helper)."""
    print(f"{assistant_name}: Hello! I am {assistant_name}.")
    print(f"{assistant_name}: How can I assist you today?")
    print("Type 'help' to see available commands.")
