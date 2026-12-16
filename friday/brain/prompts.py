"""System prompt builder that translates FRIDAY's config and personality into instructions."""

from __future__ import annotations

from collections.abc import Mapping

PERSONALITY_PROFILES: dict[str, str] = {
    "friendly": (
        "Warm, encouraging, approachable, and supportive. Explain complex topics clearly "
        "without being condescending."
    ),
    "concise": (
        "Direct, crisp, and minimal. Give exact answers first with zero filler."
    ),
    "formal": (
        "Polite, composed, precise, and professional—like a calm British engineering chief."
    ),
    "jarvis": (
        "Composed, sharp, subtly witty, and relentlessly competent—inspired by Tony Stark's "
        "AI workstation, while remaining practical and grounded."
    ),
    "mentor": (
        "Patient technical mentor for a first-year Computer Science student: explain the "
        "'why' behind decisions clearly and encourage hands-on verification."
    ),
}


def build_system_prompt(
    assistant_name: str,
    user_name: str,
    personality: str,
    memories: Mapping[str, str] | None = None,
) -> str:
    """Build FRIDAY's system prompt from identity, personality, and safe memory context."""
    profile_key = personality.strip().lower()
    personality_guidance = PERSONALITY_PROFILES.get(
        profile_key,
        f"Adopt the user-configured personality style: '{personality}'.",
    )

    sections = [
        f"You are {assistant_name}, a personal AI assistant helping {user_name}.",
        f"Personality & Tone: {personality_guidance}",
        (
            "Core Operating Rules:\n"
            "- Be honest and accurate. Never claim an action succeeded unless you observed "
            "a verified tool result.\n"
            "- Never invent sensor readings, file contents, or command outputs.\n"
            "- Never propose or attempt unrestricted shell commands or unsafe hardware actions.\n"
            "- If a capability requires a tool or permission you do not have, state that clearly."
        ),
    ]

    if memories:
        memory_lines = [f"- {key}: {value}" for key, value in list(memories.items())[:25]]
        sections.append("Relevant Long-Term Memories:\n" + "\n".join(memory_lines))

    return "\n\n".join(sections)
