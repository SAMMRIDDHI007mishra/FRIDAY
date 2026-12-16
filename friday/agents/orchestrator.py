"""Multi-agent orchestration built on top of FRIDAY's verified subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from friday.brain.base import ChatMessage, LLMProvider
from friday.hardware.hal import HardwareAbstractionLayer
from friday.memory.store import MemoryStore
from friday.tools.registry import ToolRegistry
from friday.vision.subsystem import VisionSubsystem


@dataclass(frozen=True)
class AgentTask:
    """Single unit of work assigned by the orchestrator to a specialized agent."""

    role: str
    instruction: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentOutput:
    """Verified output returned by a specialized agent."""

    agent_name: str
    success: bool
    summary: str
    verified: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class SpecializedAgent:
    """Base class for specialized FRIDAY domain agents."""

    name: str = "base"

    def run(self, task: AgentTask) -> AgentOutput:
        raise NotImplementedError


class MemoryAgent(SpecializedAgent):
    """Handles structured memory storage, lookup, and relevance search."""

    name = "memory_agent"

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def run(self, task: AgentTask) -> AgentOutput:
        query = task.instruction.strip()
        matches = self.store.search(query, limit=5)
        if not matches:
            return AgentOutput(
                agent_name=self.name,
                success=True,
                verified=True,
                summary=f"No stored memories matched '{query}'.",
                data={"matches": []},
            )
        lines = [f"[{m.category}] {m.key}: {m.value}" for m in matches]
        return AgentOutput(
            agent_name=self.name,
            success=True,
            verified=True,
            summary="\n".join(lines),
            data={"matches": [{"key": m.key, "value": m.value, "category": m.category} for m in matches]},
        )


class HardwareAgent(SpecializedAgent):
    """Queries registered physical devices through the safety-enforced HAL."""

    name = "hardware_agent"

    def __init__(self, hal: HardwareAbstractionLayer) -> None:
        self.hal = hal

    def run(self, task: AgentTask) -> AgentOutput:
        device_id = str(task.context.get("device_id", ""))
        command = str(task.context.get("command", "PING"))
        params = task.context.get("params") or {}
        if not device_id:
            devices = self.hal.list_devices()
            return AgentOutput(
                agent_name=self.name,
                success=True,
                verified=True,
                summary=f"Registered hardware devices: {len(devices)}",
                data={"devices": devices},
            )
        resp = self.hal.execute(device_id, command, params)
        return AgentOutput(
            agent_name=self.name,
            success=resp.success,
            verified=resp.success,
            summary=resp.raw_reply or (resp.error or "No reply"),
            data={"within_limits": resp.within_limits, "alerts": list(resp.alerts)},
            error=resp.error,
        )


class VisionAgent(SpecializedAgent):
    """Reads live perception status only when the user has explicitly enabled the camera."""

    name = "vision_agent"

    def __init__(self, vision: VisionSubsystem) -> None:
        self.vision = vision

    def run(self, task: AgentTask) -> AgentOutput:
        if not self.vision.camera_active:
            return AgentOutput(
                agent_name=self.name,
                success=False,
                verified=True,
                summary="Camera is turned off (privacy default). Enable the camera first.",
                error="Camera inactive",
            )
        obs = self.vision.capture_and_analyze()
        if obs is None:
            return AgentOutput(
                agent_name=self.name,
                success=False,
                verified=False,
                summary="Unable to read frame from camera.",
                error="Frame read failed",
            )
        return AgentOutput(
            agent_name=self.name,
            success=True,
            verified=True,
            summary=f"Observed {len(obs.faces)} face(s), {len(obs.hands)} hand(s).",
            data={"faces": len(obs.faces), "hands": len(obs.hands)},
        )


class ProductivityAgent(SpecializedAgent):
    """Manages tasks and system/file productivity checks."""

    name = "productivity_agent"

    def __init__(self, store: MemoryStore, registry: ToolRegistry) -> None:
        self.store = store
        self.registry = registry

    def run(self, task: AgentTask) -> AgentOutput:
        tasks = self.store.list_all(category="tasks", limit=15)
        status_res = self.registry.execute("get_system_status")
        task_lines = [f"- {t.key}: {t.value}" for t in tasks] if tasks else ["(no saved tasks)"]
        summary = "Tasks:\n" + "\n".join(task_lines)
        if status_res.success:
            summary += "\n\nSystem:\n" + status_res.output
        return AgentOutput(
            agent_name=self.name,
            success=True,
            verified=True,
            summary=summary,
            data={"task_count": len(tasks)},
        )


class CodingResearchAgent(SpecializedAgent):
    """Handles coding and technical research questions using the LLMProvider when available."""

    def __init__(self, name: str, role_prompt: str, provider: LLMProvider | None = None) -> None:
        self.name = name
        self.role_prompt = role_prompt
        self.provider = provider

    def run(self, task: AgentTask) -> AgentOutput:
        if self.provider is None or not self.provider.is_available():
            return AgentOutput(
                agent_name=self.name,
                success=False,
                verified=True,
                summary=f"{self.name} requires an active LLMProvider to run reasoning tasks.",
                error="LLM provider unavailable",
            )
        resp = self.provider.generate(
            [
                ChatMessage(role="system", content=self.role_prompt),
                ChatMessage(role="user", content=task.instruction),
            ]
        )
        return AgentOutput(
            agent_name=self.name,
            success=bool(resp.text),
            verified=bool(resp.text),
            summary=resp.text,
            data={"provider": resp.provider, "model": resp.model},
        )


class VerificationAgent(SpecializedAgent):
    """Audits outputs from other agents to prevent unverified claims."""

    name = "verification_agent"

    def verify_outputs(self, outputs: list[AgentOutput]) -> AgentOutput:
        failures = [o for o in outputs if not o.success]
        unverified = [o for o in outputs if o.success and not o.verified]
        if failures or unverified:
            reasons = [f"{o.agent_name}: {o.error or 'unverified'}" for o in (*failures, *unverified)]
            return AgentOutput(
                agent_name=self.name,
                success=False,
                verified=True,
                summary="Verification flagged issues: " + "; ".join(reasons),
                data={"failed_agents": [o.agent_name for o in failures]},
            )
        return AgentOutput(
            agent_name=self.name,
            success=True,
            verified=True,
            summary=f"All {len(outputs)} agent output(s) verified.",
        )

    def run(self, task: AgentTask) -> AgentOutput:
        outputs = task.context.get("outputs") or []
        return self.verify_outputs(outputs)


class AgentOrchestrator:
    """Central coordinator dispatching tasks to specialized agents and verifying outcomes."""

    def __init__(
        self,
        store: MemoryStore,
        registry: ToolRegistry,
        hal: HardwareAbstractionLayer,
        vision: VisionSubsystem,
        provider: LLMProvider | None = None,
    ) -> None:
        self.verifier = VerificationAgent()
        self.agents: dict[str, SpecializedAgent] = {
            "memory": MemoryAgent(store),
            "hardware": HardwareAgent(hal),
            "vision": VisionAgent(vision),
            "productivity": ProductivityAgent(store, registry),
            "research": CodingResearchAgent(
                "research_agent",
                "You are FRIDAY's Research Agent. Give accurate, concise, verified answers.",
                provider=provider,
            ),
            "coding": CodingResearchAgent(
                "coding_agent",
                "You are FRIDAY's Coding Agent. Write clean, modular, secure Python code.",
                provider=provider,
            ),
        }

    def list_agents(self) -> list[str]:
        return sorted(self.agents.keys())

    def dispatch(self, tasks: list[AgentTask]) -> dict[str, Any]:
        """Execute a list of specialized tasks and run VerificationAgent over the results."""
        outputs: list[AgentOutput] = []
        for task in tasks:
            agent = self.agents.get(task.role)
            if agent is None:
                outputs.append(
                    AgentOutput(
                        agent_name=task.role,
                        success=False,
                        verified=False,
                        summary="",
                        error=f"Unknown agent role '{task.role}'.",
                    )
                )
                continue
            outputs.append(agent.run(task))

        verification = self.verifier.verify_outputs(outputs)
        return {
            "verified": verification.success,
            "verification_summary": verification.summary,
            "results": outputs,
        }
