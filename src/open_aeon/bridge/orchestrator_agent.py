from __future__ import annotations

from typing import Any, Optional

from openjarvis.agents._stubs import AgentContext, AgentResult, BaseAgent
from aeon_v1 import Config as AeonConfig, Orchestrator, ingest, search


class AeonOrchestratorAgent(BaseAgent):
    """Open Jarvis agent that wraps Aeon V1's Orchestrator.

    Registered under the key "aeon_orchestrator" in OJ's AgentRegistry by
    OpenAeonSystem before constructing the Jarvis instance.

    When dispatched via jarvis.ask(query, agent="aeon_orchestrator"), it:
      1. Ingests the query into Aeon's memory layers.
      2. Runs one Orchestrator.tick() cycle (reflection, consolidation, etc.).
      3. Searches memory for context relevant to the query.
      4. Returns AgentResult with the memory context as content.

    The `engine` and `model` args from OJ's agent dispatch are accepted but not
    used — Aeon handles its own LLM routing internally.
    """

    def __init__(
        self,
        engine: Any,
        model: str,
        *,
        aeon_config: Optional[AeonConfig] = None,
        bus: Optional[Any] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(engine, model, bus=bus, temperature=temperature, max_tokens=max_tokens)
        self._aeon_config = aeon_config or AeonConfig()
        self._orchestrator = Orchestrator(config=self._aeon_config)

    def run(
        self,
        input: str,
        context: Optional[AgentContext] = None,
        *,
        ingest_input: bool = True,
        run_tick: bool = True,
        search_top_k: int = 5,
        **kwargs: Any,
    ) -> AgentResult:
        """Execute one Aeon orchestration cycle and return memory-enriched result.

        Args:
            input: User query or agent input string.
            context: OJ AgentContext (unused in this agent; Aeon owns its context).
            ingest_input: Whether to store input in Aeon memory before searching.
            run_tick: Whether to run Orchestrator.tick() for maintenance.
            search_top_k: Number of memory results to include in the response.
        """
        tick_summary: dict = {}

        if ingest_input and input.strip():
            ingest(input, source="open-aeon-agent", config=self._aeon_config)

        if run_tick:
            tick_summary = self._orchestrator.tick()

        results = search(input, config=self._aeon_config)[:search_top_k]
        memory_context = _format_memory_results(results)
        content = memory_context or "No relevant memory found. Input ingested for future retrieval."

        return AgentResult(
            content=content,
            turns=1,
            metadata={
                "tick_summary": tick_summary,
                "memory_hits": len(results),
                "aeon_base_path": str(self._aeon_config.base_path),
            },
        )


def _format_memory_results(results: list) -> str:
    if not results:
        return ""
    lines = []
    for r in results:
        mem = r.get("memory", {})
        mtype = mem.get("type", r.get("match_type", "memory"))
        text = (
            mem.get("summary")
            or mem.get("description")
            or mem.get("content")
            or mem.get("text")
            or ""
        )[:200]
        imp = mem.get("importance", 0.0)
        lines.append(f"[{mtype} importance={imp:.2f}] {text}")
    return "\n".join(lines)
