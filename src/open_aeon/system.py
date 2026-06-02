from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis import Jarvis
from openjarvis.core.config import JarvisConfig
from openjarvis.core.registry import AgentRegistry, MemoryRegistry

from aeon_v1 import Orchestrator

from .config import UnifiedConfig
from .bridge.memory_backend import AeonMemoryBackend
from .bridge.llm_router import HybridLLMRouter
from .bridge.orchestrator_agent import AeonOrchestratorAgent


class OpenAeonSystem:
    """Bootstrap class that wires Open Jarvis + Aeon V1 into one system.

    Usage:
        system = OpenAeonSystem.from_env()
        system.start()
        response = system.ask("What do I know about my current projects?")
        system.close()

    Context manager:
        with OpenAeonSystem.from_env() as system:
            response = system.ask("...")
    """

    def __init__(self, config: UnifiedConfig) -> None:
        self.config = config
        self._aeon_config = config.to_aeon_config()
        self._aeon_config.ensure_dirs()

        # Build bridges
        self.memory_backend = AeonMemoryBackend(self._aeon_config)
        self.llm_router = HybridLLMRouter(
            self._aeon_config,
            cloud_model=config.cloud_model,
            cloud_escalation_enabled=config.cloud_escalation_enabled,
            local_token_threshold=config.cloud_escalation_threshold_tokens,
        )

        # Register Aeon memory backend in OJ's registry (idempotent)
        aeon_cfg = self._aeon_config
        if not MemoryRegistry.contains("aeon"):
            MemoryRegistry.register("aeon")(lambda: AeonMemoryBackend(aeon_cfg))

        # Register Aeon orchestrator agent in OJ's registry (idempotent)
        if not AgentRegistry.contains("aeon_orchestrator"):
            def _make_aeon_agent(engine: Any, model: str, **kwargs: Any) -> AeonOrchestratorAgent:
                kwargs["aeon_config"] = aeon_cfg
                return AeonOrchestratorAgent(engine, model, **kwargs)

            AgentRegistry.register("aeon_orchestrator")(_make_aeon_agent)

        # Build Open Jarvis, pointing its memory backend at Aeon
        oj_config = JarvisConfig()
        oj_config.tools.storage.default_backend = "aeon"
        if config.jarvis_engine_key:
            oj_config.engine.default = config.jarvis_engine_key
        self.jarvis = Jarvis(
            config=oj_config,
            model=config.jarvis_default_model or None,
        )

        self.orchestrator = Orchestrator(config=self._aeon_config)
        self._runner_thread: Optional[threading.Thread] = None

    def start(self, *, background_runner: bool = True) -> None:
        """Start the system. Optionally launches Aeon's maintenance runner as a daemon thread."""
        if background_runner:
            self._start_runner_thread()

    def ask(
        self,
        query: str,
        *,
        agent: str = "aeon_orchestrator",
        task_type: str = "chat",
        **kwargs: Any,
    ) -> str:
        """Send a query through OJ's agent routing with Aeon memory backing.

        Args:
            query: User question or instruction.
            agent: OJ agent key. "aeon_orchestrator" (default) uses Aeon's full
                   memory + reflection loop. Use OJ's built-in agent keys
                   ("simple", "react", etc.) for OJ-native agents that still
                   read from Aeon's memory via the registered backend.
            task_type: Hint for HybridLLMRouter ("chat", "research", "code_act", …).
        """
        result = self.jarvis.ask(query, agent=agent, **kwargs)
        return result if isinstance(result, str) else str(result)

    def ingest(self, text: str, *, source: str = "open-aeon") -> Dict[str, Any]:
        """Ingest text directly into Aeon's memory layers."""
        from aeon_v1 import ingest as aeon_ingest
        return aeon_ingest(text, source=source, config=self._aeon_config)

    def search(self, query: str, *, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search Aeon's memory and return OJ-compatible result dicts."""
        from openjarvis.tools.storage._stubs import RetrievalResult
        results = self.memory_backend.retrieve(query, top_k=top_k)
        return [
            {"content": r.content, "score": r.score, "source": r.source, "metadata": r.metadata}
            for r in results
        ]

    def tick(self) -> Dict[str, Any]:
        """Run one Aeon Orchestrator maintenance cycle manually."""
        return self.orchestrator.tick()

    def close(self) -> None:
        self._stop_runner_thread()
        try:
            self.llm_router.close()
        except Exception:
            pass
        try:
            self.jarvis.close()
        except Exception:
            pass

    def __enter__(self) -> "OpenAeonSystem":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _start_runner_thread(self) -> None:
        from aeon_v1.runner import run_forever

        cfg = self._aeon_config
        poll = self.config.runner_poll_seconds
        reflect = self.config.runner_reflect_every_passes

        self._runner_thread = threading.Thread(
            target=run_forever,
            kwargs={"config": cfg, "poll_seconds": poll, "reflect_every_passes": reflect},
            daemon=True,
            name="aeon-runner",
        )
        self._runner_thread.start()

    def _stop_runner_thread(self) -> None:
        if self._runner_thread is None:
            return
        stop_path = self._aeon_config.memory_path / "runtime" / "stop_runner"
        stop_path.parent.mkdir(parents=True, exist_ok=True)
        stop_path.touch()
        self._runner_thread.join(timeout=10)
        self._runner_thread = None

    @classmethod
    def from_env(cls, base_path: Optional[Path] = None) -> "OpenAeonSystem":
        return cls(UnifiedConfig.from_env(base_path=base_path))
