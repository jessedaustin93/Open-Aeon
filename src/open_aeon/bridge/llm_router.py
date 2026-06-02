from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from aeon_v1 import Config as AeonConfig
from aeon_v1.llm import generate_chat as aeon_generate_chat


class HybridLLMRouter:
    """Routes LLM calls between Aeon's local LM Studio and OJ's CloudEngine.

    Routing policy (all thresholds configurable):
      "reflect", "score", "chat", "search"  → local via Aeon's generate_chat()
      "research", "code_act", "agent"        → cloud via OJ CloudEngine
      token estimate >= threshold            → escalate to cloud
      local unavailable                      → cloud fallback

    This does NOT replace Aeon's llm.py internals. It's an additional routing
    layer used by OpenAeonSystem to decide where complex queries go.
    """

    LOCAL_TASK_TYPES = frozenset({"reflect", "score", "chat", "search", "memory"})
    CLOUD_TASK_TYPES = frozenset({"research", "code_act", "agent", "orchestrate", "deep"})
    DEFAULT_TOKEN_THRESHOLD = 2000

    def __init__(
        self,
        aeon_config: AeonConfig,
        *,
        cloud_model: str = "claude-sonnet-4-6",
        cloud_escalation_enabled: bool = False,
        local_token_threshold: int = DEFAULT_TOKEN_THRESHOLD,
    ) -> None:
        self._aeon_config = aeon_config
        self._cloud_model = cloud_model
        self._cloud_escalation_enabled = cloud_escalation_enabled
        self._local_threshold = local_token_threshold
        self._cloud_engine: Optional[Any] = None

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        task_type: str = "chat",
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Optional[str]:
        """Route a generation request and return the response string (or None on failure)."""
        if self._cloud_escalation_enabled and self._should_escalate(messages, task_type):
            return self._cloud_generate(
                messages,
                model=model or self._cloud_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return self._local_generate(messages, temperature=temperature, max_tokens=max_tokens)

    def _should_escalate(self, messages: List[Dict], task_type: str) -> bool:
        if task_type in self.CLOUD_TASK_TYPES:
            return True
        if task_type in self.LOCAL_TASK_TYPES:
            return False
        if not self._aeon_config.llm_enabled:
            return True
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        return (total_chars // 4) >= self._local_threshold

    def _local_generate(self, messages: List[Dict], **kwargs: Any) -> Optional[str]:
        return aeon_generate_chat(messages, self._aeon_config)

    def _cloud_generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Optional[str]:
        try:
            engine = self._get_cloud_engine()
            if engine is None:
                return None
            oj_messages = _dicts_to_messages(messages)
            result = engine.generate(
                oj_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return result.get("content") or None
        except Exception:
            return None

    def _get_cloud_engine(self) -> Optional[Any]:
        if self._cloud_engine is not None:
            return self._cloud_engine
        try:
            from openjarvis.engine.cloud import CloudEngine
            self._cloud_engine = CloudEngine()
            return self._cloud_engine
        except Exception:
            return None

    def close(self) -> None:
        if self._cloud_engine is not None:
            try:
                self._cloud_engine.close()
            except Exception:
                pass
            self._cloud_engine = None


def _dicts_to_messages(messages: List[Dict[str, str]]) -> list:
    """Convert OpenAI-style dicts to OJ Message objects."""
    from openjarvis.core.types import Message, Role

    role_map = {
        "system": Role.SYSTEM,
        "user": Role.USER,
        "assistant": Role.ASSISTANT,
        "tool": Role.TOOL,
    }
    return [
        Message(role=role_map.get(m.get("role", "user"), Role.USER), content=m.get("content", ""))
        for m in messages
    ]
