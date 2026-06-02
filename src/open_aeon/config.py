from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from aeon_v1 import Config as AeonConfig


@dataclass
class UnifiedConfig:
    """Single config object that drives both Open Jarvis and Aeon V1.

    Environment variable precedence (higher overrides lower):
      1. Explicit constructor arguments
      2. OPEN_AEON_* env vars (this project)
      3. AEON_V1_* env vars (Aeon's existing vars, respected as-is)
      4. OJ's own config file (~/.openjarvis/config.toml, handled by OJ internally)
    """

    # Base workspace path — memory/ and vault/ live under here
    base_path: Path = field(default_factory=lambda: Path("."))

    # Aeon memory paths (default to base_path subdirs)
    memory_path: Optional[Path] = None
    vault_path: Optional[Path] = None
    importance_threshold: float = 0.2

    # Local LLM — reads Aeon's own env vars by default
    local_llm_enabled: bool = field(
        default_factory=lambda: os.environ.get("AEON_V1_LLM", "0") == "1"
    )
    local_llm_base_url: str = field(
        default_factory=lambda: os.environ.get("AEON_V1_LLM_BASE_URL", "http://localhost:1234/v1")
    )
    local_chat_model: str = field(
        default_factory=lambda: os.environ.get("AEON_V1_LLM_CHAT_MODEL", "local-model")
    )
    local_general_model: str = field(
        default_factory=lambda: os.environ.get("AEON_V1_LLM_MODEL", "local-model")
    )
    local_deep_model: str = field(
        default_factory=lambda: os.environ.get("AEON_V1_LLM_DEEP_MODEL", "local-model")
    )
    local_search_model: str = field(
        default_factory=lambda: os.environ.get("AEON_V1_LLM_SEARCH_MODEL", "local-model")
    )

    # Cloud LLM escalation — off by default, opt-in
    cloud_model: str = field(
        default_factory=lambda: os.environ.get("OPEN_AEON_CLOUD_MODEL", "claude-sonnet-4-6")
    )
    cloud_escalation_enabled: bool = field(
        default_factory=lambda: os.environ.get("OPEN_AEON_CLOUD_ENABLED", "0") == "1"
    )
    # Estimated token count above which a query escalates to cloud
    cloud_escalation_threshold_tokens: int = 2000

    # Open Jarvis engine selection
    jarvis_engine_key: str = field(
        default_factory=lambda: os.environ.get("OPEN_AEON_ENGINE", "ollama")
    )
    jarvis_default_model: str = field(
        default_factory=lambda: os.environ.get("OPEN_AEON_MODEL", "")
    )

    # Background runner tuning
    runner_poll_seconds: float = 5.0
    runner_reflect_every_passes: int = 0  # 0 = use Aeon's Config default

    def to_aeon_config(self) -> AeonConfig:
        """Build an AeonConfig from this UnifiedConfig."""
        cfg = AeonConfig(base_path=self.base_path)
        if self.memory_path:
            cfg.memory_path = self.memory_path
        if self.vault_path:
            cfg.vault_path = self.vault_path
        cfg.importance_threshold = self.importance_threshold
        cfg.llm_enabled = self.local_llm_enabled
        cfg.llm_base_url = self.local_llm_base_url
        cfg.llm_chat_model = self.local_chat_model
        cfg.llm_model = self.local_general_model
        cfg.llm_deep_model = self.local_deep_model
        cfg.llm_search_model = self.local_search_model
        return cfg

    @classmethod
    def from_env(cls, base_path: Optional[Path] = None) -> "UnifiedConfig":
        return cls(
            base_path=base_path or Path(os.environ.get("OPEN_AEON_BASE_PATH", "."))
        )
