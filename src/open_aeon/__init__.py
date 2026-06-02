from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("open-aeon")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

from .config import UnifiedConfig
from .system import OpenAeonSystem
from .bridge.memory_backend import AeonMemoryBackend
from .bridge.llm_router import HybridLLMRouter
from .bridge.orchestrator_agent import AeonOrchestratorAgent

__all__ = [
    "OpenAeonSystem",
    "UnifiedConfig",
    "AeonMemoryBackend",
    "HybridLLMRouter",
    "AeonOrchestratorAgent",
    "__version__",
]
