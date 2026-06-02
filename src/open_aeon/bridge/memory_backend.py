from __future__ import annotations

from typing import Any, Dict, List, Optional

from aeon_v1 import Config as AeonConfig, MemoryStore, ingest, search
from openjarvis.tools.storage._stubs import RetrievalResult


class AeonMemoryBackend:
    """Memory backend that maps Open Jarvis's MemoryHandle interface to Aeon V1.

    Open Jarvis's MemoryHandle calls store() and retrieve() on this object.
    We translate those to Aeon's ingest() / search() / MemoryStore APIs.

    Registered in OpenAeonSystem via MemoryRegistry.register("aeon") so that
    MemoryHandle lazy-resolves this backend when config.memory.default_backend
    is set to "aeon".

    MemoryHandle interface (what OJ calls):
      store(content, *, source, metadata)  → doc_id str
      retrieve(query, *, top_k)            → List[RetrievalResult]
      stats()                              → Dict
      close()                              → None
    """

    def __init__(self, aeon_config: Optional[AeonConfig] = None) -> None:
        self._config = aeon_config or AeonConfig()
        self._store = MemoryStore(self._config)

    def store(
        self,
        content: str,
        *,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Ingest content into Aeon's memory layers and return the raw memory ID."""
        result = ingest(content, source=source or "open-aeon", config=self._config)
        raw_id = (result.get("raw") or {}).get("id", "")
        return raw_id

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        **kwargs: Any,
    ) -> List[RetrievalResult]:
        """Keyword search across Aeon's memory layers, returning OJ RetrievalResults."""
        raw_results = search(query, config=self._config)[:top_k]
        results: List[RetrievalResult] = []
        for r in raw_results:
            mem = r.get("memory", {})
            content = (
                mem.get("summary")
                or mem.get("description")
                or mem.get("content")
                or mem.get("text")
                or ""
            )
            results.append(
                RetrievalResult(
                    content=content,
                    score=float(r.get("score", 0.0)),
                    source=mem.get("source", r.get("match_type", "")),
                    metadata={
                        "id": mem.get("id", ""),
                        "type": mem.get("type", ""),
                        "importance": mem.get("importance", 0.0),
                        "created": mem.get("created", ""),
                        "tags": mem.get("tags", []),
                        "aeon_backend": True,
                    },
                )
            )
        return results

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for layer in ("raw", "episodic", "semantic", "reflections", "consolidations"):
            counts[layer] = len(self._store.list_memories(layer))
        return {
            "backend": "aeon_v1",
            "base_path": str(self._config.base_path),
            "counts": counts,
            "total": sum(counts.values()),
        }

    def close(self) -> None:
        pass
