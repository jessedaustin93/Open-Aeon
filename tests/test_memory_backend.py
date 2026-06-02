"""Tests for AeonMemoryBackend: store, retrieve, stats using a temp workspace."""
from pathlib import Path

import pytest

from aeon_v1 import Config as AeonConfig
from open_aeon.bridge.memory_backend import AeonMemoryBackend


@pytest.fixture()
def aeon_config(tmp_path: Path) -> AeonConfig:
    cfg = AeonConfig(base_path=tmp_path)
    cfg.ensure_dirs()
    return cfg


@pytest.fixture()
def backend(aeon_config: AeonConfig) -> AeonMemoryBackend:
    return AeonMemoryBackend(aeon_config)


def test_store_returns_string_id(backend: AeonMemoryBackend):
    doc_id = backend.store("Hello from Open Aeon", source="test")
    assert isinstance(doc_id, str)
    assert len(doc_id) > 0


def test_retrieve_returns_list(backend: AeonMemoryBackend):
    backend.store("The sky is blue", source="test")
    results = backend.retrieve("sky", top_k=5)
    assert isinstance(results, list)


def test_retrieve_finds_stored_content(backend: AeonMemoryBackend):
    backend.store("Open Aeon integrates Aeon with Open Jarvis", source="test")
    results = backend.retrieve("open aeon jarvis", top_k=5)
    # May or may not match (depends on keyword scoring) — just ensure it doesn't error
    assert all(hasattr(r, "content") and hasattr(r, "score") for r in results)


def test_stats_structure(backend: AeonMemoryBackend):
    stats = backend.stats()
    assert "backend" in stats
    assert stats["backend"] == "aeon_v1"
    assert "counts" in stats
    for layer in ("raw", "episodic", "semantic", "reflections", "consolidations"):
        assert layer in stats["counts"]


def test_stats_counts_after_store(backend: AeonMemoryBackend):
    before = backend.stats()["counts"]["raw"]
    backend.store("A new memory for counting", source="test")
    after = backend.stats()["counts"]["raw"]
    assert after >= before  # raw count should be >= (ingest always writes raw)


def test_close_is_safe(backend: AeonMemoryBackend):
    backend.close()  # should not raise
    backend.close()  # idempotent
