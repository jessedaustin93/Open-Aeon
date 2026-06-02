"""Tests for UnifiedConfig and its to_aeon_config() translation."""
from pathlib import Path

import pytest

from open_aeon.config import UnifiedConfig


def test_defaults():
    cfg = UnifiedConfig()
    assert cfg.base_path == Path(".")
    assert cfg.importance_threshold == 0.2
    assert cfg.cloud_escalation_enabled is False
    assert cfg.cloud_escalation_threshold_tokens == 2000


def test_to_aeon_config(tmp_path):
    cfg = UnifiedConfig(
        base_path=tmp_path,
        local_llm_enabled=True,
        local_llm_base_url="http://localhost:5678/v1",
        local_chat_model="my-chat-model",
        importance_threshold=0.3,
    )
    aeon = cfg.to_aeon_config()
    assert aeon.base_path == tmp_path
    assert aeon.llm_enabled is True
    assert aeon.llm_base_url == "http://localhost:5678/v1"
    assert aeon.llm_chat_model == "my-chat-model"
    assert aeon.importance_threshold == 0.3


def test_from_env_uses_base_path(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_AEON_BASE_PATH", str(tmp_path))
    cfg = UnifiedConfig.from_env()
    assert cfg.base_path == tmp_path


def test_from_env_explicit_base_path_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_AEON_BASE_PATH", "/some/other/path")
    cfg = UnifiedConfig.from_env(base_path=tmp_path)
    assert cfg.base_path == tmp_path


def test_cloud_env_vars(monkeypatch):
    monkeypatch.setenv("OPEN_AEON_CLOUD_ENABLED", "1")
    monkeypatch.setenv("OPEN_AEON_CLOUD_MODEL", "gpt-4o")
    cfg = UnifiedConfig()
    assert cfg.cloud_escalation_enabled is True
    assert cfg.cloud_model == "gpt-4o"
