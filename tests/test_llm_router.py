"""Tests for HybridLLMRouter routing policy (no real LLM calls)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aeon_v1 import Config as AeonConfig
from open_aeon.bridge.llm_router import HybridLLMRouter, _dicts_to_messages


@pytest.fixture()
def aeon_config(tmp_path: Path) -> AeonConfig:
    cfg = AeonConfig(base_path=tmp_path)
    cfg.llm_enabled = False  # no real LM Studio in tests
    return cfg


@pytest.fixture()
def router(aeon_config: AeonConfig) -> HybridLLMRouter:
    return HybridLLMRouter(
        aeon_config,
        cloud_model="test-cloud-model",
        cloud_escalation_enabled=True,
        local_token_threshold=100,
    )


def test_local_task_types_never_escalate(router: HybridLLMRouter):
    msgs = [{"role": "user", "content": "hi"}]
    for task in ("chat", "reflect", "score", "search", "memory"):
        assert router._should_escalate(msgs, task) is False


def test_cloud_task_types_always_escalate(router: HybridLLMRouter):
    msgs = [{"role": "user", "content": "hi"}]
    for task in ("research", "code_act", "agent", "orchestrate", "deep"):
        assert router._should_escalate(msgs, task) is True


def test_token_threshold_triggers_escalation(router: HybridLLMRouter):
    long_content = "word " * 500  # ~2500 chars → ~625 tokens > threshold 100
    msgs = [{"role": "user", "content": long_content}]
    assert router._should_escalate(msgs, "unknown") is True


def test_short_unknown_task_stays_local(router: HybridLLMRouter):
    short_msgs = [{"role": "user", "content": "hi"}]
    router._aeon_config.llm_enabled = True
    assert router._should_escalate(short_msgs, "unknown") is False


def test_local_unavailable_escalates(router: HybridLLMRouter):
    router._aeon_config.llm_enabled = False
    msgs = [{"role": "user", "content": "hi"}]
    assert router._should_escalate(msgs, "unknown") is True


def test_cloud_disabled_skips_escalation(aeon_config: AeonConfig):
    router = HybridLLMRouter(
        aeon_config,
        cloud_escalation_enabled=False,
        local_token_threshold=1,
    )
    msgs = [{"role": "user", "content": "a" * 10000}]
    # With cloud disabled, generate() should always try local regardless
    with patch.object(router, "_local_generate", return_value="local-response") as mock_local:
        result = router.generate(msgs, task_type="research")
    mock_local.assert_called_once()
    assert result == "local-response"


def test_dicts_to_messages_converts_roles():
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    from openjarvis.core.types import Role
    result = _dicts_to_messages(msgs)
    assert result[0].role == Role.SYSTEM
    assert result[1].role == Role.USER
    assert result[2].role == Role.ASSISTANT
    assert result[1].content == "Hello"


def test_generate_falls_back_to_none_when_local_fails(router: HybridLLMRouter):
    with patch.object(router, "_local_generate", return_value=None):
        result = router.generate([{"role": "user", "content": "hi"}], task_type="chat")
    assert result is None


def test_close_is_idempotent(router: HybridLLMRouter):
    router.close()
    router.close()
