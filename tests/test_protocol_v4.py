"""Unit tests for the LibreChat v4 wire protocol module (`librememo.protocol_v4`)."""

from __future__ import annotations

from librememo import protocol_v4


def test_protocol_v4_self_test():
    """Run the protocol_v4 self-test suite (schemas, effort canonicalizers, 28-lang cues, title sanitizer)."""
    protocol_v4._run_self_test()


def test_protocol_v4_key_normalization_modes():
    """Verify key normalization across docs_4, default_6, and open_snake_case."""
    assert protocol_v4.normalize_memory_key("preferences", protocol_v4.LIBRECHAT_DOCS_4_KEYS) == "user_preferences"
    assert protocol_v4.normalize_memory_key("learned_facts", protocol_v4.DEFAULT_VALID_KEYS) == "skills"
    assert protocol_v4.normalize_memory_key("hydronic_heating_setup", None) == "hydronic_heating_setup"
    assert protocol_v4.canonicalize_reasoning_effort("max") == "xhigh"
    assert protocol_v4.canonicalize_memorization_effort("off") == "none"
