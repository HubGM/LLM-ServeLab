from __future__ import annotations

import pytest

from servelab.utils.config import config_from_dict


def test_prefix_shadow_is_disabled_by_default() -> None:
    config = config_from_dict({})
    assert config.prefix.shadow_enabled is False
    assert config.prefix.block_size == 16
    assert config.prefix.block_size_source == "estimated"


def test_prefix_config_parses_shadow_limits() -> None:
    config = config_from_dict(
        {
            "prefix": {
                "shadow_enabled": True,
                "directory_mode": "trace_replay",
                "block_size": 32,
                "directory_ttl_seconds": 7,
                "max_blocks": 99,
                "shadow_timeout_ms": 3,
            }
        }
    )
    assert config.prefix.shadow_enabled is True
    assert config.prefix.directory_mode == "trace_replay"
    assert config.prefix.block_size == 32
    assert config.prefix.max_blocks == 99


def test_invalid_prefix_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        config_from_dict({"prefix": {"directory_mode": "untrusted"}})
