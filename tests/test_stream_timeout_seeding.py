"""--stream-timeout seeded provider_configs by walking the provider registry (list_providers), which
coupled argument parsing to registry import side effects and applied the flag to providers the CLI has no flags for
(onnx). The provider set now comes from the PROVIDER_FLAGS table, the CLI's one provider source."""
from __future__ import annotations

from unittest import mock

from llmkit import cli_client
from llmkit.cli_options import options_for
from llmkit.cli_parser import PROVIDER_FLAGS, build_parser


def _args():
    return options_for(
        build_parser().parse_args(["complete", "hi", "--stream-timeout", "120"])
    ).config


def test_the_registry_is_not_walked():
    with mock.patch("llmkit.providers.list_providers", side_effect=AssertionError("registry walked")):
        cfg = cli_client._provider_configs(_args())
    assert cfg


def test_exactly_the_table_providers_get_the_timeout():
    cfg = cli_client._provider_configs(_args())
    assert set(cfg) == {row[2] for row in PROVIDER_FLAGS}
    assert all(c["stream_timeout"] == 120 and c["type"] == k for k, c in cfg.items())


def test_no_flag_no_entries():
    args = options_for(build_parser().parse_args(["complete", "hi"])).config
    assert "stream_timeout" not in str(cli_client._provider_configs(args))
