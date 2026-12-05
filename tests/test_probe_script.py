"""Checks on the safety parts of scripts/probe_usage.py (no network)."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "probe_usage.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("probe_usage", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


probe = load_script()


def test_only_rate_limit_headers_are_saved() -> None:
    headers = {
        "x-ratelimit-remaining-tokens": "7000",
        "Retry-After": "2",
        "Set-Cookie": "session=secret",
        "x-request-id": "req_123",
        "authorization": "Bearer abc",
    }

    assert probe.saved_headers(headers) == {
        "x-ratelimit-remaining-tokens": "7000",
        "retry-after": "2",
    }


def test_a_response_containing_the_key_is_never_saved() -> None:
    with pytest.raises(SystemExit, match="contains the API key"):
        probe.check_no_key('{"echo": "gsk_secret123"}', "gsk_secret123")

    probe.check_no_key('{"ok": true}', "gsk_secret123")  # no error


def test_the_cache_probe_sends_the_same_long_prompt_twice() -> None:
    requests = dict(probe.probes(cache_rules=100))

    assert requests["cache_first"] == requests["cache_second"]
    assert len(probe.long_handbook(100)) > 10_000  # long enough to be cacheable
