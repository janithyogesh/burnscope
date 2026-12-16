"""Tests for loading API keys and the provider list (no network)."""

from pathlib import Path

import pytest

from burnscope.api_keys import MissingApiKeyError, load_api_key
from burnscope.providers.registry import UnknownProviderError, get_provider

GROQ = get_provider("groq")


def test_the_key_is_read_from_a_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=from-file\n", encoding="utf-8")

    assert load_api_key(GROQ, env).get_secret_value() == "from-file"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_a_dotenv_file_written_by_windows_powershell_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    # PowerShell 5.1's `echo GROQ_API_KEY=... > .env` writes UTF-16; others add a UTF-8 BOM.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=from-file\r\n", encoding=encoding)

    assert load_api_key(GROQ, env).get_secret_value() == "from-file"


def test_an_unreadable_dotenv_file_says_how_to_fix_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_bytes(b"GROQ_API_KEY=caf\xe9\n")  # Latin-1, not UTF-8

    with pytest.raises(MissingApiKeyError, match="not saved as UTF-8"):
        load_api_key(GROQ, env)


def test_an_environment_variable_wins_over_the_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "from-environment")
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=from-file\n", encoding="utf-8")

    assert load_api_key(GROQ, env).get_secret_value() == "from-environment"


def test_the_key_is_hidden_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "very-secret")

    key = load_api_key(GROQ, Path("missing.env"))

    assert "very-secret" not in f"{key} {key!r}"


@pytest.mark.parametrize("contents", [None, "", "GROQ_API_KEY=\n", "OTHER=x\n"])
def test_a_missing_key_says_which_variable_to_set_and_where_to_get_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: str | None
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    if contents is not None:
        env.write_text(contents, encoding="utf-8")

    with pytest.raises(MissingApiKeyError, match="GROQ_API_KEY") as info:
        load_api_key(GROQ, env)

    assert "console.groq.com/keys" in str(info.value)


def test_an_unknown_provider_lists_the_known_ones() -> None:
    with pytest.raises(UnknownProviderError, match="Known providers: google, groq"):
        get_provider("openai")
