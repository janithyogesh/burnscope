"""Load API keys from environment variables or a .env file, without ever showing them.

Keys are returned as pydantic `SecretStr`, which prints as '**********', so a key
can't end up in a log, an error message or a saved record by accident.
"""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

from burnscope.providers.registry import ProviderInfo

DEFAULT_ENV_FILE = Path(".env")


class MissingApiKeyError(RuntimeError):
    """No API key was found for a provider."""


def load_api_key(provider: ProviderInfo, env_file: Path = DEFAULT_ENV_FILE) -> SecretStr:
    """Return the provider's API key.

    A real environment variable wins over the same name in `env_file`. The .env file is
    read without changing `os.environ`.
    """
    name = provider.key_variable
    value = os.environ.get(name)
    if not value and env_file.is_file():
        try:
            value = dotenv_values(env_file, encoding=_env_file_encoding(env_file)).get(name)
        except UnicodeDecodeError as error:
            raise MissingApiKeyError(
                f"Could not read {env_file}: it is not saved as UTF-8 text. Save it as "
                f"UTF-8 (e.g. in VS Code or Notepad) with a line '{name}=...'."
            ) from error
    if not value or not value.strip():
        raise MissingApiKeyError(
            f"No API key for {provider.name}. Set {name} in your environment or add a line "
            f"'{name}=...' to {env_file}. You can create a free key at {provider.key_url}."
        )
    return SecretStr(value.strip())


def _env_file_encoding(env_file: Path) -> str:
    """The .env file's text encoding.

    Windows PowerShell 5.1 writes `echo KEY=... > .env` as UTF-16 (the file starts with
    a byte-order mark), and some editors add a mark to UTF-8 files; read both.
    """
    start = env_file.read_bytes()[:3]
    if start.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if start == b"\xef\xbb\xbf":
        return "utf-8-sig"
    return "utf-8"
