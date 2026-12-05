"""The providers burnscope can call, and where to find each one's API key."""

from pydantic import BaseModel, ConfigDict


class ProviderInfo(BaseModel):
    """How to reach one provider's OpenAI-compatible API."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    """Matches the provider names in pricing.yaml."""
    base_url: str
    key_variable: str
    """Environment variable (or .env entry) that holds the API key."""
    key_url: str
    """Where to create a free API key, shown when the key is missing."""


PROVIDERS: dict[str, ProviderInfo] = {
    "groq": ProviderInfo(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        key_variable="GROQ_API_KEY",
        key_url="https://console.groq.com/keys",
    ),
    "google": ProviderInfo(
        name="google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_variable="GEMINI_API_KEY",
        key_url="https://aistudio.google.com/api-keys",
    ),
}


class UnknownProviderError(ValueError):
    """A provider name burnscope doesn't know."""


def get_provider(name: str) -> ProviderInfo:
    """Look up a provider by name, with an error that lists the known ones."""
    try:
        return PROVIDERS[name]
    except KeyError:
        known = ", ".join(sorted(PROVIDERS))
        raise UnknownProviderError(
            f"Unknown provider {name!r}. Known providers: {known}."
        ) from None
