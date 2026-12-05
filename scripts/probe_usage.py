"""Make a few tiny real calls to each provider and save the raw responses.

The providers' docs don't say exactly how cached and reasoning tokens are reported,
so we measure instead of guessing. Each probe's full response body is saved under
tests/fixtures/responses/<provider>/<probe>.json, where tests use it as recorded data.

This is a development script: tests never run it. It needs API keys in environment
variables or a .env file (GROQ_API_KEY, GEMINI_API_KEY) and makes 5 calls per provider,
well within free-tier limits.

    uv run python scripts/probe_usage.py                 # both providers
    uv run python scripts/probe_usage.py --provider groq
    uv run python scripts/probe_usage.py --cache-only 3 --delay 2   # cache check only
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "responses"

# Only these response headers are saved: rate-limit information, nothing that could
# identify an account. An allowlist, so an unexpected header is never saved by accident.
SAVED_HEADER_PREFIXES = ("x-ratelimit-", "retry-after")


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_variable: str
    model: str
    extra_params: dict[str, Any] = field(default_factory=dict)


PROVIDERS = {
    "groq": Provider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        key_variable="GROQ_API_KEY",
        model="openai/gpt-oss-20b",
    ),
    "google": Provider(
        name="google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_variable="GEMINI_API_KEY",
        model="gemini-3.1-flash-lite",
    ),
}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def long_handbook(rules: int) -> str:
    """A long, fixed system prompt: the same text every time, so it can be cached.

    About 30 tokens per rule. Generated, not hand-written, so it is easy to resize.
    """
    topics = ["refunds", "shipping", "warranties", "exchanges", "gift cards", "loyalty points"]
    actions = ["must be approved by", "should be logged by", "can be handled by"]
    roles = ["a shift lead", "the store manager", "any trained assistant", "the regional office"]
    lines = ["You are a helpful assistant for a small bookshop. Store handbook:"]
    for i in range(1, rules + 1):
        topic = topics[i % len(topics)]
        action = actions[i % len(actions)]
        role = roles[i % len(roles)]
        lines.append(
            f"Rule {i}: requests about {topic} worth more than {i * 7} dollars {action} "
            f"{role}, and the customer gets a written note within {i % 9 + 1} working days."
        )
    return "\n".join(lines)


def probes(cache_rules: int) -> list[tuple[str, dict[str, Any]]]:
    """(probe name, request arguments) in the order they are sent."""
    handbook = long_handbook(cache_rules)
    cache_request = {
        "messages": [
            {"role": "system", "content": handbook},
            {"role": "user", "content": "In one sentence: who approves refunds?"},
        ]
    }
    return [
        ("short", {"messages": [{"role": "user", "content": "Reply with one word: hello."}]}),
        # Same long prompt twice: the second call should report cached tokens.
        ("cache_first", cache_request),
        ("cache_second", cache_request),
        (
            "tool_call",
            {
                "messages": [{"role": "user", "content": "What's the weather in Colombo?"}],
                "tools": [WEATHER_TOOL],
                "tool_choice": "auto",
            },
        ),
        (
            "reasoning",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "A shelf holds 12 books. Three shelves are full and a "
                        "fourth is half full. How many books? Answer with the number only.",
                    }
                ],
                "reasoning_effort": "low",
            },
        ),
    ]


def cache_probes(cache_rules: int, repeats: int) -> list[tuple[str, dict[str, Any]]]:
    """The same long prompt sent several times, to see when cached tokens are reported."""
    request = probes(cache_rules)[1][1]
    return [(f"cache_repeat_{i}", request) for i in range(1, repeats + 1)]


def saved_headers(headers: Any) -> dict[str, str]:
    """Keep only the allowlisted rate-limit headers."""
    return {
        name.lower(): value
        for name, value in headers.items()
        if name.lower().startswith(SAVED_HEADER_PREFIXES)
    }


def call(
    client: openai.OpenAI, provider: Provider, request: dict[str, Any]
) -> tuple[int, dict[str, str], Any, str, float]:
    """Send one request. Returns status, headers, body, UTC start time, latency in seconds."""
    started_at = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=provider.model, **request, **provider.extra_params
        )
        response = raw.http_response
    except openai.APIStatusError as error:  # keep error responses too, e.g. a 429
        response = error.response
    latency = time.perf_counter() - start
    return (
        response.status_code,
        saved_headers(response.headers),
        response.json(),
        started_at,
        latency,
    )


def check_no_key(text: str, key: str) -> None:
    """Refuse to save anything that contains the API key."""
    if key and key in text:
        raise SystemExit("Refusing to save a response that contains the API key.")


def probe_provider(
    provider: Provider, requests: list[tuple[str, dict[str, Any]]], delay: float
) -> None:
    key = os.environ.get(provider.key_variable, "")
    if not key:
        print(f"Skipping {provider.name}: set {provider.key_variable} in your .env file.")
        return
    client = openai.OpenAI(base_url=provider.base_url, api_key=key, max_retries=0)
    out_dir = FIXTURES / provider.name
    out_dir.mkdir(parents=True, exist_ok=True)

    for index, (name, request) in enumerate(requests):
        if index:
            time.sleep(delay)  # stay well inside free-tier per-minute limits
        status, headers, body, started_at, latency = call(client, provider, request)
        record = {
            "probe": name,
            "provider": provider.name,
            "base_url": provider.base_url,
            "requested_model": provider.model,
            "started_at": started_at,
            "latency_s": round(latency, 3),
            "status": status,
            "request": request,
            "headers": headers,
            "body": body,
        }
        text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
        check_no_key(text, key)
        (out_dir / f"{name}.json").write_text(text, encoding="utf-8")
        usage = body.get("usage") if isinstance(body, dict) else None
        print(f"{provider.name:7} {name:13} status {status}  usage {json.dumps(usage)}")
        if status == 429:
            print("  Rate limited: stopping this provider. Try again later.")
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=sorted(PROVIDERS), action="append")
    parser.add_argument("--delay", type=float, default=30.0, help="seconds between calls")
    parser.add_argument("--cache-rules", type=int, default=100, help="length of the long prompt")
    parser.add_argument(
        "--cache-only",
        type=int,
        metavar="N",
        help="only send the long prompt N times (saved as cache_repeat_<i>.json)",
    )
    args = parser.parse_args()

    load_dotenv()  # reads .env if present; real environment variables win
    if args.cache_only:
        requests = cache_probes(args.cache_rules, args.cache_only)
    else:
        requests = probes(args.cache_rules)
    for name in args.provider or sorted(PROVIDERS):
        probe_provider(PROVIDERS[name], requests, args.delay)


if __name__ == "__main__":
    main()
