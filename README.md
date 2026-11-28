# burnscope

[![CI](https://github.com/janithyogesh/burnscope/actions/workflows/ci.yml/badge.svg)](https://github.com/janithyogesh/burnscope/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Find where your AI agent burns money, and how to fix it.**

> **Status: early development.** Only `burnscope --version` and `burnscope pricing` work
> so far. This README describes what Version 1 will do.

## What it will do

Point burnscope at an agent and a small set of sample tasks. It runs each task several
times on a few models, records every model call, checks which runs succeeded, and
produces a report with:

- **Waste findings from real recorded runs.** Each finding has a cause, a suggested fix
  and an estimated saving. For example:
  - prompt cache missed on most calls because something that changes (like a timestamp)
    sits at the start of the prompt
  - the same tool called with the same arguments several times in one run
  - runs hitting the output token limit with no final answer
  - steps where a cheaper model would likely be enough
- **Cost per successful task** per model, including retries and failed runs.
- **Cost spread:** median (p50) and worst-case (p90) cost per run.
- **Token breakdown:** uncached input, cached input, cache writes, output and reasoning
  tokens.

Version 1 works with free API tiers (Groq, Google AI Studio, local Ollama) and shows what
the same runs *would* cost at published paid rates.

## Prices

burnscope ships with a price list (`src/burnscope/data/pricing.yaml`). Show it with:

```bash
uv run burnscope pricing                 # prices today, with warnings
uv run burnscope pricing --on 2027-01-01 # prices on another date
uv run burnscope pricing --file my-prices.yaml
```

How costs are worked out:

- **Paid-tier list prices.** Even when you run on a free tier, costs are shown at the
  provider's paid (Standard tier) list price: what the same calls would cost if you were
  paying. Otherwise every cost would be $0.
- **Prices by date.** Prices change on fixed dates, so each price has the date it applies
  from. A run is priced by **the UTC date on which it started**.
- **Exact model IDs.** Prices are looked up by the exact model ID. An unknown model is an
  error, never a silent $0.
- **Models without a paid price.** A model can borrow the price of the same model sold by
  another provider (shown as "borrowed from ..."), or be marked `unpriced`; an unpriced
  model reports tokens only and is left out of cost comparisons.
- `burnscope pricing` warns (but never stops) when a price was last checked more than
  30 days ago, could not be verified, or changes within the next 60 days.

Included models (prices checked 2026-11-28):

| provider | model | source |
|---|---|---|
| Groq | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | [Groq model pages](https://console.groq.com/docs/models) |
| Google AI Studio | `gemini-3.8-flash`, `gemini-3.1-flash-lite` | [Gemini API pricing](https://aistudio.google.com/docs/pricing) |

Left out on purpose: Groq's `qwen/qwen3.8-27b`, because it is a preview model that can be
removed at short notice; Groq's Llama models, which have no public per-token price;
`gemini-2.5-flash` and `gemini-2.5-pro`, which are rerouted to other models from
2026-12-01; and Gemma 4 on Google AI Studio, which has no paid price. Local Ollama models
will be added later.

Known limitations: Standard tier only (no batch, flex or priority prices), no long-prompt
price tiers, no per-hour cache storage cost, no grounding or other tool fees, and
text-token prices only.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/janithyogesh/burnscope.git
cd burnscope
uv sync                     # create .venv and install everything

uv run burnscope --version  # try the CLI
uv run pytest               # tests
uv run ruff check           # lint
uv run ruff format          # format
uv run mypy                 # type check (strict)
```

## License

[MIT](LICENSE)
