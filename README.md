# burnscope

[![CI](https://github.com/janithyogesh/burnscope/actions/workflows/ci.yml/badge.svg)](https://github.com/janithyogesh/burnscope/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/janithyogesh/burnscope/blob/main/LICENSE)

**Find where your AI agent burns money, and how to fix it.**

![burnscope running an agent, then reporting what fixing it saved](https://raw.githubusercontent.com/janithyogesh/burnscope/main/docs/images/demo.gif)

> **Status: early (0.1).** Running agents, saving runs, three waste detectors and the
> terminal and HTML reports work. Expect changes before 1.0.

## What it does

Point burnscope at an agent and a small set of sample tasks. It runs each task several
times on a few models, records every model call, checks which runs succeeded, and
produces a report with:

- **Waste findings from real recorded runs.** Each finding has a cause, the evidence, a
  suggested fix and an estimated saving. Today it finds:
  - **prompt cache misses:** something that changes (like a timestamp) sits at the start
    of the prompt, so the provider's cache never matches and the long part is paid for
    in full on every call
  - **repeated tool calls:** the same tool called with the same arguments several times
    in one run
  - **output-limit hits:** calls cut off by `max_tokens`, often with no final answer
- **Cost per successful task** per model, including failed runs (a failed run still
  costs money).
- **Cost spread:** median (p50) and worst-case (p90) cost per run, because the same task
  can cost very different amounts from one run to the next.
- **Token breakdown:** uncached input, cached input, output and reasoning tokens.
- **Before/after comparison:** label two sets of runs (e.g. `naive` and `fixed`) and see
  what a fix really changed.

It works with free API tiers (Groq, Google AI Studio) and shows what the same runs
*would* cost at published paid rates.

## Example result

The [example support bot](#the-example-agent) has three mistakes planted on purpose.
burnscope found two of them in the recorded runs, and fixing all three made each
successful answer about 2.6× cheaper on both models (December 2026, 3 tasks; 3 runs each
on Gemini, 1 on Groq):

| model | success, naive → fixed | cost per successful task | cached input |
|---|---|---|---|
| `gemini-3.1-flash-lite` | 67% → 100% | $0.0070 → $0.0026 (2.7× cheaper) | 2% → 32% |
| `gpt-oss-20b` (Groq) | 67% → 100% | $0.0025 → $0.0010 (2.6× cheaper) | 0% → 24% |

![burnscope report comparing the naive and fixed agent](https://raw.githubusercontent.com/janithyogesh/burnscope/main/docs/images/report-light.png)

The third mistake (a `max_tokens` too low for a reasoning model) didn't cut off any calls
on these two models; on `gemini-3.8-flash`, in earlier runs, it did, and burnscope
flagged it. Costs are tiny because the tasks are tiny: what matters is the ratio, which
scales with traffic.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and a free API key (see [API keys](#api-keys)).

```bash
git clone https://github.com/janithyogesh/burnscope.git
cd burnscope
uv sync
echo "GEMINI_API_KEY=your-key" > .env

# Run the example agent's 3 tasks, 2 times each, and save the runs
uv run burnscope run examples/support_bot/tasks.yaml \
    --agent examples/support_bot/agent.py:naive_agent \
    --model google/gemini-3.1-flash-lite --label naive

# Same tasks with the fixed agent
uv run burnscope run examples/support_bot/tasks.yaml \
    --agent examples/support_bot/agent.py:fixed_agent \
    --model google/gemini-3.1-flash-lite --label fixed

# Compare: terminal summary + burnscope-report.html
uv run burnscope report --label naive --label fixed
```

Other commands: `burnscope sessions` lists saved runs, `burnscope pricing` shows the price
list. Runs are saved in `burnscope.db` (SQLite) unless you pass `--db`.

To use it on your own agent without cloning, install it from PyPI (Python 3.11+):

```bash
pip install burnscope      # or: uv tool install burnscope
burnscope --help
```

### The example agent

[`examples/support_bot`](https://github.com/janithyogesh/burnscope/tree/main/examples/support_bot) is a help bot for a made-up bookshop, with
two tools (`search_help`, `lookup_order`). `naive_agent` has three common mistakes
**planted on purpose**, so you can check that burnscope finds them:

1. the system prompt starts with the current time to the second, so the prompt cache
   never matches
2. it keeps only the latest tool exchange, so the model forgets and repeats lookups
3. `max_tokens` is set low, so reasoning models run out before answering

`fixed_agent` is the same agent with those three things fixed.

### Your own agent

An agent is one async function. Make every model call through `ctx.chat`, which takes the
same arguments as an OpenAI-style chat request and records the call:

```python
from burnscope.agent import AgentContext


async def my_agent(task_input: str, ctx: AgentContext) -> str | None:
    record = await ctx.chat([{"role": "user", "content": task_input}])
    return record.content  # the final answer, or None if there isn't one
```

Tasks go in a YAML file. Each task has an input and a check that decides if the answer
passed: `exact`, `contains`, or your own Python function:

```yaml
name: my-tasks
tasks:
  - id: capital
    input: What is the capital of France?
    check: {contains: Paris}
  - id: refund
    input: Can I return order 1093?
    check: {python: "checks.py:refund_ok"}  # def refund_ok(answer, task) -> bool
```

Then run it with `--agent my_agent.py:my_agent`. `--repeats` sets the runs per task and
model, `--model` can be given several times, and `--max-cost` stops starting new runs
once they would cost more than that (at list price).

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

## Recording model calls

burnscope calls Groq and Google AI Studio (Gemini) through their OpenAI-compatible APIs
(using the `openai` Python package, pointed at each provider's own address) and keeps a
record of every call: UTC start time, latency, retries and time spent waiting, tokens of
each kind, the raw usage report, why the model stopped, tool calls with their arguments,
the full request, and the model the API says answered (with a warning if it differs from
the one requested).

### API keys

Both providers have free API keys that need no credit card:
[Groq](https://console.groq.com/keys) and
[Google AI Studio](https://aistudio.google.com/api-keys). Put them in a `.env` file in
the project folder (it is git-ignored) or in environment variables:

```
GROQ_API_KEY=...
GEMINI_API_KEY=...
```

Keys are never printed, logged or saved. On Gemini's free tier, Google may use your
prompts to improve its products, so only send test data.

### How tokens are counted

Providers report `prompt_tokens`, `completion_tokens` and `total_tokens`, but they differ
in what those include. burnscope splits them into non-overlapping kinds so no token is
counted twice or missed. Measured on real responses in December 2026
([recorded responses](https://github.com/janithyogesh/burnscope/tree/main/tests/fixtures/responses)):

| | cached input | reasoning (thinking) |
|---|---|---|
| Groq | inside `prompt_tokens` | inside `completion_tokens`, reported as `reasoning_tokens` |
| Gemini | inside `prompt_tokens` | **not** in `completion_tokens` and not reported; only visible as `total − prompt − completion` |

The rule burnscope uses: the parts must add up to `total_tokens`. Any gap is hidden
reasoning; numbers that can't add up are an error, never a silent guess. A cache
report that is missing means 0 cached tokens.

### Rate limits

Free tiers have tight limits, so a 429 ("too many requests") is retried: burnscope waits
as long as the provider asks (Groq's `retry-after`, Gemini's `retryDelay`), otherwise
1s, 2s, 4s, ... with some randomness. If asked to wait more than a minute (likely a
daily limit), burnscope stops sending runs to that model, says why, and carries on with
the other models. A bad key or unknown model is never retried.

Free-tier limits we hit while building this (December 2026): Groq's `gpt-oss-20b` allows
about 8,000 tokens a minute and 200,000 a day, so long prompts wait about 35 s between
calls; Gemini `gemini-3.8-flash` allowed only a handful of calls a day;
`gemini-3.1-flash-lite` was the easiest to work with.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync                     # create .venv and install everything
uv run pytest               # tests
uv run ruff check           # lint
uv run ruff format          # format
uv run mypy                 # type check (strict)
```

Tests never use the network. To re-record the provider responses the tests use (about
10 tiny real calls, needs the API keys above):

```bash
uv run python scripts/probe_usage.py
```

### Releasing

Releases are published to PyPI by [a GitHub Actions workflow](https://github.com/janithyogesh/burnscope/blob/main/.github/workflows/release.yml)
using PyPI trusted publishing, so no PyPI token is stored anywhere. To release:

```bash
uv version 0.1.2                 # bump the version (also updates uv.lock)
# add the changes to CHANGELOG.md, commit and push
git tag -a v0.1.2 -m "burnscope 0.1.2"
git push origin v0.1.2           # the workflow checks, builds and publishes
```

## License

[MIT](https://github.com/janithyogesh/burnscope/blob/main/LICENSE)
