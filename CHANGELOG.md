# Changelog

## 0.1.2

- API keys in a `.env` file written by Windows PowerShell 5.1 (`echo KEY=... > .env`,
  which saves UTF-16) are now read; other unreadable files give a clear message instead
  of a crash.

## 0.1.1

- Model names in terminal tables are no longer cut short ("google/gemini…") in narrow
  terminals; other columns wrap their headers instead.
- Releases are published to PyPI from GitHub Actions with trusted publishing (no stored
  token).

## 0.1.0

First release: run an agent on a task file across models (`burnscope run`), save runs to
SQLite (`burnscope sessions`), and report cost per successful task, p50/p90 cost, token
breakdown and three waste detectors (prompt cache misses, repeated tool calls,
output-limit hits) in the terminal and as an HTML report (`burnscope report`).
