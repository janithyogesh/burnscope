"""Write a report as one self-contained HTML file.

Everything (styles, data) is inside the file. Charts use Chart.js from a CDN; without
internet the tables and findings still show, only the charts are missing.
"""

import json
from importlib.resources import files
from pathlib import Path
from typing import Any

from jinja2 import Environment

from burnscope import __version__
from burnscope.report.data import ReportData
from burnscope.report.terminal import money, percent

CHART_JS = "https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"
TOKEN_KINDS = ("uncached_input", "cached_input", "cache_write", "output", "reasoning")


def _ratio(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}x cheaper" if value >= 1 else f"{1 / value:.1f}x dearer"


def _chart_data(report: ReportData) -> dict[str, Any]:
    """The numbers the charts need, as plain JSON."""
    return {
        "runs": [
            {
                "group": f"{group.label} · {run.target.model}",
                "task": run.task_id,
                "status": run.status,
                "cost": run.cost_usd,
                "calls": run.calls,
            }
            for group in report.labels
            for run in group.runs
        ],
        "tokens": [
            {
                "group": f"{group.label} · {m.target.model}",
                "runs": m.runs,
                **{
                    kind: getattr(m.token_costs, kind) / m.runs if m.runs else 0
                    for kind in TOKEN_KINDS
                },
            }
            for group in report.labels
            for m in group.metrics
        ],
    }


def render_html(report: ReportData) -> str:
    """The report as a complete HTML document."""
    environment = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    environment.filters["money"] = money
    environment.filters["percent"] = percent
    environment.filters["ratio"] = _ratio
    template_text = (files("burnscope.report") / "template.html").read_text(encoding="utf-8")
    # Safe inside <script>: no "</" can end the script element early.
    chart_json = json.dumps(_chart_data(report)).replace("</", "<\\/")
    return environment.from_string(template_text).render(
        report=report, chart_json=chart_json, chart_js=CHART_JS, version=__version__
    )


def write_html(report: ReportData, path: Path) -> Path:
    """Write the report to `path` and return it."""
    path.write_text(render_html(report), encoding="utf-8")
    return path
