from rich.console import Console

from sluice.agents.state import Gap, Inputs, Meta, Report
from sluice.session.report import inputs_section, reports_section
from tests.session.test_panel import RUNNING


def text_of(parts) -> str:
    console = Console(width=100, record=True)
    for part in parts:
        console.print(part)
    return console.export_text()


def meta() -> Meta:
    return Meta(
        run_id="NVDA_x", ticker="NVDA", decision_time=RUNNING, mode="adhoc",
        config_version="t1", config_digest="abc12345", repeat=0,
    )  # fmt: skip


def test_the_inputs_section_names_the_run_and_its_gaps():
    gap = Gap(kind="fundamentals", reason="fetch failed: rate or daily limit reached")
    text = text_of(inputs_section({"meta": meta(), "inputs": Inputs(gaps=[gap])}))
    order = ["I. Inputs", "Run", "NVDA_x", "Gap in fundamentals", "rate or daily limit"]
    at = 0
    for part in order:  # each one after the one before
        at = text.index(part, at)
    # the analysts fetch with tools: no counts of prefetched data, which would read 0
    assert "News items" not in text and "Price indicators" not in text


def test_the_reports_come_in_the_fixed_order_with_markdown_rendered():
    reports = {
        "news": Report(text="**Key events**\n1. Demand is strong [N1]."),
        "market": Report(text="Trend is up [P:ret_5d]."),
    }
    text = text_of(reports_section({"meta": meta(), "reports": reports}))
    at = 0
    for part in ["II. Analyst reports", "Market analyst", "News analyst", "Key events"]:
        at = text.index(part, at)
    assert "**" not in text
    assert reports_section({"meta": meta()}) == []
