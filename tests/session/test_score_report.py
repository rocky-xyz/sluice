"""The forward test's report and `sluice council score` (docs/specs/18)."""

import json
from datetime import timedelta

from typer.testing import CliRunner

from sluice.agents import council_score as cs
from sluice.agents.config import load_council
from sluice.cli import app
from sluice.session import score_report
from tests.agents.test_council_score import AFTER, DECIDED, prices, row  # noqa: F401


def scores_of(prices, *lines, now=AFTER) -> dict[str, cs.Scores]:  # noqa: F811
    runs = [cs._run(line) for line in lines]
    return cs.score_by_origin(runs, prices, now, "v1", "d5467f7c")


def test_the_headline_says_how_much_is_scored_and_warns_while_days_are_few(prices):  # noqa: F811
    late = row(run_id="late", decision_time=(DECIDED + timedelta(days=30)).isoformat())
    scores = scores_of(prices, row(), late)
    lines = score_report.headline(scores["scheduled"], "scheduled")
    assert lines[0] == "1 scheduled runs scored over 1 decision days."
    assert lines[1] == "1 pending; the first can be scored after 2026-12-16 21:00 UTC."
    assert lines[2:] == [score_report.TOO_FEW]
    assert score_report.headline(scores["on_demand"], "on_demand") == [
        "No on-demand runs to score yet."
    ]


def test_what_was_skipped_is_said_once_for_the_whole_archive(prices):  # noqa: F811
    others = [row(council_digest="ffffffff", origin=o) for o in ("scheduled", "on_demand")]
    text = score_report.markdown(scores_of(prices, row(), *others), "v1-d5467f7c", AFTER, 1)
    assert text.count("Skipped") == 2
    assert "Skipped 2 runs of another council version." in text
    assert "Skipped 1 archive lines that could not be read." in text


def test_few_days_are_counted_in_each_part_alone(prices, monkeypatch):  # noqa: F811
    monkeypatch.setattr(score_report, "MIN_DAYS", 2)
    earlier = "2026-10-30T21:30:00+00:00"
    demanded = [row(origin="on_demand"), row(origin="on_demand", decision_time=earlier)]
    scores = scores_of(prices, row(), *demanded)
    # two days in all, one of them scheduled
    assert score_report.TOO_FEW in score_report.headline(scores["scheduled"], "scheduled")


def test_every_forecaster_has_a_row_and_volatility_has_no_edge_over_itself(prices):  # noqa: F811
    table = score_report.rows(scores_of(prices, row())["scheduled"])
    assert [r[0] for r in table] == [
        "pooled", "member gemini", "member qwen", "baseline: volatility", "baseline: 1/3 each",
    ]  # fmt: skip
    assert table[0][1] == f"{(0.3**2 + 0.6**2) / 2:.4f} (1)"
    assert table[3][3] == "–"


def test_the_markdown_lists_each_run_with_its_outcome(prices):  # noqa: F811
    text = score_report.markdown(scores_of(prices, row()), "v1-d5467f7c", AFTER)
    assert "| NVDA | 2026-11-02 21:30 | +8.91% | up | 0.30 / 0.30 / 0.40 |" in text
    assert "Chair's direction right: 1/1." in text


def test_the_scheduled_runs_come_first_and_the_others_apart(prices):  # noqa: F811
    lines = row(), row(run_id="d", origin="on_demand", chair={"rating": "sell"})
    text = score_report.markdown(scores_of(prices, *lines), "v1-d5467f7c", AFTER)
    first, second = text.split("## On-demand runs")
    assert "| overweight |" in first and "| sell |" not in first
    assert "1 scheduled runs scored" in first and score_report.SELECTED not in first
    assert "| sell |" in second and "| overweight |" not in second
    assert score_report.SELECTED in second


def test_with_on_demand_runs_only_the_forward_test_has_no_numbers(prices):  # noqa: F811
    text = score_report.markdown(scores_of(prices, row(origin="on_demand")), "v1", AFTER)
    first, second = text.split("## On-demand runs")
    assert "No scheduled runs to score yet." in first and "pooled" not in first
    assert "| pooled |" in second


def test_only_pending_runs_are_listed_with_their_reason(prices):  # noqa: F811
    scores = scores_of(prices, row(), now=DECIDED + timedelta(days=1))
    text = score_report.markdown(scores, "v1-d5467f7c", DECIDED + timedelta(days=1))
    assert "### Runs" not in text
    assert "- NVDA 2026-11-02 21:30 UTC: the window closes at 2026-11-16 21:00 UTC" in text


# --- the command ---


def _archive(tmp_path, *lines) -> str:
    path = tmp_path / "archive.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return str(path)


def test_the_command_scores_the_current_council_and_writes_the_report(prices, tmp_path):  # noqa: F811
    digest = load_council("v1").digest
    archive = _archive(tmp_path, row(council_digest=digest))
    out = tmp_path / "scores.md"
    result = CliRunner().invoke(app, [
        "council", "score", "--archive", archive, "--out", str(out),
        "--prices", str(tmp_path / "prices.db"),
    ], env={"COLUMNS": "200"})  # fmt: skip
    assert result.exit_code == 0, result.output
    assert f"Council v1-{digest}" in result.output
    assert "1 scheduled runs scored over 1 decision days." in result.output
    assert "baseline: volatility" in result.output
    assert out.read_text().startswith(f"# Council forward test: v1-{digest}")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["archive.jsonl", "prices.db", "scores.md"]


def test_with_nothing_to_score_the_command_says_so_and_writes_nothing(tmp_path):
    out = tmp_path / "scores.md"
    archive = _archive(tmp_path, row(council_digest="ffffffff"))
    result = CliRunner().invoke(app, [
        "council", "score", "--archive", archive, "--out", str(out),
        "--prices", str(tmp_path / "prices.db"),
    ], env={"COLUMNS": "200"})  # fmt: skip
    assert result.exit_code == 0
    assert "No archived runs of council v1-" in result.output
    assert "Skipped 1 runs of another council version." in result.output
    assert not out.exists()
