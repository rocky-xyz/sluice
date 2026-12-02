"""A council run in the terminal session (docs/specs/13, task 14.7): fake models only."""

import json
import shutil
from pathlib import Path

import pytest
from rich.console import Console

from sluice.agents import council_archive
from sluice.agents.config import load_config, load_council
from sluice.costs import CHAIR_TOKENS, MEMBER_TOKENS, Tally, analyst_calls, council_estimate
from sluice.session import flow
from sluice.session import run as session
from sluice.session.flow import Plan
from sluice.session.panel import Board, council_steps, model_name
from sluice.session.report import council_report, save_council
from tests.agents.test_council import (
    COUNCIL,
    MEMBERS,
    Panel,
    chair_answer,
    council,
    go,
    stocked,  # noqa: F401
)
from tests.agents.test_pipeline import CLOSE, CONFIG
from tests.session.test_report import text_of

SHIPPED = Path(__file__).parents[2] / "configs"
KEYS = {"DEEPSEEK_API_KEY": "d", "OPENROUTER_API_KEY": "o", "ANTHROPIC_API_KEY": "a"}


@pytest.fixture
def root(tmp_path):
    for folder in ("pipeline", "council"):
        shutil.copytree(SHIPPED / folder, tmp_path / "configs" / folder)
    return tmp_path / "configs"


def text_of_board(b: Board) -> str:
    console = Console(width=120, height=40, record=True)
    console.print(b.render())
    return console.export_text()


# --- offering the council ---


def test_with_every_key_the_current_council_is_offered(root):
    council_config, pipeline = flow.offer_council("NVDA", KEYS, root)
    assert council_config.version == "v1"
    assert pipeline.version == council_config.pipeline == "v3"


def test_a_missing_key_names_what_is_missing(root):
    keys = {"DEEPSEEK_API_KEY": "d", "OPENROUTER_API_KEY": " "}
    reason = flow.offer_council("NVDA", keys, root)
    assert reason == "ANTHROPIC_API_KEY, OPENROUTER_API_KEY not set (put them in .env)"


def test_the_benchmark_itself_gets_no_council(root):
    assert "benchmark" in flow.offer_council("spy", KEYS, root)


def test_without_a_council_config_none_is_offered(root):
    shutil.rmtree(root / "council")
    assert flow.offer_council("NVDA", KEYS, root).startswith("no council config to run")


def test_the_council_list_line_and_summary(root):
    council_config = load_council("v1", root)
    assert flow.council_line(council_config) == (
        "gemini · qwen · deepseek → chair opus-5-5 (pipeline v3)"
    )
    plan = Plan("NVDA", "adhoc", None, "v3", "v1")
    estimate = council_estimate(council_config.members.values(), council_config.chair.model, [])
    pipeline = load_config("v3", root)
    text = text_of([flow.council_summary(plan, council_config, pipeline, estimate)])
    assert "not backtested" in text
    assert "member qwen: qwen4-max" in text and "chair: opus-5-5, effort high" in text
    assert "analysts not included" in text


def test_councils_are_not_pipeline_configs(root):
    assert "v1" in flow.council_names(root)
    assert all(not name.startswith("council") for name in flow.config_names(root))


def test_a_remembered_council_comes_back_and_a_pipeline_pick_forgets_it(root, tmp_path):
    path = tmp_path / "last.json"
    flow.save_last(Plan("NVDA", "adhoc", None, "v3", "v1"), True, path)
    assert flow.load_last(path, root)["council"] == "v1"
    flow.save_last(Plan("NVDA", "adhoc", None, "v3"), True, path)
    assert "council" not in json.loads(path.read_text())


# --- the estimate ---


def _saved(folder: Path, name: str, version: str, usage: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps({"meta": {"config_version": version}, "usage": usage}))


def _call(role, model="deepseek-v4-pro", tokens_in=1_000_000, tokens_out=0):
    return {"role": role, "model": model, "input_tokens": tokens_in, "output_tokens": tokens_out}


def test_the_estimate_averages_the_analysts_of_saved_runs(tmp_path):
    sessions = tmp_path / "sessions"
    _saved(sessions, "a.json", "v3", [_call("news_analyst"), _call("research_manager")])
    _saved(sessions, "b.json", "v3", [_call("news_analyst"), _call("market_analyst")])
    _saved(sessions, "c.json", "v1", [_call("news_analyst")])
    (sessions / "broken.json").write_text("{")
    runs = analyst_calls("v3", sessions)
    assert len(runs) == 2

    members, chair = ["deepseek-v4-pro"], "claude-opus-5-5"
    without = council_estimate(members, chair, [])
    with_analysts = council_estimate(members, chair, runs)
    by_hand = (MEMBER_TOKENS[0] * 1.32 + MEMBER_TOKENS[1] * 3.96) / 1e6
    by_hand += (CHAIR_TOKENS[0] * 4 + CHAIR_TOKENS[1] * 20) / 1e6
    assert without.dollars == pytest.approx(by_hand)
    assert not without.analysts_included
    # one run with one analyst million, one with two: 1.5 million at $1.32
    assert with_analysts.dollars == pytest.approx(by_hand + 1.5 * 1.32)
    assert with_analysts.describe().startswith("about $")
    assert "not included" not in with_analysts.describe()


def test_an_unpriced_model_is_named(tmp_path):
    estimate = council_estimate(["openrouter:x/unknown"], "claude-opus-5-5", [])
    assert estimate.unpriced == ("openrouter:x/unknown",)
    assert "no price for openrouter:x/unknown" in estimate.describe()


# --- the panel ---


def test_the_council_panel_lists_its_steps():
    steps = council_steps(COUNCIL, CONFIG)
    assert [s.label for s in steps] == [
        "Price bands",
        "Gather data",
        "Market analyst",
        "News analyst",
        "Fundamentals analyst",
        "Member gemini (gemini-4-argon)",
        "Member qwen (qwen4-max)",
        "Member deepseek (pro)",
        "Pool members",
        "Chair (opus-5-5)",
    ]


@pytest.mark.parametrize("name, short", [
    ("deepseek-v4-pro", "pro"), ("openrouter:google/gemini-4-argon", "gemini-4-argon"),
    ("claude-opus-5-5", "opus-5-5"),
])  # fmt: skip
def test_short_model_names(name, short):
    assert model_name(name) == short


def _board():
    return Board("sluice · NVDA", CONFIG, Tally(), steps=council_steps(COUNCIL, CONFIG))


def test_a_council_run_moves_every_step_along(stocked, tmp_path):  # noqa: F811
    b, console = _board(), Console(record=True, width=100)
    graph = council(stocked, tmp_path, Panel(), on_event=session.listener(b, console, False))
    state = session.execute_run(graph, "x", lambda: go(graph), b, console, live=False)
    assert state["meta"].status == "ok"
    assert all(step.status == "done" for step in b.steps)
    text = console.export_text()
    assert "Member qwen (qwen4-max) done" in text and "Chair done" in text
    assert "overweight" in text_of_board(b)  # the chair's rating is the latest output


def test_a_stored_council_run_shows_every_step_from_its_checkpoint(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel()))
    b = _board()
    b.mark_stored(state)
    assert all(step.stored for step in b.steps)


# --- the report, the saved state and the archive ---


def test_the_report_shows_bounds_members_median_and_the_chair(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel()))
    text = text_of(council_report(state, COUNCIL))
    order = ["not backtested", "I. Inputs", "II. Analyst reports", "III. Scenarios",
             "up above +", "base ", "down below ", "gemini", "qwen4-max", "median",
             "0.30", "Dispersion 0.20 (medium)", "SUMMARY-ONE", "IV. Chair (opus-5-5)",
             "overweight", "confidence 0.55", "Consensus", "Disagreements", "Watch",
             "Next month's orders"]  # fmt: skip
    at = 0
    for part in order:
        at = text.index(part, at)


def test_a_failed_run_reports_why_without_scenarios(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel(chair=[chair_answer("N9")])))
    text = text_of(council_report(state, COUNCIL))
    assert "III. Scenarios" in text  # the members did answer
    assert "No rating: chair (claude-opus-5-5)" in text


def test_the_council_state_is_saved_whole(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel()))
    saved = json.loads(save_council(state, tmp_path / "sessions").read_text())
    assert set(saved["views"]) == set(MEMBERS)
    assert saved["chair"]["rating"] == "overweight"


def test_a_successful_run_is_archived_once(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel(members={"gemini": [_view_off_by(0.005)]})))
    archive = tmp_path / "council" / "archive.jsonl"
    assert council_archive.append(state, COUNCIL, archive)
    assert not council_archive.append(state, COUNCIL, archive)
    [line] = archive.read_text().splitlines()
    row = json.loads(line)
    assert row["run_id"] == state["meta"].run_id
    assert row["council_version"] == "c1" and row["pipeline_version"] == "t1"
    assert row["members"]["gemini"]["model"] == MEMBERS["gemini"]
    assert sum(row["members"]["gemini"][s] for s in ("up", "base", "down")) == pytest.approx(1)
    assert row["aggregate"]["level"] == "medium"
    assert row["chair"] == {"model": "claude-opus-5-5", "rating": "overweight", "confidence": 0.55}
    assert row["bands"]["upper"] == pytest.approx(-row["bands"]["lower"])
    assert row["cost_usd"] > 0
    assert row["unpriced"] == ["deepseek-fast"]  # the test analysts' made-up model


def _view_off_by(extra: float) -> str:
    from tests.agents.test_council import view

    return view(0.5 + extra, 0.3, 0.2)


def test_a_failed_run_is_not_archived(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel(chair=[chair_answer("N9")])))
    archive = tmp_path / "archive.jsonl"
    assert not council_archive.append(state, COUNCIL, archive)
    assert not archive.exists()


def test_finish_prints_saves_and_archives(stocked, tmp_path):  # noqa: F811
    b, console = _board(), Console(record=True, width=120)
    graph = council(stocked, tmp_path, Panel(), on_event=b)
    state = session.execute_run(graph, "x", lambda: go(graph), b, Console(), live=False)
    archive = tmp_path / "archive.jsonl"
    assert session.finish_council(state, COUNCIL, b, console, tmp_path / "sessions", archive)
    text = console.export_text().replace("\n", "")
    assert "IV. Chair" in text and "Archived for scoring in" in text
    assert (tmp_path / "sessions" / f"{state['meta'].run_id}.json").exists()
    assert len(archive.read_text().splitlines()) == 1

    again = Console(record=True, width=120)
    assert session.finish_council(state, COUNCIL, b, again, tmp_path / "sessions", archive)
    assert "Archived" not in again.export_text()
    assert len(archive.read_text().splitlines()) == 1


def test_the_run_id_is_the_council_s(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel()))
    assert (
        state["meta"].run_id.startswith("NVDA_") and "council-c1-cafe0123" in state["meta"].run_id
    )
    assert CLOSE.strftime("%Y%m%d") in state["meta"].run_id


def test_the_report_names_each_member_by_the_chair_s_label(stocked, tmp_path):  # noqa: F811
    state = go(council(stocked, tmp_path, Panel()))
    text = text_of(council_report(state, COUNCIL))
    labels = state["labels"]
    headers = [text.index(f"{label} · {labels[label]}") for label in sorted(labels)]
    assert headers == sorted(headers)  # columns in the order the chair saw them
    for label, member in labels.items():
        assert f"Member {label} · {member}" in text


# --- 14.8: history checked before asking, estimate from archived runs ---


def test_a_short_history_is_why_no_council_is_offered(root):
    offer = flow.offer_council("ANT", KEYS, root, history=lambda council: "too short")
    assert offer == "too short"
    assert isinstance(flow.offer_council("NVDA", KEYS, root, history=lambda c: None), tuple)


def test_the_history_is_not_checked_when_a_key_is_missing(root):
    asked = []
    flow.offer_council("NVDA", {}, root, history=lambda c: asked.append(c) or None)
    assert asked == []


def _prices(tmp_path, days: int):
    from sluice.prices.store import PriceStore
    from tests.agents.test_pipeline import DAY
    from tests.prices.series import series

    store = PriceStore(tmp_path / "prices.db")
    store.replace("ANT", series(DAY, days))
    store.replace("SPY", series(DAY, 260))
    store.close()

    def made(*args, fetch=None, **kwargs):
        return PriceStore(tmp_path / "prices.db")

    return made


@pytest.mark.parametrize("days, short", [(8, True), (260, False)])
def test_the_history_check_reads_the_bands(monkeypatch, tmp_path, days, short):
    import sluice.prices.store

    monkeypatch.setattr(sluice.prices.store, "PriceStore", _prices(tmp_path, days))
    problem = flow.history_check("ANT", CLOSE)(COUNCIL)
    if short:
        assert problem.startswith("too short a price history: ")
        assert "8 trading days of prices since" in problem
    else:
        assert problem is None


def test_a_fetch_that_fails_leaves_the_history_to_the_run(monkeypatch):
    import sluice.prices.store

    def broken(*args, **kwargs):
        raise OSError("Yahoo is down")

    monkeypatch.setattr(sluice.prices.store, "PriceStore", broken)
    assert flow.history_check("NVDA", CLOSE)(COUNCIL) is None


def test_the_estimate_is_the_mean_of_this_council_s_archived_runs(tmp_path):
    archive = tmp_path / "archive.jsonl"
    rows = [
        {"council_version": "c1", "council_digest": "cafe0123", "cost_usd": 0.10},
        {"council_version": "c1", "council_digest": "cafe0123", "cost_usd": 0.14},
        {"council_version": "c1", "council_digest": "other000", "cost_usd": 9.0},
        {"council_version": "c2", "council_digest": "cafe0123", "cost_usd": 9.0},
    ]
    archive.write_text("".join(json.dumps(r) + "\n" for r in rows))
    estimate = flow.estimate(COUNCIL, tmp_path / "sessions", archive)
    assert estimate.dollars == pytest.approx(0.12)
    assert estimate.describe() == "about $0.12, the mean of 2 runs"


def test_without_archived_runs_the_estimate_is_by_assumption(tmp_path):
    estimate = flow.estimate(COUNCIL, tmp_path / "sessions", tmp_path / "none.jsonl")
    assert estimate.runs == 0
    assert estimate.describe().endswith("at peak prices, analysts not included")
