import threading
from datetime import UTC, datetime, timedelta

import pytest
from rich.console import Console

from sluice.agents.council_state import ChairAnswer
from sluice.agents.events import LLMCalled, NodeFinished, NodeStarted
from sluice.agents.state import Evidence, Gap, Inputs, Meta, Report
from sluice.costs import Tally
from sluice.session.panel import Board, council_steps
from tests.agents.fakes import CONFIG
from tests.agents.test_council import COUNCIL

RUNNING = datetime(2026, 10, 31, 12, 0, tzinfo=UTC)  # a Saturday: off-peak


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def board():
    clock = Clock()
    made = Board(
        "sluice · NVDA",
        council_steps(COUNCIL, CONFIG),
        Tally(),
        clock=clock,
        wall=lambda: RUNNING + timedelta(seconds=clock.now),
    )
    return made, clock


def meta(status="ok", failure=None):
    return Meta(
        run_id="NVDA_x", ticker="NVDA", decision_time=RUNNING, mode="adhoc",
        config_version="t1", config_digest="abc12345", repeat=0, status=status, failure=failure,
    )  # fmt: skip


def statuses(b):
    return [(s.label, s.status) for s in b.steps]


def test_steps_run_and_finish_with_their_time():
    b, clock = board()
    b(NodeStarted("prefetch"))
    clock.now = 2
    b(NodeFinished("prefetch", {"inputs": Inputs(gaps=[Gap(kind="news", reason="none")])}))
    b(NodeStarted("news_analyst"))
    clock.now = 30
    assert statuses(b)[1:4] == [
        ("Gather data", "done"), ("Market analyst", "waiting"), ("News analyst", "running"),
    ]  # fmt: skip
    assert b.steps[1].seconds(clock.now) == 2 and b.steps[3].seconds(clock.now) == 28
    assert b.latest == ("Gather data", "Gap in news: none")


def test_without_gaps_gathering_says_the_analysts_fetch_for_themselves():
    b, _ = board()
    b(NodeStarted("prefetch"))
    b(NodeFinished("prefetch", {"inputs": Inputs()}))
    assert b.latest == ("Gather data", "Up to date; the analysts fetch their data with tools.")


def test_the_join_is_hidden_and_an_unplanned_node_is_added_at_the_end():
    b, _ = board()
    planned = len(b.steps)
    b(NodeStarted("analysts_done"))
    b(NodeFinished("analysts_done", {}))
    assert "analysts_done" not in {s.name for s in b.steps}
    b(NodeStarted("something_new"))
    assert len(b.steps) == planned + 1
    assert (b.steps[-1].label, b.steps[-1].status) == ("something_new", "running")


def test_a_failure_shows_whether_raised_or_written_to_the_state():
    b, _ = board()
    b(NodeStarted("market_analyst"))
    b(NodeFinished("market_analyst", failed=True))
    b(NodeStarted("chair"))
    b(NodeFinished("chair", {"meta": meta("failed", "bad answer")}))
    assert dict(statuses(b))["Market analyst"] == "failed"
    assert dict(statuses(b))["Chair (opus-5-5)"] == "failed"


def test_the_chair_shows_rating_and_rationale():
    chair = ChairAnswer(
        rating="overweight", confidence=0.6, rationale="Two-way risk.",
        evidence=[Evidence(claim="Demand is strong.", direction="bullish", refs=["N1"])],
        consensus="Demand.", disagreements="How long.", watch=["Orders"],
    )  # fmt: skip
    b, _ = board()
    b(NodeStarted("chair"))
    b(NodeFinished("chair", {"chair": chair}))
    assert b.latest == ("Chair (opus-5-5)", "overweight, confidence 0.60\nTwo-way risk.")


def test_a_stored_state_marks_what_is_already_done():
    b, _ = board()
    b.mark_stored({
        "inputs": Inputs(),
        "reports": {"market": Report(text="up"), "news": Report(text="quiet")},
    })  # fmt: skip
    done = [s.label for s in b.steps if s.stored]
    assert done == ["Gather data", "Market analyst", "News analyst"]
    assert all(s.status == "done" for s in b.steps if s.stored)


def test_calls_are_listed_and_counted():
    b, _ = board()
    b(LLMCalled("news_analyst", "deepseek-flash", 4100, 700, cached=False, tools=("get_news",)))
    b(LLMCalled("member_deepseek", "deepseek-flash", 2000, 300, cached=True))
    assert [(c.node, c.cached, c.tools) for c in b.calls] == [
        ("news_analyst", False, ("get_news",)), ("member_deepseek", True, ()),
    ]  # fmt: skip
    llm = b.tally.snapshot()
    assert (llm["deepseek-flash"].new_calls, llm["deepseek-flash"].cached_calls) == (1, 1)


@pytest.mark.parametrize("width, height", [(80, 24), (140, 40)])
def test_the_panel_draws_every_part(width, height):
    b, clock = board()
    b(NodeStarted("news_analyst"))
    b(LLMCalled("news_analyst", "deepseek-flash", 4100, 700, cached=False))
    b(NodeFinished("news_analyst", {"reports": {"news": Report(text="Demand is strong.")}}))
    clock.now = 75
    console = Console(width=width, height=height, record=True)
    console.print(b.render(), height=height)
    text = console.export_text()
    for part in ("sluice · NVDA", "Progress", "News analyst", "done", "4.1k→700",
                 "Latest: News analyst", "Demand is strong.", "1 new, 0 cached",
                 "Spent about $0.00 (off-peak)", "elapsed 1:15"):  # fmt: skip
        assert part in text, part


def test_a_note_is_shown_above_the_footer():
    b, _ = board()
    b.note = "From the checkpoint: nothing was run now."
    console = Console(width=100, height=30, record=True)
    console.print(b.render(), height=30)
    assert "From the checkpoint" in console.export_text()


def test_lines_for_a_small_terminal():
    b, _ = board()
    assert b.line(NodeStarted("news_analyst")) == "12:00:00 News analyst started"
    assert b.line(NodeFinished("chair", failed=True)) == "12:00:00 Chair failed"
    assert b.line(LLMCalled("member_deepseek", "deepseek-v4-pro", 1200, 30, cached=True)) == (
        "12:00:00   pro: 1,200 in, 30 out, cached"
    )
    assert b.line(NodeStarted("analysts_done")) is None


def test_events_from_many_threads_are_all_kept():
    b, _ = board()
    workers = [
        threading.Thread(
            target=lambda: [
                b(LLMCalled("member_deepseek", "deepseek-flash", 1, 1, cached=False)) for _ in range(500)
            ]
        )
        for _ in range(4)
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert b.tally.snapshot()["deepseek-flash"].new_calls == 2000
