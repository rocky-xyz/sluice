from rich.console import Console

from sluice.costs import Tally
from sluice.session import run as session
from sluice.session.panel import Board, council_steps
from tests.agents.fakes import (
    CONFIG,
    Analysts,
    analysts_graph,
    run_analysts,
)
from tests.agents.test_council import COUNCIL


def board():
    return Board("sluice · NVDA", council_steps(COUNCIL, CONFIG), Tally())


def analysts(stocked, tmp_path, on_event):
    graph = analysts_graph(stocked, tmp_path, Analysts(), on_event=on_event)
    return graph, lambda: run_analysts(graph)


_RUN_ID = "NVDA_20260930T2000Z_t1-abc12345_r0"  # make_run_id for run_analysts' defaults


def test_the_panel_needs_room():
    assert session.fits(Console(width=80, height=24))
    assert not session.fits(Console(width=79, height=40))
    assert not session.fits(Console(width=120, height=23))


def test_a_small_terminal_gets_a_line_per_event(stocked, tmp_path):
    b, console = board(), Console(record=True, width=100)
    graph, start = analysts(stocked, tmp_path, session.listener(b, console, live=False))
    state = session.execute_run(graph, _RUN_ID, start, b, console, live=False)
    assert state["meta"].status == "ok"
    text = console.export_text()
    assert "Gather data started" in text and "Fundamentals analyst done" in text
    analyst_steps = [s for s in b.steps if s.name.endswith("_analyst") or s.name == "prefetch"]
    assert all(step.status == "done" for step in analyst_steps)
    assert b.tally.snapshot()["deepseek-fast"].new_calls == 6


def test_a_finished_run_is_shown_from_its_checkpoint(stocked, tmp_path):
    first = board()
    graph, start = analysts(stocked, tmp_path, first)
    session.execute_run(graph, _RUN_ID, start, first, Console(), live=False)

    again, console = board(), Console(record=True, width=100)
    graph, start = analysts(stocked, tmp_path, again)
    session.execute_run(graph, _RUN_ID, start, again, console, live=False)
    assert "Finished before" in console.export_text()
    assert [s.name for s in again.steps if s.stored] == [
        "prefetch", "market_analyst", "news_analyst", "fundamentals_analyst",
    ]  # fmt: skip
    assert again.tally.snapshot() == {}  # nothing asked


def test_the_live_panel_is_the_board_itself():
    b = board()
    assert session.listener(b, Console(), live=True) is b
