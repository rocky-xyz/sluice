"""One run of a terminal session: the live panel while it goes, the report after (docs/specs/12).

`listener` picks how events are shown: the panel, or one line each when the
terminal is too small for it. `execute_run` runs the graph, telling the panel
first what a checkpoint already holds. `finish_council` prints the report,
saves the state and says what was spent.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.live import Live

from sluice.agents import council_archive
from sluice.agents.config import CouncilConfig
from sluice.agents.events import Event, OnEvent
from sluice.costs import spend
from sluice.session.panel import MIN_SIZE, Board
from sluice.session.report import SESSIONS, council_report, save_council


def fits(console: Console) -> bool:
    width, height = console.size
    return width >= MIN_SIZE[0] and height >= MIN_SIZE[1]


def listener(board: Board, console: Console, live: bool) -> OnEvent:
    if live:
        return board

    def print_lines(event: Event) -> None:
        board(event)
        if (line := board.line(event)) is not None:
            console.print(line, markup=False)

    return print_lines


def execute_run(
    graph: CompiledStateGraph,
    run_id: str,
    start: Callable[[], dict],
    board: Board,
    console: Console,
    live: bool,
) -> dict:
    """`start` the run `run_id` names, after showing what its checkpoint already holds."""
    if graph.checkpointer is not None:
        snapshot = graph.get_state({"configurable": {"thread_id": run_id}})
        if snapshot.values and snapshot.values["meta"].status == "ok":  # a failed one restarts
            board.mark_stored(snapshot.values)
            board.note = (
                "Continuing from the checkpoint."
                if snapshot.next
                else "Finished before: shown from the checkpoint, nothing run now."
            )
            if not live:
                console.print(board.note, markup=False)
    if not live:
        return start()
    with Live(get_renderable=board.render, console=console, refresh_per_second=4, screen=False):
        return start()


def finish_council(
    state: dict,
    council: CouncilConfig,
    board: Board,
    console: Console,
    root: Path = SESSIONS,
    archive: Path = council_archive.ARCHIVE,
) -> bool:
    """As `finish`, and a successful run's line added to the council archive.

    A run from the session is always one the user wanted now, never a scheduled one.
    """
    _close(council_report(state, council), save_council(state, root), board, console)
    if council_archive.append(state, council, council_archive.ON_DEMAND, archive):
        console.print(f"Archived for scoring in {archive}", markup=False)
    return state.get("chair") is not None


def _close(parts: list, path: Path, board: Board, console: Console) -> None:
    for part in parts:
        console.print(part)
    ended = datetime.now().astimezone()
    console.print(f"Spent {spend(board.tally, board.started_at, ended).describe()}.")
    console.print(f"Full state saved to {path}", markup=False)
