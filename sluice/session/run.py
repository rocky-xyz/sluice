"""One run of a terminal session: the live panel while it goes, the report after (docs/specs/12).

`listener` picks how events are shown: the panel, or one line each when the
terminal is too small for it. `execute` runs the graph, telling the panel
first what a checkpoint already holds. `finish` prints the report, saves the
state and says what was spent.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.live import Live

from sluice.agents import council_archive
from sluice.agents.config import CouncilConfig, PipelineConfig
from sluice.agents.events import Event, OnEvent
from sluice.agents.graph import run
from sluice.agents.state import PipelineState, RunMode, make_run_id
from sluice.costs import spend
from sluice.session.panel import MIN_SIZE, Board
from sluice.session.report import SESSIONS, council_report, full_report, save, save_council
from sluice.universe import canonical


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


def execute(
    graph: CompiledStateGraph,
    config: PipelineConfig,
    ticker: str,
    decision_time: datetime,
    mode: RunMode,
    board: Board,
    console: Console,
    live: bool,
) -> PipelineState:
    """Run once; a run the checkpoint holds shows its finished steps as stored."""
    run_id = make_run_id(canonical(ticker), decision_time, config.version, config.digest, 0)
    return execute_run(
        graph,
        run_id,
        lambda: run(graph, config, ticker, decision_time, mode=mode),
        board,
        console,
        live,
    )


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


def finish(state: PipelineState, board: Board, console: Console, root: Path = SESSIONS) -> bool:
    """Print the report and save the state; True when the run gave a rating."""
    _close(full_report(state), save(state, root), board, console)
    return state.get("decision") is not None


def finish_council(
    state: dict,
    council: CouncilConfig,
    board: Board,
    console: Console,
    root: Path = SESSIONS,
    archive: Path = council_archive.ARCHIVE,
) -> bool:
    """As `finish`, and a successful run's line added to the council archive."""
    _close(council_report(state, council), save_council(state, root), board, console)
    if council_archive.append(state, council, archive):
        console.print(f"Archived for scoring in {archive}", markup=False)
    return state.get("chair") is not None


def _close(parts: list, path: Path, board: Board, console: Console) -> None:
    for part in parts:
        console.print(part)
    ended = datetime.now().astimezone()
    console.print(f"Spent {spend(board.tally, board.started_at, ended).describe()}.")
    console.print(f"Full state saved to {path}", markup=False)
