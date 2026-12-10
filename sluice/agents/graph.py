"""The analyst stage the council graph is built on (docs/specs/13, 14).

`prefetch` brings an ad-hoc run's news and statements up to date; then the
chosen analysts run side by side, each fetching its own data with tools
(docs/specs/08), and `analysts_done` waits for all of them. The council adds
`analysts_done` and what follows it. Checkpoints let a run pick up where an
earlier attempt left it.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from sluice.agents import events, loop, roles
from sluice.agents.config import PipelineConfig
from sluice.agents.llm import CachedLLM
from sluice.agents.state import STATE_MODELS, AnalystState, Gap, Inputs, Meta
from sluice.agents.tools import ToolContext
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore

DEFAULT_CHECKPOINTS = Path("data/local/checkpoints.db")
ANALYSTS_DONE = "analysts_done"  # waits for every chosen analyst


@dataclass(frozen=True)
class Deps:
    """What the nodes need besides the state.

    The two callables are only used by an ad-hoc run, before the analysts:
    they bring in what the stores lack for a ticker nobody collected.
    `collect_news` takes the ticker and the decision time and returns one
    reason per source it could not collect from (docs/specs/15);
    `fetch_statements` returns the reason it could not fetch, if any.
    """

    store: NewsStore
    prices: PriceStore
    statements: FundamentalsStore
    llm: CachedLLM
    config: PipelineConfig
    collect_news: Callable[[str, datetime], list[str]] | None = None
    fetch_statements: Callable[[str], str | None] | None = None
    on_event: events.OnEvent | None = None  # nodes report start and finish (docs/specs/12)


# The nodes take any graph state with the analysts' channels (`AnalystState`).
Node = Callable[[AnalystState], dict]
Add = Callable[[str, Node], None]


def node_adder(graph: StateGraph, on_event: events.OnEvent | None) -> Add:
    """Adds a node, wrapped to report its start and finish when there is a listener.

    Without a listener the nodes are added as they are: the graph is the one of before.
    """

    def add(name: str, node: Node) -> None:
        graph.add_node(name, node if on_event is None else events.reporting(name, node, on_event))

    return add


def prefetch_node(deps: Deps) -> Node:
    """Brings an ad-hoc run's news and statements up to date; notes what could not be."""
    chosen = deps.config.selected_analysts

    def node(state: AnalystState) -> dict:
        meta = state["meta"]
        failures = []
        if meta.mode == "adhoc":  # only for the analysts that run: nothing else would read it
            if "news" in chosen and deps.collect_news:
                reasons = deps.collect_news(meta.ticker, meta.decision_time)
                failures += [Gap(kind="news", reason=reason) for reason in reasons]
            if (
                "fundamentals" in chosen
                and deps.fetch_statements
                and deps.statements.quarters(meta.ticker) is None
                and (error := deps.fetch_statements(meta.ticker))
            ):
                failures.append(Gap(kind="fundamentals", reason=f"fetch failed: {error}"))
        return {"inputs": Inputs(gaps=failures)}

    return node


def tool_context(deps: Deps, state: AnalystState) -> ToolContext:
    meta = state["meta"]
    return ToolContext(
        meta.ticker, meta.decision_time, deps.store, deps.prices, deps.statements, deps.config
    )


def analyst_nodes(deps: Deps) -> dict[str, Node]:
    """The chosen analysts' nodes by role, each in its own tool loop (task 9.4)."""
    if deps.config.tools is None:
        raise ValueError(f"pipeline {deps.config.version} has no [tools]: its analysts need them")

    def analyst(role: str) -> Node:
        def node(state: AnalystState) -> dict:
            return loop.tool_analyst(state, deps.llm, deps.config, role, tool_context(deps, state))

        return node

    chosen = deps.config.selected_analysts
    # Only the chosen ones get a node, so `analysts_done` waits for them alone (task 11.4).
    return {role: analyst(role) for role, key in roles.ANALYSTS.items() if key in chosen}


def add_analysts(graph: StateGraph, deps: Deps, add: Add, after: str) -> None:
    """The chosen analysts side by side, each after `after`, all before `analysts_done`.

    The caller adds `analysts_done` (a node that only waits) and what follows it.
    """
    analysts = analyst_nodes(deps)
    for name, node in analysts.items():
        add(name, node)
        graph.add_edge(after, name)
    graph.add_edge(list(analysts), ANALYSTS_DONE)


def open_checkpointer(
    path: str | Path = DEFAULT_CHECKPOINTS, models: tuple[type, ...] = STATE_MODELS
) -> SqliteSaver:
    """SQLite checkpoints that can read back `models`. The caller closes `.conn`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # LangGraph runs nodes on worker threads.
    conn = sqlite3.connect(path, check_same_thread=False)
    allowed = [(model.__module__, model.__name__) for model in models]
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def resume(graph: CompiledStateGraph, meta: Meta) -> dict:
    """Run `meta`'s run on `graph` from wherever an earlier attempt left it.

    A finished run is returned as stored. An interrupted run continues after its
    last completed node. A failed run starts over: answers it already received
    come from the LLM cache, so only what actually failed is asked again.
    """
    run_id = meta.run_id
    thread = {"configurable": {"thread_id": run_id}}
    if graph.checkpointer is None:
        return graph.invoke({"meta": meta}, thread)

    snapshot = graph.get_state(thread)
    if not snapshot.values:
        return graph.invoke({"meta": meta}, thread)
    if snapshot.next:
        return graph.invoke(None, thread)
    if snapshot.values["meta"].status == "ok":
        return snapshot.values
    # Channels with a merge rule would pile new values onto the failed run's.
    graph.checkpointer.delete_thread(run_id)
    return graph.invoke({"meta": meta}, thread)
