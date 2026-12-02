import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from sluice.agents import events, loop, roles
from sluice.agents.config import PipelineConfig
from sluice.agents.llm import CachedLLM
from sluice.agents.prefetch import Weighting, prefetch
from sluice.agents.state import (
    STATE_MODELS,
    Gap,
    Inputs,
    Meta,
    PipelineState,
    RunMode,
    make_run_id,
)
from sluice.agents.tools import ToolContext
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore
from sluice.universe import canonical

DEFAULT_CHECKPOINTS = Path("data/local/checkpoints.db")
FOLLOWUP = "followup"  # the analysts answering the research manager's questions (task 9.5)
ANALYSTS_DONE = "analysts_done"  # waits for every chosen analyst


@dataclass(frozen=True)
class Deps:
    """What the nodes need besides the state.

    The two callables are only used by an ad-hoc run, before it pre-fetches:
    they bring in what the stores lack for a ticker nobody collected.
    `collect_news` takes the ticker and the decision time and returns one
    reason per source it could not collect from (docs/specs/15);
    `fetch_statements` returns the reason it could not fetch, if any.
    `weighting` is only used, and then needed, when the config weights news.
    """

    store: NewsStore
    prices: PriceStore
    statements: FundamentalsStore
    llm: CachedLLM
    config: PipelineConfig
    collect_news: Callable[[str, datetime], list[str]] | None = None
    fetch_statements: Callable[[str], str | None] | None = None
    weighting: Weighting | None = None
    on_event: events.OnEvent | None = None  # nodes report start and finish (docs/specs/12)


# The parts shared with the council graph (docs/specs/13, task 14.5): what the pipeline does
# before its debate. Their state is any graph state with the pipeline's channels for them
# (`meta`, `inputs`, `reports`, `usage`, `retrieved`).
Node = Callable[[PipelineState], dict]
Add = Callable[[str, Node], None]


def node_adder(graph: StateGraph, on_event: events.OnEvent | None) -> Add:
    """Adds a node, wrapped to report its start and finish when there is a listener.

    Without a listener the nodes are added as they are: the graph is the one of before.
    """

    def add(name: str, node: Node) -> None:
        graph.add_node(name, node if on_event is None else events.reporting(name, node, on_event))

    return add


def prefetch_node(deps: Deps) -> Node:
    """Brings an ad-hoc run's data up to date, then pre-fetches unless the analysts use tools."""
    chosen = deps.config.selected_analysts

    def node(state: PipelineState) -> dict:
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
        if deps.config.tools is not None:  # the analysts fetch for themselves (task 9.4)
            return {"inputs": Inputs(gaps=failures)}
        inputs = prefetch(
            deps.store,
            deps.prices,
            deps.statements,
            meta.ticker,
            meta.decision_time,
            deps.config,
            deps.weighting,
        )
        return {"inputs": inputs.model_copy(update={"gaps": [*failures, *inputs.gaps]})}

    return node


def tool_context(deps: Deps, state: PipelineState) -> ToolContext:
    meta = state["meta"]
    return ToolContext(
        meta.ticker, meta.decision_time, deps.store, deps.prices, deps.statements, deps.config
    )


def analyst_nodes(deps: Deps) -> dict[str, Node]:
    """The chosen analysts' nodes by role; each fetches with tools when the config has them."""
    plain = {
        roles.MARKET_ANALYST: roles.market_analyst,
        roles.NEWS_ANALYST: roles.news_analyst,
        roles.FUNDAMENTALS_ANALYST: roles.fundamentals_analyst,
    }

    def analyst(role: str) -> Node:
        def node(state: PipelineState) -> dict:
            if deps.config.tools is not None:
                return loop.tool_analyst(
                    state, deps.llm, deps.config, role, tool_context(deps, state)
                )
            return plain[role](state, deps.llm, deps.config)

        return node

    chosen = deps.config.selected_analysts
    # Only the chosen ones get a node, so `analysts_done` waits for them alone (task 11.4).
    return {role: analyst(role) for role in plain if roles.ANALYSTS[role] in chosen}


def analysts_done_node(state: PipelineState) -> dict:
    """Only waits: what follows runs once, after every analyst."""
    return {}


def add_analysts(graph: StateGraph, deps: Deps, add: Add, after: str) -> None:
    """The chosen analysts side by side, each after `after`, all before `analysts_done`.

    The caller adds `analysts_done` (a node that only waits) and what follows it.
    """
    analysts = analyst_nodes(deps)
    for name, node in analysts.items():
        add(name, node)
        graph.add_edge(after, name)
    graph.add_edge(list(analysts), ANALYSTS_DONE)


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """prefetch -> the chosen analysts side by side -> bull/bear debate -> research manager.

    With a [tools] section in the config, prefetch only notes what an ad-hoc run
    could not bring in, each analyst fetches its own data in a tool loop, and the
    manager may send questions back once before deciding.

    The analysts do not depend on each other. `analysts_done` waits for all
    of them, so what follows runs once and only when none of them failed. A
    config picks which analysts run (task 11.4); by default all three do. The
    debate is a loop: bull, bear, and back to bull until the configured number
    of rounds is done. Any role that fails ends the run. The manager validates
    its own answer, because a rejected answer has to be asked again and the
    retry lives with the call.

    Backtests and ad-hoc runs share this graph. An ad-hoc run only does more
    before pre-fetching: it brings its ticker's news and statements up to date.
    """
    rounds = deps.config.debate_rounds

    def bull_node(state: PipelineState) -> dict:
        return roles.debater(state, deps.llm, deps.config, roles.BULL)

    def bear_node(state: PipelineState) -> dict:
        return roles.debater(state, deps.llm, deps.config, roles.BEAR)

    def research_manager_node(state: PipelineState) -> dict:
        return roles.research_manager(state, deps.llm, deps.config)

    def followup_node(state: PipelineState) -> dict:
        return loop.answer_followups(
            state, deps.llm, deps.config, lambda: tool_context(deps, state)
        )

    def after_manager(state: PipelineState) -> str:
        if state["meta"].status == "failed" or not state.get("pending"):
            return END
        return FOLLOWUP

    def after_analysts(state: PipelineState) -> str:
        if state["meta"].status == "failed":
            return END
        # Nothing to argue about without rounds or without a single report with data.
        if rounds == 0 or not roles.has_data(state["reports"]):
            return roles.RESEARCH_MANAGER
        return roles.BULL

    def after_bull(state: PipelineState) -> str:
        return END if state["meta"].status == "failed" else roles.BEAR

    def after_bear(state: PipelineState) -> str:
        if state["meta"].status == "failed":
            return END
        finished = sum(turn.side == roles.BEAR for turn in state["debate"])
        return roles.RESEARCH_MANAGER if finished >= rounds else roles.BULL

    graph = StateGraph(PipelineState)
    add = node_adder(graph, deps.on_event)
    # The order nodes are added in is kept as it was: the compiled graph lists them so.
    add("prefetch", prefetch_node(deps))
    add(ANALYSTS_DONE, analysts_done_node)
    add(roles.BULL, bull_node)
    add(roles.BEAR, bear_node)
    add(roles.RESEARCH_MANAGER, research_manager_node)
    graph.add_edge(START, "prefetch")
    add_analysts(graph, deps, add, after="prefetch")
    graph.add_conditional_edges(
        ANALYSTS_DONE, after_analysts, [roles.BULL, roles.RESEARCH_MANAGER, END]
    )
    graph.add_conditional_edges(roles.BULL, after_bull, [roles.BEAR, END])
    graph.add_conditional_edges(roles.BEAR, after_bear, [roles.BULL, roles.RESEARCH_MANAGER, END])
    add(FOLLOWUP, followup_node)
    graph.add_conditional_edges(roles.RESEARCH_MANAGER, after_manager, [FOLLOWUP, END])
    graph.add_edge(FOLLOWUP, roles.RESEARCH_MANAGER)
    return graph.compile(checkpointer=checkpointer)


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


def run(
    graph: CompiledStateGraph,
    config: PipelineConfig,
    ticker: str,
    decision_time: datetime,
    repeat: int = 0,
    mode: RunMode = "backtest",
) -> PipelineState:
    """Run one ticker at one decision time, picking up whatever an earlier attempt left.

    A finished run is returned as stored. An interrupted run continues after its
    last completed node. A failed run starts over: answers it already received
    come from the LLM cache, so only what actually failed is asked again.
    """
    ticker = canonical(ticker)
    run_id = make_run_id(ticker, decision_time, config.version, config.digest, repeat)
    meta = Meta(
        run_id=run_id,
        ticker=ticker,
        decision_time=decision_time,
        mode=mode,
        config_version=config.version,
        config_digest=config.digest,
        repeat=repeat,
    )
    return resume(graph, meta)


def resume(graph: CompiledStateGraph, meta: Meta) -> dict:
    """Run `meta`'s run on `graph` from wherever an earlier attempt left it (see `run`)."""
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
