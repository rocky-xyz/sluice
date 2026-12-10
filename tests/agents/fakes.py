"""What the analyst-stage and council tests share: a config, stores, and fake analysts.

The `store` and `stocked` fixtures are in tests/conftest.py.

`analysts_graph` is the first half of the council graph (prefetch, the analysts
side by side, `analysts_done`), built from the same functions, so the tool loop
can be tested without the council.
"""

import json
from datetime import UTC, date, datetime, timedelta
from typing import ClassVar

from langgraph.graph import END, START, StateGraph

from sluice.agents.cache import CallCache
from sluice.agents.config import (
    FundamentalsConfig,
    NewsConfig,
    PipelineConfig,
    PricesConfig,
    ToolsConfig,
)
from sluice.agents.graph import (
    ANALYSTS_DONE,
    Deps,
    add_analysts,
    node_adder,
    open_checkpointer,
    prefetch_node,
    resume,
)
from sluice.agents.llm import CachedLLM, LLMRequest, LLMResponse, ToolCall
from sluice.agents.state import AnalystState, Meta, cited_refs, make_run_id
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.models import NewsItem
from sluice.prices.store import PriceStore
from tests.fundamentals.statements import stock
from tests.prices.series import series

DAY = date(2026, 9, 30)
CLOSE = datetime(2026, 9, 30, 20, 0, tzinfo=UTC)  # 16:00 Eastern
NEWS = NewsConfig(lookback_days=14, max_items=50)
CONFIG = PipelineConfig(
    version="t1",
    digest="abc12345",
    debate_rounds=0,
    temperature=0.0,
    retries=2,
    models={
        "market_analyst": "deepseek-fast",
        "news_analyst": "deepseek-fast",
        "fundamentals_analyst": "deepseek-fast",
    },
    prices=PricesConfig(lookback_days=250, benchmark="SPY"),
    news=NEWS,
    fundamentals=FundamentalsConfig(lag_days=60, quarters=4),
    tools=ToolsConfig(),
    prompts={
        "market_analyst": "You are the market analyst.",
        "news_analyst": "You are the news analyst.",
        "fundamentals_analyst": "You are the fundamentals analyst.",
    },
)
ROLE_OF_PROMPT = {prompt: role for role, prompt in CONFIG.prompts.items()}


def article(n: int, published: datetime, title: str | None = None) -> NewsItem:
    return NewsItem(
        title=title or f"Chipmaker headline {n}",
        summary=f"Summary of story {n}.",
        source="finnhub",
        publisher="Reuters",
        tickers=["NVDA"],
        url=f"https://example.com/story/{n}",
        published_at=published,
        fetched_at=published + timedelta(minutes=5),
    )


def configured(**changes) -> PipelineConfig:
    """CONFIG with `changes`, validated as a loaded file would be."""
    tree = CONFIG.model_dump()
    for key, value in changes.items():
        if "." in key:
            section, name = key.split(".")
            tree[section] = {**(tree[section] or {}), name: value}
        else:
            tree[key] = value
    return PipelineConfig(**tree)


# --- fake analysts ---


def ask(*calls: tuple[str, dict]) -> LLMResponse:
    return LLMResponse(
        text="",
        tool_calls=tuple(
            ToolCall(id=f"call_{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(calls)
        ),
        finish_reason="tool_calls",
        input_tokens=100,
        output_tokens=10,
    )


def say(text: str) -> LLMResponse:
    return LLMResponse(text=text, finish_reason="stop", input_tokens=100, output_tokens=20)


def returned(request: LLMRequest) -> list[str]:
    """Ids in the tool results so far, in order."""
    return [
        ref for m in request.messages if m.role == "tool" for ref in sorted(cited_refs(m.content))
    ]


def tool_results(request: LLMRequest) -> int:
    return sum(m.role == "tool" for m in request.messages)


def fails(error: Exception, times: int | None = None):
    """An analyst whose calls raise `error`: all of them, or the first `times`.

    After that it answers as `Analysts` does by default.
    """
    left = [times]

    def answer(request: LLMRequest) -> LLMResponse | None:
        if left[0] is None or left[0] > 0:
            if left[0] is not None:
                left[0] -= 1
            raise error
        return None

    return answer


def finds_nothing(request: LLMRequest) -> LLMResponse:
    """An analyst whose one call returns no ids: it ends with no data."""
    return ask(("no_such_tool", {})) if not tool_results(request) else say("Nothing came back.")


class Analysts:
    """Analysts that call one tool, then write a report citing the first id that came back.

    `overrides` maps a role to a function of the request that answers instead;
    when it returns None, the default answer is given.
    """

    TOOL: ClassVar[dict[str, tuple[str, dict]]] = {
        "market_analyst": ("get_indicators", {}),
        "news_analyst": ("search_news", {"query": "chipmaker"}),
        "fundamentals_analyst": ("get_fundamentals", {"quarters": 2}),
    }

    def __init__(self, **overrides):
        self.overrides = overrides
        self.requests: list[tuple[str, LLMRequest]] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        role = ROLE_OF_PROMPT[request.messages[0].content]
        self.requests.append((role, request))
        if role in self.overrides and (answer := self.overrides[role](request)) is not None:
            return answer
        if not tool_results(request):
            return ask(self.TOOL[role])
        ids = returned(request)
        return say(f"Seen [{ids[0]}]." if ids else "Nothing came back.")

    def asked(self, role: str) -> list[LLMRequest]:
        return [r for asked, r in self.requests if asked == role]


# --- the analyst stage on its own ---


def stores(tmp_path, with_statements=True, days=260):
    prices = PriceStore(tmp_path / "prices.db")
    if prices.latest("NVDA") is None:
        prices.replace("NVDA", series(DAY, days, drift=0.002))
        prices.replace("SPY", series(DAY, 260, drift=0.001))
    statements = FundamentalsStore(tmp_path / "statements")
    if with_statements:
        stock(statements, "NVDA")
    return prices, statements


def analysts_graph(
    store,
    tmp_path,
    model,
    config=CONFIG,
    cache_name="llm.db",
    checkpoints=True,
    with_statements=True,
    **extra,
):
    prices, statements = stores(tmp_path, with_statements)
    llm = CachedLLM(
        CallCache(tmp_path / cache_name), model, sleep=lambda _: None, on_event=extra.get("on_event")
    )
    deps = Deps(store, prices, statements, llm, config, **extra)
    graph = StateGraph(AnalystState)
    add = node_adder(graph, deps.on_event)
    add("prefetch", prefetch_node(deps))
    add(ANALYSTS_DONE, lambda state: {})
    graph.add_edge(START, "prefetch")
    add_analysts(graph, deps, add, after="prefetch")
    graph.add_edge(ANALYSTS_DONE, END)
    saver = open_checkpointer(tmp_path / "checkpoints.db") if checkpoints else None
    return graph.compile(checkpointer=saver)


def run_analysts(graph, config=CONFIG, ticker="NVDA", mode="backtest", repeat=0) -> dict:
    meta = Meta(
        run_id=make_run_id(ticker, CLOSE, config.version, config.digest, repeat),
        ticker=ticker,
        decision_time=CLOSE,
        mode=mode,
        config_version=config.version,
        config_digest=config.digest,
        repeat=repeat,
    )
    return resume(graph, meta)
