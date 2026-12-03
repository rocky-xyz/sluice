"""The MCP server: pipeline v3's tools for outside agents, point in time (docs/specs/17).

The pipeline's tools take no date: a `ToolContext` built by code fixes the
stock and the decision time for a run. Here every call carries both, as the
required `ticker` and `as_of`, and they are checked before anything is opened:
an `as_of` that is missing, not ISO 8601, without a UTC offset or later than
now is refused. A valid one becomes the context's decision time, and the call
goes to the same `tools.call` the analysts use, with the rest of its arguments
untouched. So the cut-offs are the pipeline's own, tested ones, and nothing a
client passes can move them past `as_of`.

The server only reads: the stores are opened read-only for each call and the
price store has no vendor, so no network is used and no file is written.
Lines it adds after a tool's text start with "Server note:".

This module does not import `mcp`: `serve` does, so the rest is tested without it.
"""

import json
import re
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from sluice.agents import tools
from sluice.agents.config import CONFIG_ROOT, PipelineConfig, load_config
from sluice.agents.roles import _eastern
from sluice.fundamentals.store import DEFAULT_ROOT as STATEMENTS_ROOT
from sluice.fundamentals.store import FundamentalsStore
from sluice.market_calendar import last_closed_session
from sluice.news.store import NewsStore
from sluice.prices.store import DEFAULT_PATH as PRICES_PATH
from sluice.prices.store import PriceStore
from sluice.universe import UNIVERSE, canonical

NAME = "sluice"
TOOLS = ("get_indicators", "get_price_history", "search_news", "get_fundamentals")
CONFIG_VERSION = "v3"  # fixed: the results do not move when the champion does
PRICE_TOOLS = ("get_indicators", "get_price_history")
TICKER = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")


@dataclass(frozen=True)
class Paths:
    news: Path = Path("data/news.db")
    prices: Path = PRICES_PATH
    statements: Path = STATEMENTS_ROOT


DEFAULT_PATHS = Paths()  # relative to the directory the server is started in


@dataclass(frozen=True)
class Answer:
    text: str
    is_error: bool


class Refused(ValueError):
    """A call that is answered with an error before any store is read."""


@cache
def config() -> PipelineConfig:
    return load_config(CONFIG_VERSION)


def parse_as_of(value: object, now: datetime) -> datetime:
    """The decision time, in UTC: a timezone-aware ISO 8601 time no later than `now`."""
    if value is None:
        raise Refused("as_of is required: the decision time, e.g. 2026-06-15T16:00:00-04:00")
    if not isinstance(value, str):
        raise Refused("as_of must be a string in ISO 8601, e.g. 2026-06-15T16:00:00-04:00")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise Refused(f"as_of {value!r} is not an ISO 8601 time") from None
    if moment.utcoffset() is None:
        raise Refused(f"as_of {value!r} has no UTC offset; add one, e.g. -04:00 or Z")
    if moment > now:
        raise Refused(f"as_of {value!r} is later than now; the server gives no future data")
    return moment.astimezone(UTC)


def parse_ticker(value: object) -> str:
    if value is None:
        raise Refused("ticker is required, e.g. NVDA")
    symbol = value.strip().upper() if isinstance(value, str) else ""
    if not TICKER.fullmatch(symbol):
        raise Refused(f"ticker {value!r} is not a stock ticker, e.g. NVDA")
    return canonical(symbol)


AS_OF = {
    "type": "string",
    "description": "The decision time: ISO 8601 with a UTC offset, e.g. "
    "2026-06-15T16:00:00-04:00. Only data published before it is returned; it may not be "
    "later than now.",
}
TICKER_ARGUMENT = {"type": "string", "description": "The stock's ticker, e.g. NVDA."}


def tool_list(cfg: PipelineConfig | None = None) -> list[dict]:
    """Each tool's name, description and input schema: the pipeline's, plus ticker and as_of."""
    out = []
    for spec in tools.specs(cfg or config(), list(TOOLS)):
        schema = {
            "type": "object",
            "properties": {
                "ticker": TICKER_ARGUMENT,
                "as_of": AS_OF,
                **spec.parameters["properties"],
            },
            "required": ["ticker", "as_of"],
            "additionalProperties": False,
        }
        description = (
            f"{spec.description} The decision time is as_of; ticker and as_of are required."
        )
        out.append({"name": spec.name, "description": description, "input_schema": schema})
    return out


def _notes(
    name: str, ticker: str, as_of: datetime, news: NewsStore, prices: PriceStore
) -> list[str]:
    notes = []
    if ticker not in UNIVERSE:
        notes.append(
            f"{ticker} is outside the research universe; Sluice has no backtest evidence for "
            "it, and this server holds only what earlier live analyses stored."
        )
    if name == "search_news":
        newest = max(news.newest_fetched().values(), default=None)
        if newest is None:
            notes.append("the news store is empty.")
        elif newest < as_of:
            notes.append(
                f"the news store was last updated at {_eastern(newest)}; anything published "
                "after that is not in it."
            )
    if name in PRICE_TOOLS:
        latest = prices.latest(ticker)
        needed = last_closed_session(as_of)
        if latest is None:
            notes.append(f"the price store has no daily bars for {ticker}.")
        elif latest < needed:
            notes.append(
                f"the price store's daily bars for {ticker} end on {latest}; the last session "
                f"closed by as_of was {needed}."
            )
    return [f"Server note: {note}" for note in notes]


def answer(
    name: str,
    arguments: dict | None,
    now: datetime,
    paths: Paths = DEFAULT_PATHS,
    cfg: PipelineConfig | None = None,
) -> Answer:
    """One tool call from a client. Never raises on the client's mistakes: it says them."""
    try:
        if name not in TOOLS:
            raise Refused(f"there is no tool {name!r}; the tools are {', '.join(TOOLS)}")
        if arguments is not None and not isinstance(arguments, dict):
            raise Refused("the arguments must be an object")
        rest = dict(arguments or {})
        as_of = parse_as_of(rest.pop("as_of", None), now)
        ticker = parse_ticker(rest.pop("ticker", None))
    except Refused as exc:
        return Answer(f"Error: {exc}.", True)
    with ExitStack() as stack:
        try:
            news = stack.enter_context(NewsStore(paths.news, read_only=True))
            prices = stack.enter_context(PriceStore(paths.prices, read_only=True))
        except (OSError, RuntimeError) as exc:
            return Answer(f"Error: a store cannot be read: {exc}.", True)
        statements = FundamentalsStore(paths.statements)
        ctx = tools.ToolContext(ticker, as_of, news, prices, statements, cfg or config())
        result = tools.call(ctx, name, json.dumps(rest))
        if result.error is not None:
            return Answer(result.content, True)
        notes = _notes(name, ticker, as_of, news, prices)
    return Answer("\n".join([result.content, *notes]), False)


def missing_files(paths: Paths = DEFAULT_PATHS) -> list[Path]:
    """What the server cannot start without, when it is not there: the stores and the config."""
    config_file = CONFIG_ROOT / "pipeline" / f"{CONFIG_VERSION}.toml"
    return [path for path in (paths.news, paths.prices, config_file) if not path.is_file()]


def build_server(
    now: Callable[[], datetime] = lambda: datetime.now(UTC), paths: Paths = DEFAULT_PATHS
):
    """The MCP server: our tool list, with our input schemas, and `answer` for each call."""
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server

    from sluice import __version__

    listed = [types.Tool(**tool) for tool in tool_list()]

    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=listed)

    async def call_tool(ctx, params) -> types.CallToolResult:
        # the stores are read in a worker thread, so a slow query does not hold up the session
        got = await anyio.to_thread.run_sync(answer, params.name, params.arguments, now(), paths)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=got.text)], is_error=got.is_error
        )

    return Server(
        NAME,
        version=__version__,
        instructions="Sluice's local research data, point in time: every tool takes the "
        "ticker and the decision time as_of, and returns only what was published before it.",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def serve(paths: Paths = DEFAULT_PATHS) -> None:
    """Serve over stdio until the client closes. Standard output carries only the protocol."""
    import anyio
    from mcp.server.stdio import stdio_server

    server = build_server(paths=paths)

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
