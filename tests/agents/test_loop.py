"""An analyst's tool loop (docs/specs/08-agent-harness.md, task 9.4), on fake models only."""

import pytest

from sluice.agents.cache import CallCache
from sluice.agents.config import ToolsConfig, load_config
from sluice.agents.llm import CachedLLM, LLMError
from sluice.agents.loop import LIMIT_REACHED, NO_DATA, tool_analyst
from sluice.agents.state import Meta
from sluice.agents.tools import ToolContext
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore
from tests.agents.fakes import (
    CLOSE,
    CONFIG,
    Analysts,
    analysts_graph,
    ask,
    returned,
    run_analysts,
    say,
    tool_results,
)


def go(graph, config=CONFIG):
    return run_analysts(graph, config)


def test_each_analyst_fetches_with_its_own_tools_and_cites_what_came_back(stocked, tmp_path):
    model = Analysts()
    state = go(analysts_graph(stocked, tmp_path, model))
    assert state["meta"].status == "ok"
    used = {(u.role, u.tool) for u in state["retrieved"]}
    assert used == {
        ("market_analyst", "get_indicators"),
        ("news_analyst", "search_news"),
        ("fundamentals_analyst", "get_fundamentals"),
    }
    first = model.asked("market_analyst")[0]
    assert [spec.name for spec in first.tools] == ["get_indicators", "get_price_history"]
    assert [spec.name for spec in model.asked("news_analyst")[0].tools] == ["search_news"]
    assert "Decision time: 2026-09-30 16:00 ET" in first.messages[1].content
    # the news search never sees the item published at the close
    news = state["retrieved"][[u.role for u in state["retrieved"]].index("news_analyst")]
    assert all(item.published_at < CLOSE for item in news.items)
    assert sum(c.role == "market_analyst" for c in state["usage"]) == 2  # call, then report


def test_past_the_call_limit_the_tools_are_switched_off(stocked, tmp_path):
    config = CONFIG.model_copy(update={"tools": ToolsConfig(max_calls=2)})

    def greedy(request):
        if request.tool_choice == "none":
            return say(f"Done [{returned(request)[0]}].")
        return ask(*[("get_price_history", {"days": d}) for d in (5, 10, 20)])  # three at once

    model = Analysts(market_analyst=greedy)
    state = go(analysts_graph(stocked, tmp_path, model, config=config), config)
    calls = [u for u in state["retrieved"] if u.role == "market_analyst"]
    assert [u.arguments["days"] for u in calls] == [5, 10]
    second = model.asked("market_analyst")[1]
    assert second.tool_choice == "none"
    assert second.messages[-1].content == LIMIT_REACHED  # the third call still gets an answer
    assert state["reports"]["market"].text.startswith("Done")


def test_a_report_citing_what_was_not_returned_is_sent_back_with_the_reason(stocked, tmp_path):
    def sloppy(request):
        if not tool_results(request):
            return ask(("get_indicators", {}))
        if request.tool_choice == "none":
            return say("Fixed [P:rsi_14].")
        return say("Momentum [P:rsi_14] and news [N999999].")

    model = Analysts(market_analyst=sloppy)
    state = go(analysts_graph(stocked, tmp_path, model))
    fix = model.asked("market_analyst")[2]
    assert fix.tool_choice == "none"
    assert "ids the tools did not return: N999999" in fix.messages[-1].content
    assert state["reports"]["market"].text == "Fixed [P:rsi_14]."


def test_a_report_with_a_malformed_citation_is_asked_again(stocked, tmp_path):
    def sloppy(request):
        if not tool_results(request):
            return ask(("search_news", {"query": "chipmaker"}))
        if request.tool_choice == "none":
            return say("Demand is strong [N1].")
        return say("Leans down [S]. Up [N1].")

    model = Analysts(news_analyst=sloppy)
    state = go(analysts_graph(stocked, tmp_path, model))
    assert "malformed citations: [S]" in model.asked("news_analyst")[2].messages[-1].content
    assert state["reports"]["news"].text == "Demand is strong [N1]."


def test_a_report_that_is_never_fixed_fails_the_run(stocked, tmp_path):
    def stubborn(request):
        return ask(("get_indicators", {})) if not tool_results(request) else say("No ids.")

    state = go(analysts_graph(stocked, tmp_path, Analysts(market_analyst=stubborn)))
    assert state["meta"].status == "failed"
    assert "market_analyst: no acceptable report after 3 tries" in state["meta"].failure


def test_a_rerun_replays_every_step_from_the_cache(stocked, tmp_path):
    go(analysts_graph(stocked, tmp_path, Analysts(), checkpoints=False))
    again = go(analysts_graph(stocked, tmp_path, Analysts(), checkpoints=False))
    assert again["usage"] and all(call.cached for call in again["usage"])


def test_an_analyst_whose_tools_return_nothing_writes_no_data(tmp_path):
    with NewsStore(tmp_path / "n.db") as news, PriceStore(tmp_path / "p.db") as prices:
        ctx = ToolContext("NVDA", CLOSE, news, prices, FundamentalsStore(tmp_path / "s"), CONFIG)
        meta = Meta(
            run_id="x", ticker="NVDA", decision_time=CLOSE, mode="backtest",
            config_version="t1", config_digest="abc", repeat=0,
        )  # fmt: skip
        with CallCache(tmp_path / "c.db") as cache:
            out = tool_analyst(
                {"meta": meta}, CachedLLM(cache, Analysts()), CONFIG, "news_analyst", ctx
            )
    assert out["reports"]["news"].no_data and out["reports"]["news"].text == NO_DATA["news_analyst"]


@pytest.mark.parametrize("flag", [False, True])
def test_thinking_is_sent_back_only_when_the_rules_say_so(stocked, tmp_path, flag):
    config = CONFIG.model_copy(update={"tools": ToolsConfig(pass_reasoning=flag)})

    def thinking(request):
        if not tool_results(request):
            first = ask(("get_indicators", {}))
            return first.model_copy(update={"reasoning": "I should look at momentum."})
        return say(f"Seen [{returned(request)[0]}].")

    model = Analysts(market_analyst=thinking)
    go(analysts_graph(stocked, tmp_path, model, config=config), config)
    turn = model.asked("market_analyst")[1].messages[2]
    assert turn.reasoning_content == ("I should look at momentum." if flag else None)


def test_the_shipped_v3_uses_tools():
    v3 = load_config("v3")
    assert v3.tools == ToolsConfig(max_calls=6, followup_rounds=1, followup_calls=3)
    for role in ("market_analyst", "news_analyst", "fundamentals_analyst"):
        assert "limited number of tool calls" in v3.prompts[role]


def test_a_call_that_finally_fails_ends_the_run_and_keeps_what_was_fetched(stocked, tmp_path):
    def breaks(request):
        if not tool_results(request):
            return ask(("get_indicators", {}))
        raise LLMError("HTTP 400: bad request")  # not retryable

    state = go(analysts_graph(stocked, tmp_path, Analysts(market_analyst=breaks)))
    assert state["meta"].status == "failed"
    assert state["meta"].failure == "market_analyst: HTTP 400: bad request"
    fetched = [u for u in state["retrieved"] if u.role == "market_analyst"]
    assert [u.tool for u in fetched] == ["get_indicators"]
    assert [c.role for c in state["usage"]].count("market_analyst") == 1  # the paid answer
