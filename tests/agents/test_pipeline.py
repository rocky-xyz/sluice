import json
import re
import sqlite3
import threading
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from sluice.agents import indicators
from sluice.agents.cache import CallCache
from sluice.agents.config import (
    ANALYST_KEYS,
    FundamentalsConfig,
    NewsConfig,
    PipelineConfig,
    PricesConfig,
    load_config,
)
from sluice.agents.events import LLMCalled, NodeFinished, NodeStarted
from sluice.agents.graph import Deps, build_graph, open_checkpointer, run
from sluice.agents.llm import CachedLLM, LLMError, LLMRequest, LLMResponse
from sluice.agents.prefetch import (
    backtest_decision_time,
    prefetch_news,
    prefetch_prices,
    select_news,
)
from sluice.agents.state import (
    Gap,
    Meta,
    cited_refs,
    dump_state,
    make_run_id,
    malformed_citations,
    merge_meta,
)
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.models import NewsItem
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore
from tests.fundamentals.statements import stock
from tests.prices.series import series, with_wicks

DAY = date(2026, 9, 30)
CLOSE = datetime(2026, 9, 30, 20, 0, tzinfo=UTC)  # 16:00 Eastern
NEWS = NewsConfig(lookback_days=14, max_items=50)
CONFIG = PipelineConfig(
    version="t1",
    digest="abc12345",
    debate_rounds=0,  # most tests are about everything but the debate
    temperature=0.0,
    retries=2,
    models={
        "market_analyst": "deepseek-fast",
        "news_analyst": "deepseek-fast",
        "fundamentals_analyst": "deepseek-fast",
        "bull": "deepseek-fast",
        "bear": "deepseek-fast",
        "research_manager": "deepseek-deep",
    },
    prices=PricesConfig(lookback_days=250, benchmark="SPY"),
    news=NEWS,
    fundamentals=FundamentalsConfig(lag_days=60, quarters=4),
    prompts={
        "market_analyst": "You are the market analyst.",
        "news_analyst": "You are the news analyst.",
        "fundamentals_analyst": "You are the fundamentals analyst.",
        "bull": "You argue for.",
        "bear": "You argue against.",
        "research_manager": "You decide.",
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


@pytest.fixture
def store(tmp_path):
    with NewsStore(tmp_path / "news.db") as store:
        yield store


@pytest.fixture
def stocked(store):
    """Two stories before the close, one at the close, one after."""
    store.add(
        [
            article(1, CLOSE - timedelta(days=2)),
            article(2, CLOSE - timedelta(seconds=1)),
            article(3, CLOSE),
            article(4, CLOSE + timedelta(hours=1)),
        ]
    )
    return store


def verdict(*refs: str, rating: str = "overweight") -> str:
    return json.dumps(
        {
            "rating": rating,
            "confidence": 0.6,
            "evidence": [{"claim": "Demand is strong.", "direction": "bullish", "refs": list(refs)}],
            "rationale": "The news leans positive.",
        }
    )


class FakeModel:
    """Stands in for DeepSeek. Each role answers from its own queue; the last answer repeats."""

    def __init__(
        self,
        analyst=("Demand is strong [N1]. Supply is tight [N2].",),
        manager=None,
        market=("The trend is up [P:ret_5d].",),
        fundamentals=("Revenue keeps growing [F:revenue_q0].",),
        bull=("It will rise [N1].",),
        bear=("It will fall [P:ret_5d].",),
    ):
        self.answers = {
            "market_analyst": list(market),
            "news_analyst": list(analyst),
            "fundamentals_analyst": list(fundamentals),
            "bull": list(bull),
            "bear": list(bear),
            "research_manager": list(manager if manager is not None else [verdict("N1")]),
        }
        self.requests: list[tuple[str, LLMRequest]] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        role = ROLE_OF_PROMPT[request.messages[0].content]
        self.requests.append((role, request))
        queue = self.answers[role]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return LLMResponse(text=answer, input_tokens=100, output_tokens=20)

    def asked(self, role: str) -> list[LLMRequest]:
        return [request for asked, request in self.requests if asked == role]


def pipeline(
    store,
    tmp_path,
    model,
    cache_name="llm.db",
    checkpoints=True,
    with_statements=True,
    config=CONFIG,
    **extra,
):
    cache = CallCache(tmp_path / cache_name)
    saver = open_checkpointer(tmp_path / "checkpoints.db") if checkpoints else None
    prices = PriceStore(tmp_path / "prices.db")
    if prices.latest("NVDA") is None:
        prices.replace("NVDA", series(DAY, 260, drift=0.002))
        prices.replace("SPY", series(DAY, 260, drift=0.001))
    statements = FundamentalsStore(tmp_path / "statements")
    if with_statements:
        stock(statements, "NVDA")
    llm = CachedLLM(cache, model, sleep=lambda _: None, on_event=extra.get("on_event"))
    return build_graph(Deps(store, prices, statements, llm, config, **extra), saver)


def roles_used(state) -> list[tuple[str, bool]]:
    return sorted((call.role, call.cached) for call in state["usage"])


def go(graph, repeat=0, **kwargs):
    return run(graph, CONFIG, kwargs.pop("ticker", "NVDA"), CLOSE, repeat=repeat, **kwargs)


# --- decision time ---


def test_backtest_decides_at_the_close():
    assert backtest_decision_time(DAY) == CLOSE


def test_early_close_day_decides_at_the_early_close():
    # the day after Thanksgiving closes at 13:00 Eastern
    assert backtest_decision_time(date(2026, 11, 27)) == datetime(2026, 11, 27, 18, 0, tzinfo=UTC)


@pytest.mark.parametrize("day", [date(2026, 10, 3), date(2026, 12, 25)])
def test_a_day_without_trading_is_refused(day):
    with pytest.raises(ValueError, match="not a trading day"):
        backtest_decision_time(day)


# --- prefetch ---


def test_nothing_published_at_or_after_the_decision_time_is_fetched(stocked):
    news, gaps = prefetch_news(stocked, "NVDA", CLOSE, NEWS)
    assert [item.title for item in news] == ["Chipmaker headline 1", "Chipmaker headline 2"]
    assert all(item.published_at < CLOSE for item in news)
    assert gaps == []


def test_news_older_than_the_lookback_is_left_out(store):
    store.add([article(1, CLOSE - timedelta(days=14, seconds=1)), article(2, CLOSE - timedelta(days=14))])
    news, _ = prefetch_news(store, "NVDA", CLOSE, NEWS)
    assert [item.title for item in news] == ["Chipmaker headline 2"]


def test_each_item_is_numbered_by_its_store_id(stocked):
    news, _ = prefetch_news(stocked, "NVDA", CLOSE, NEWS)
    stored = {f"N{item.id}": item.title for item in stocked.query("NVDA", before=CLOSE)}
    assert {item.ref: item.title for item in news} == stored


def test_no_news_is_recorded_as_a_gap(store):
    news, gaps = prefetch_news(store, "NVDA", CLOSE, NEWS)
    assert news == []
    assert [gap.kind for gap in gaps] == ["news"]


def test_over_the_cap_the_most_reprinted_then_most_recent_are_kept(store):
    store.add([article(n, CLOSE - timedelta(days=5) + timedelta(hours=n)) for n in range(1, 5)])
    # a second vendor-side copy of story 1, an hour later, makes it a reprinted story
    store.add([article(9, CLOSE - timedelta(days=5) + timedelta(hours=2), title="Chipmaker headline 1")])
    store.rebuild_clusters()
    found = store.query("NVDA", before=CLOSE)
    assert {item.title: item.reprint_count for item in found}["Chipmaker headline 1"] == 1

    kept = select_news(found, max_items=2)
    assert [item.title for item in kept] == ["Chipmaker headline 1", "Chipmaker headline 4"]


# --- state helpers ---


def test_citations_are_read_from_square_brackets():
    text = "Up [N12]. Down [N3, N40] and [P:rsi14]; not N99, not [note] and not [F: x]."
    assert cited_refs(text) == {"N12", "N3", "N40", "P:rsi14"}


def test_ids_may_be_separated_by_semicolons():
    text = "Margins grew [F:gross_margin_q0; F:gross_margin_yoy_q0] and [N7;N8, S:news_signal]."
    assert cited_refs(text) == {
        "F:gross_margin_q0", "F:gross_margin_yoy_q0", "N7", "N8", "S:news_signal",
    }  # fmt: skip
    assert malformed_citations(text) == []


@pytest.mark.parametrize(
    "group", ["[S]", "[N]", "[S:]", "[N12x]", "[F: x]", "[N1, see above]", "[N1,]", "[P:rsi_14; P]"]
)
def test_a_group_that_tries_to_cite_but_is_not_valid_is_malformed(group):
    assert malformed_citations(f"Weak negative {group}. Up [N1].") == [group]
    assert cited_refs(group) == set()


@pytest.mark.parametrize("group", ["[sic]", "remain[s]", "[ed]", "[same refs]", "[Nvidia]", "[S&P]"])
def test_ordinary_brackets_are_not_citations_and_not_malformed(group):
    assert malformed_citations(f"Text {group} here [N1].") == []


def test_a_report_with_a_malformed_citation_is_asked_again(stocked, tmp_path):
    model = FakeModel(analyst=["Leans down [S]. Up [N1].", "Demand is strong [N1]."])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["reports"]["news"].text == "Demand is strong [N1]."
    assert len(model.asked("news_analyst")) == 2


def test_a_turn_with_a_malformed_citation_is_asked_again(stocked, tmp_path):
    model = FakeModel(analyst=["Demand is strong [N1]."], bull=["Up [N1; S].", "Up [N1]."])
    state = go(pipeline(stocked, tmp_path, model, config=debating(1)))

    assert state["debate"][0].text == "Up [N1]."
    assert len(model.asked("bull")) == 2


def test_ids_a_report_cites_with_semicolons_may_be_cited_downstream(stocked, tmp_path):
    model = FakeModel(analyst=["Demand [N1; N2]."], bull=["It will rise [N2]."], manager=[verdict("N2")])
    state = go(pipeline(stocked, tmp_path, model, config=debating(1)))

    assert state["meta"].status == "ok"
    assert state["decision"].evidence[0].refs == ["N2"]
    assert len(model.asked("bull")) == 1


def test_run_id_follows_from_the_run_parameters():
    first = make_run_id("NVDA", CLOSE, "v1", "abc12345", 0)
    assert first == make_run_id("NVDA", CLOSE, "v1", "abc12345", 0)
    assert first == "NVDA_20260930T2000Z_v1-abc12345_r0"
    others = {
        make_run_id("AMD", CLOSE, "v1", "abc12345", 0),
        make_run_id("NVDA", CLOSE + timedelta(days=1), "v1", "abc12345", 0),
        make_run_id("NVDA", CLOSE, "v2", "abc12345", 0),
        make_run_id("NVDA", CLOSE, "v1", "ffff0000", 0),
        make_run_id("NVDA", CLOSE, "v1", "abc12345", 1),
    }
    assert len(others | {first}) == 6


def test_a_failed_run_stays_failed_when_updates_are_merged():
    ok = Meta(
        run_id="r", ticker="NVDA", decision_time=CLOSE, mode="backtest",
        config_version="t1", config_digest="d", repeat=0,
    )  # fmt: skip
    one = ok.model_copy(update={"status": "failed", "failure": "a"})
    two = ok.model_copy(update={"status": "failed", "failure": "b"})
    assert merge_meta(None, ok) == ok
    assert merge_meta(ok, one) == one
    assert merge_meta(one, ok) == one
    assert merge_meta(one, two).failure == "a; b"


# --- config ---


def test_the_shipped_config_loads():
    config = load_config("v3", Path(__file__).parents[2] / "configs")
    assert config.version == "v3"
    assert set(config.models) == set(config.prompts) == {
        "market_analyst", "news_analyst", "fundamentals_analyst", "bull", "bear", "research_manager",
    }  # fmt: skip
    assert config.debate_rounds == 1
    assert (config.fundamentals.lag_days, config.fundamentals.quarters) == (60, 4)
    assert (config.prices.lookback_days, config.prices.benchmark) == (250, "SPY")
    assert (config.temperature, config.retries) == (0.0, 2)
    assert (config.news.lookback_days, config.news.max_items) == (14, 50)


def test_an_edited_config_has_another_digest_and_unknown_keys_are_refused(tmp_path):
    source = (Path(__file__).parents[2] / "configs/pipeline/v3.toml").read_text()
    folder = tmp_path / "pipeline"
    folder.mkdir()
    (folder / "v1.toml").write_text(source)
    (folder / "v2.toml").write_text(source.replace("max_items = 50", "max_items = 40"))
    (folder / "v3.toml").write_text("temprature = 1.0\n" + source)

    assert load_config("v1", tmp_path).digest != load_config("v2", tmp_path).digest
    with pytest.raises(ValueError):
        load_config("v3", tmp_path)


# Picking analysts and indicators (docs/specs/10-configurable-components.md, task 11.3).


def configured(**changes) -> PipelineConfig:
    """CONFIG with `changes`, validated as a loaded file would be."""
    tree = CONFIG.model_dump()
    for key, value in changes.items():
        if "." in key:
            section, name = key.split(".")
            tree[section] = {**tree[section], name: value}
        else:
            tree[key] = value
    return PipelineConfig(**tree)


@pytest.mark.parametrize("version, digest", [
    ("v3", "49da8839"),
])  # fmt: skip
def test_the_shipped_configs_keep_their_digests_and_choose_everything(version, digest):
    config = load_config(version, Path(__file__).parents[2] / "configs")
    assert config.digest == digest  # their runs and cached answers stay theirs
    assert (config.analysts, config.prices.indicators) == (None, None)
    assert config.selected_analysts == ("market", "news", "fundamentals")
    assert config.prices.selected_indicators == indicators.NAMES


def test_analysts_and_indicators_are_read_from_the_file(tmp_path):
    shipped = (Path(__file__).parents[2] / "configs/pipeline/v3.toml").read_text()
    # without [tools]: a config whose analysts use tools takes them all
    source = re.sub(r"\[tools\].*?(?=\[prompts\])", "", shipped, flags=re.DOTALL)
    folder = tmp_path / "pipeline"
    folder.mkdir()
    picked = source.replace(
        'benchmark = "SPY"', 'benchmark = "SPY"\nindicators = ["kdj_k", "ret_5d"]'
    )
    (folder / "custom.toml").write_text('analysts = ["news", "market"]\n' + picked)

    config = load_config("custom", tmp_path)
    assert config.selected_analysts == ("market", "news")  # in the fixed order
    assert config.prices.selected_indicators == ("ret_5d", "kdj_k")


def test_indicators_written_in_another_order_select_the_same():
    one = configured(**{"prices.indicators": ("rsi_14", "bb_pctb_20")})
    two = configured(**{"prices.indicators": ("bb_pctb_20", "rsi_14")})
    assert one.prices.selected_indicators == two.prices.selected_indicators


@pytest.mark.parametrize("changes, message", [
    ({"analysts": ()}, "analysts is empty"),
    ({"analysts": ("news", "news")}, "more than once"),
    ({"analysts": ("macro",)}, "analysts"),
    ({"prices.indicators": ()}, "indicators is empty"),
    ({"prices.indicators": ("rsi_14", "rsi_14")}, "more than once"),
    ({"prices.indicators": ("rsi_14", "sma_7")}, "sma_7"),
    ({"analysts": ("news",), "prices.indicators": ("rsi_14",)}, "market analyst is not chosen"),
    ({"news.weighted": True}, "news.weighted"),  # weighted news is gone (docs/specs/14)
    ({"analysts": ("market", "news"), "tools": {}}, "[tools]"),
    ({"prices.indicators": ("rsi_14",), "tools": {}}, "[tools]"),
])  # fmt: skip
def test_choices_that_do_not_fit_are_refused(changes, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        configured(**changes)


def test_tools_take_all_three_analysts_written_out_or_left_out():
    assert configured(tools={}).tools is not None
    assert configured(tools={}, analysts=("fundamentals", "market", "news")).tools is not None


# --- the graph ---


def test_a_run_ends_with_a_rating_and_its_evidence(stocked, tmp_path):
    model = FakeModel()
    state = go(pipeline(stocked, tmp_path, model))

    assert state["meta"].status == "ok"
    assert state["meta"].run_id == "NVDA_20260930T2000Z_t1-abc12345_r0"
    assert state["reports"]["news"].text == "Demand is strong [N1]. Supply is tight [N2]."
    decision = state["decision"]
    assert (decision.rating, decision.confidence) == ("overweight", 0.6)
    assert decision.evidence[0].refs == ["N1"]
    assert decision.notes == []
    assert set(state["reports"]) == {"market", "news", "fundamentals"}
    assert sorted((c.role, c.model, c.cached) for c in state["usage"]) == [
        ("fundamentals_analyst", "deepseek-fast", False),
        ("market_analyst", "deepseek-fast", False),
        ("news_analyst", "deepseek-fast", False),
        ("research_manager", "deepseek-deep", False),
    ]


def test_each_role_uses_its_configured_model_prompt_and_temperature(stocked, tmp_path):
    model = FakeModel()
    go(pipeline(stocked, tmp_path, model))

    assert sorted(role for role, _ in model.requests) == sorted(set(CONFIG.models) - {"bull", "bear"})
    assert model.requests[-1][0] == "research_manager"  # after all three analysts
    for role, request in model.requests:
        assert request.model == CONFIG.models[role]
        assert request.messages[0].content == CONFIG.prompts[role]
        assert request.temperature == 0.0
        assert request.json_mode is (role == "research_manager")


def test_each_analyst_sees_its_own_snapshot_and_the_manager_only_the_reports(stocked, tmp_path):
    model = FakeModel()
    state = go(pipeline(stocked, tmp_path, model))
    inputs = state["inputs"]
    shown = {role: request.messages[1].content for role, request in model.requests}

    news, manager = shown["news_analyst"], shown["research_manager"]
    for item in inputs.news:
        assert f"[{item.ref}]" in news and item.title in news and item.summary in news
        assert item.title not in manager and item.summary not in manager
    assert "Chipmaker headline 3" not in news and "Chipmaker headline 4" not in news

    assert all(f"[{item.ref}]" in shown["market_analyst"] for item in inputs.prices)
    assert all(f"[{item.ref}]" in shown["fundamentals_analyst"] for item in inputs.fundamentals)
    assert "[P:" not in news and "[F:" not in news
    assert "[N" not in shown["market_analyst"] and "[F:" not in shown["market_analyst"]
    assert "[N" not in shown["fundamentals_analyst"] and "[P:" not in shown["fundamentals_analyst"]

    for report in state["reports"].values():
        assert report.text in manager
    revenue = next(item for item in inputs.fundamentals if item.name == "revenue_q0")
    assert f"{revenue.value:,.0f}" in shown["fundamentals_analyst"]
    assert f"{revenue.value:,.0f}" not in manager


def test_a_report_citing_an_unknown_id_is_asked_again(stocked, tmp_path):
    model = FakeModel(analyst=["Big news [N999].", "No sources at all.", "Demand is strong [N1]."])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["reports"]["news"].text == "Demand is strong [N1]."
    assert len(model.asked("news_analyst")) == 3


def test_evidence_citing_an_unknown_id_is_asked_again(stocked, tmp_path):
    # N999 does not exist; N2 exists but the report never cites it
    model = FakeModel(analyst=["Demand is strong [N1]."], manager=[verdict("N999"), verdict("N2"), verdict("N1")])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["decision"].evidence[0].refs == ["N1"]
    assert len(model.asked("research_manager")) == 3
    assert [c.role for c in state["usage"]].count("research_manager") == 3


@pytest.mark.parametrize("bad", ["not json", '{"rating": "strong buy"}', verdict(), verdict("N999")])
def test_without_an_acceptable_answer_the_run_fails_and_has_no_rating(stocked, tmp_path, bad):
    model = FakeModel(manager=[bad])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert state["meta"].failure.startswith("research_manager:")
    assert state.get("decision") is None
    assert len(model.asked("research_manager")) == CONFIG.retries + 1
    assert dump_state(state)["decision"] is None


def test_a_failed_analyst_ends_the_run_before_the_manager(stocked, tmp_path):
    model = FakeModel(analyst=[LLMError("HTTP 401")])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert state["meta"].failure == "news_analyst: HTTP 401"
    assert model.asked("research_manager") == []


def test_an_analyst_without_data_is_not_asked_and_the_gap_is_noted(store, tmp_path):
    model = FakeModel(manager=[verdict("P:ret_5d")])
    state = go(pipeline(store, tmp_path, model, with_statements=False))

    assert model.asked("news_analyst") == [] and model.asked("fundamentals_analyst") == []
    assert state["reports"]["news"].no_data and state["reports"]["fundamentals"].no_data
    assert sorted(gap.kind for gap in state["inputs"].gaps) == ["fundamentals", "news"]
    assert state["meta"].status == "ok"
    assert state["decision"].notes == [
        "Gap in news: no items in the 14 days before the decision time.",
        "Gap in fundamentals: no statements stored for this ticker.",
    ]
    assert "(no data)" in model.asked("research_manager")[0].messages[1].content


def test_when_no_analyst_has_data_the_manager_is_not_asked_and_the_run_fails(store, tmp_path):
    model = FakeModel()
    cache = CallCache(tmp_path / "llm.db")
    empty = Deps(
        store,
        PriceStore(tmp_path / "none.db"),
        FundamentalsStore(tmp_path / "none"),
        CachedLLM(cache, model),
        CONFIG,
    )
    state = go(build_graph(empty))

    assert model.requests == []
    assert state["meta"].status == "failed"
    assert state["meta"].failure == "research_manager: no report has any data"
    assert state.get("decision") is None


def test_failures_of_two_analysts_at_once_are_both_recorded(stocked, tmp_path):
    model = FakeModel(analyst=[LLMError("HTTP 401")], market=[LLMError("HTTP 402")])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert "news_analyst: HTTP 401" in state["meta"].failure
    assert "market_analyst: HTTP 402" in state["meta"].failure
    assert model.asked("research_manager") == []
    assert state["reports"]["fundamentals"].text == "Revenue keeps growing [F:revenue_q0]."


# --- cache, repeats, checkpoints ---


def test_a_finished_run_is_returned_without_new_calls(stocked, tmp_path):
    model = FakeModel()
    first = go(pipeline(stocked, tmp_path, model))
    again = go(pipeline(stocked, tmp_path, model))

    assert len(model.requests) == 4
    assert dump_state(again) == dump_state(first)


def test_without_checkpoints_a_rerun_is_served_by_the_cache(stocked, tmp_path):
    model = FakeModel()
    first = go(pipeline(stocked, tmp_path, model, checkpoints=False))
    again = go(pipeline(stocked, tmp_path, model, checkpoints=False))

    assert len(model.requests) == 4
    assert all(call.cached for call in again["usage"])
    assert again["decision"] == first["decision"]
    assert again["inputs"] == first["inputs"]


def test_another_repeat_is_another_run_with_new_calls(stocked, tmp_path):
    model = FakeModel()
    graph = pipeline(stocked, tmp_path, model)
    first, second = go(graph, repeat=0), go(graph, repeat=1)

    assert len(model.requests) == 8
    assert (first["meta"].repeat, second["meta"].repeat) == (0, 1)
    assert first["meta"].run_id != second["meta"].run_id


def test_an_interrupted_run_continues_after_its_last_finished_node(stocked, tmp_path):
    model = FakeModel(manager=[RuntimeError("power cut"), verdict("N1")])
    with pytest.raises(RuntimeError, match="power cut"):
        go(pipeline(stocked, tmp_path, model))

    # an empty cache: only the checkpoint can spare the analyst a second call
    state = go(pipeline(stocked, tmp_path, model, cache_name="fresh.db"))
    assert state["meta"].status == "ok"
    assert len(model.asked("news_analyst")) == 1
    assert roles_used(state) == [
        ("fundamentals_analyst", False),
        ("market_analyst", False),
        ("news_analyst", False),
        ("research_manager", False),
    ]


def test_a_failed_run_starts_over_and_only_asks_what_failed(stocked, tmp_path):
    model = FakeModel(manager=[LLMError("HTTP 401"), verdict("N1")])
    failed = go(pipeline(stocked, tmp_path, model))
    assert failed["meta"].status == "failed"

    state = go(pipeline(stocked, tmp_path, model))
    assert state["meta"].status == "ok"
    assert len(model.asked("news_analyst")) == 1
    assert roles_used(state) == [
        ("fundamentals_analyst", True),
        ("market_analyst", True),
        ("news_analyst", True),
        ("research_manager", False),
    ]


def test_checkpoints_are_read_back_as_the_same_objects_without_warnings(stocked, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = go(pipeline(stocked, tmp_path, FakeModel()))
        saver = SqliteSaver(sqlite3.connect(tmp_path / "checkpoints.db"))
        assert saver.get_tuple({"configurable": {"thread_id": first["meta"].run_id}}) is not None
        again = go(pipeline(stocked, tmp_path, FakeModel()))
    assert isinstance(again["meta"], Meta)
    assert again == first


def test_the_saved_state_has_all_six_layers(stocked, tmp_path):
    saved = dump_state(go(pipeline(stocked, tmp_path, FakeModel())))
    assert list(saved) == ["meta", "inputs", "reports", "debate", "decision", "usage"]
    assert json.loads(json.dumps(saved)) == saved
    assert saved["meta"]["decision_time"] == "2026-09-30T20:00:00Z"
    assert saved["debate"] == []


# --- prices ---

PRICES = CONFIG.prices
NOON = datetime(2026, 9, 30, 16, 0, tzinfo=UTC)  # 12:00 Eastern, the session still open
DAY_BEFORE = date(2026, 9, 29)


@pytest.fixture
def prices(tmp_path):
    with PriceStore(tmp_path / "prices.db") as prices:
        prices.replace("NVDA", series(date(2026, 10, 9), 267, drift=0.002))
        prices.replace("SPY", series(date(2026, 10, 9), 267, drift=0.001))
        yield prices


def test_a_backtest_at_the_close_uses_that_days_bar(prices):
    shown, as_of, gaps = prefetch_prices(prices, "NVDA", CLOSE, PRICES)
    assert as_of == DAY
    assert [item.name for item in shown] == list(indicators.NAMES)
    assert all(item.ref == f"P:{item.name}" for item in shown)
    assert gaps == []


def test_during_trading_hours_the_last_finished_day_is_used(prices):
    _, as_of, _ = prefetch_prices(prices, "NVDA", NOON, PRICES)
    assert as_of == DAY_BEFORE


def test_changing_every_later_price_changes_no_indicator(prices):
    before = prefetch_prices(prices, "NVDA", CLOSE, PRICES)
    for ticker in ("NVDA", "SPY"):
        bars = prices.history(ticker, date(2026, 10, 9), limit=1000)
        prices.replace(
            ticker,
            [
                bar if bar.day <= DAY else bar.model_copy(update={"close": 1.0, "volume": 9e9})
                for bar in bars
            ],
        )
    assert prefetch_prices(prices, "NVDA", CLOSE, PRICES) == before

    # and the check has teeth: changing the decision day's own bar does change them
    bars = prices.history("NVDA", date(2026, 10, 9), limit=1000)
    prices.replace(
        "NVDA", [bar if bar.day != DAY else bar.model_copy(update={"close": 1.0}) for bar in bars]
    )
    assert prefetch_prices(prices, "NVDA", CLOSE, PRICES) != before


def test_indicators_match_the_formulas_on_the_visible_bars(prices):
    shown, _, _ = prefetch_prices(prices, "NVDA", CLOSE, PRICES)
    values = {item.name: item.value for item in shown}
    own = prices.history("NVDA", DAY, limit=250)
    index = prices.history("SPY", DAY, limit=250)

    assert len(own) == 250
    assert values["ret_5d"] == round(own[-1].close / own[-6].close - 1, 4)
    expected = (own[-1].close / own[-21].close) - (index[-1].close / index[-21].close)
    assert values["excess_20d"] == round(expected, 4)


def test_no_price_level_is_shown(prices):
    shown, _, _ = prefetch_prices(prices, "NVDA", CLOSE, PRICES)
    closes = {round(bar.close, 4) for bar in prices.history("NVDA", DAY, limit=250)}
    assert not closes & {item.value for item in shown}


def test_a_short_history_is_used_as_far_as_it_goes_and_the_rest_is_a_gap(tmp_path):
    with PriceStore(tmp_path / "short.db") as short:
        short.replace("NEWCO", series(DAY, 30))
        short.replace("SPY", series(DAY, 250))
        shown, _, gaps = prefetch_prices(short, "NEWCO", CLOSE, PRICES)

    assert {item.name for item in shown} == {
        "ret_5d", "ret_20d", "excess_5d", "excess_20d", "vol_20d", "rsi_14", "volume_ratio_20d",
    }  # fmt: skip
    assert [gap.reason for gap in gaps] == [
        "could not compute: ret_60d, excess_60d, vs_sma50, vs_sma200"
    ]


def test_no_prices_and_stale_prices_are_gaps(tmp_path):
    with PriceStore(tmp_path / "gaps.db") as store:
        assert prefetch_prices(store, "NVDA", CLOSE, PRICES) == (
            [], None, [Gap(kind="prices", reason="no price history")],
        )  # fmt: skip
        store.replace("NVDA", series(DAY_BEFORE, 250))
        store.replace("SPY", series(DAY_BEFORE, 250))
        _, as_of, gaps = prefetch_prices(store, "NVDA", CLOSE, PRICES)
    assert as_of == DAY_BEFORE
    assert gaps[0].reason == "prices end on 2026-09-29, before the last closed session 2026-09-30"


def test_the_benchmark_itself_has_no_excess_return_and_no_gap(prices):
    shown, _, gaps = prefetch_prices(prices, "SPY", CLOSE, PRICES)
    assert not any(item.name.startswith("excess_") for item in shown)
    assert len(shown) == len(indicators.NAMES) - 3
    assert gaps == []


def test_the_run_snapshot_holds_the_indicators_but_the_news_analyst_cannot_cite_them(
    stocked, tmp_path
):
    model = FakeModel(analyst=["Momentum is strong [P:ret_5d].", "Demand is strong [N1]."])
    state = go(pipeline(stocked, tmp_path, model))

    assert state["inputs"].prices_as_of == DAY
    assert len(state["inputs"].prices) == len(indicators.NAMES)
    assert "P:ret_5d" in state["inputs"].refs()
    assert len(model.asked("news_analyst")) == 2
    assert "ret_5d" not in model.asked("news_analyst")[0].messages[1].content
    assert dump_state(state)["inputs"]["prices"][0] == {
        "ref": "P:ret_5d", "name": "ret_5d", "value": state["inputs"].prices[0].value,
    }  # fmt: skip


def test_the_manager_may_cite_what_any_report_cites(stocked, tmp_path):
    model = FakeModel(manager=[verdict("P:ret_5d", "N1", "F:revenue_q0")])
    state = go(pipeline(stocked, tmp_path, model))
    assert state["decision"].evidence[0].refs == ["P:ret_5d", "N1", "F:revenue_q0"]


# --- debate ---


def debating(rounds: int) -> PipelineConfig:
    return CONFIG.model_copy(update={"debate_rounds": rounds})


def spoken(model: FakeModel) -> list[str]:
    return [role for role, _ in model.requests if role in ("bull", "bear")]


@pytest.mark.parametrize("rounds", [0, 1, 2, 3])
def test_n_rounds_give_2n_turns_bull_first(stocked, tmp_path, rounds):
    model = FakeModel()
    state = go(pipeline(stocked, tmp_path, model, config=debating(rounds)))

    assert [(t.round, t.side) for t in state.get("debate", [])] == [
        (n, side) for n in range(1, rounds + 1) for side in ("bull", "bear")
    ]
    assert spoken(model) == ["bull", "bear"] * rounds
    assert model.requests[-1][0] == "research_manager"
    assert state["meta"].status == "ok"
    assert len(dump_state(state)["debate"]) == 2 * rounds


def test_each_turn_sees_the_reports_and_the_turns_before_it_but_no_inputs(stocked, tmp_path):
    model = FakeModel(bull=["Up first [N1].", "Up again [N2]."], bear=["Down first [N1]."])
    state = go(pipeline(stocked, tmp_path, model, config=debating(2)))
    prompts = [r.messages[1].content for role, r in model.requests if role in ("bull", "bear")]
    first_bull, first_bear, second_bull, second_bear = prompts

    for prompt in prompts:
        assert all(report.text in prompt for report in state["reports"].values())
        assert not any(item.title in prompt for item in state["inputs"].news)
    assert "debate" not in first_bull  # the opening turn has nothing to answer
    assert "Up first [N1]." in first_bear and "Down first" not in first_bear
    assert "Up first [N1]." in second_bull and "Down first [N1]." in second_bull
    assert "Up again [N2]." in second_bear

    manager = model.asked("research_manager")[0].messages[1].content
    for turn in state["debate"]:
        assert f"## debate, round {turn.round}, {turn.side}\n{turn.text}" in manager


def test_a_turn_citing_nothing_or_something_outside_the_reports_is_asked_again(stocked, tmp_path):
    # N2 exists but no report cites it here
    model = FakeModel(
        analyst=["Demand is strong [N1]."],
        bull=["It just will.", "Because [N2].", "Because [N999].", "It will rise [N1]."],
    )
    config = debating(1).model_copy(update={"retries": 3})
    state = go(pipeline(stocked, tmp_path, model, config=config))

    assert state["debate"][0].text == "It will rise [N1]."
    assert len(model.asked("bull")) == 4
    assert [c.role for c in state["usage"]].count("bull") == 4


@pytest.mark.parametrize(
    ("answers", "asked"),
    [({"bull": [LLMError("HTTP 401")]}, ["bull"]), ({"bear": ["No sources."]}, ["bull"] + ["bear"] * 3)],
)
def test_a_failed_debater_ends_the_run_without_a_rating(stocked, tmp_path, answers, asked):
    model = FakeModel(**answers)
    state = go(pipeline(stocked, tmp_path, model, config=debating(2)))

    assert state["meta"].status == "failed"
    assert state["meta"].failure.startswith(asked[-1] + ":")
    assert spoken(model) == asked
    assert model.asked("research_manager") == []
    assert state.get("decision") is None


def test_there_is_no_debate_when_no_report_has_data(store, tmp_path):
    model = FakeModel()
    cache = CallCache(tmp_path / "llm.db")
    empty = Deps(
        store,
        PriceStore(tmp_path / "none.db"),
        FundamentalsStore(tmp_path / "none"),
        CachedLLM(cache, model),
        debating(1),
    )
    state = go(build_graph(empty))
    assert model.requests == []
    assert state["meta"].failure == "research_manager: no report has any data"


def test_an_interrupted_debate_continues_with_the_next_turn(stocked, tmp_path):
    model = FakeModel(bear=[RuntimeError("power cut"), "It will fall [N1]."])
    with pytest.raises(RuntimeError, match="power cut"):
        go(pipeline(stocked, tmp_path, model, config=debating(2)))

    # an empty cache: only the checkpoint can spare the bull its first turn
    state = go(pipeline(stocked, tmp_path, model, cache_name="fresh.db", config=debating(2)))
    assert state["meta"].status == "ok"
    assert spoken(model) == ["bull", "bear", "bear", "bull", "bear"]
    assert [(t.round, t.side) for t in state["debate"]] == [
        (1, "bull"), (1, "bear"), (2, "bull"), (2, "bear"),
    ]  # fmt: skip


# --- events for the live panel (docs/specs/12, task 13.2) ---


class Listener:
    """Collects events from every thread, as the panel will."""

    def __init__(self):
        self.seen = []
        self._lock = threading.Lock()

    def __call__(self, event):
        with self._lock:
            self.seen.append(event)

    def nodes(self) -> list[tuple[str, str]]:
        return [
            ("start" if isinstance(e, NodeStarted) else "finish", e.name)
            for e in self.seen
            if isinstance(e, NodeStarted | NodeFinished)
        ]


def test_listening_leaves_the_final_state_as_it_is(stocked, tmp_path):
    quiet = go(pipeline(stocked, tmp_path / "a", FakeModel(), config=debating(1)))
    heard = Listener()
    graph = pipeline(stocked, tmp_path / "b", FakeModel(), config=debating(1), on_event=heard)
    loud = go(graph)
    assert dump_state(loud) == dump_state(quiet)
    snapshot = graph.get_state({"configurable": {"thread_id": loud["meta"].run_id}})
    assert dump_state(snapshot.values) == dump_state(quiet)


def test_every_node_reports_its_start_and_finish_once(stocked, tmp_path):
    heard = Listener()
    go(pipeline(stocked, tmp_path, FakeModel(), config=debating(2), on_event=heard))
    nodes = heard.nodes()
    analysts = {"market_analyst", "news_analyst", "fundamentals_analyst"}
    assert nodes[:2] == [("start", "prefetch"), ("finish", "prefetch")]
    assert sorted(n for kind, n in nodes if n in analysts and kind == "start") == sorted(analysts)
    assert sorted(n for kind, n in nodes if n in analysts and kind == "finish") == sorted(analysts)
    assert [n for kind, n in nodes if kind == "finish" and n in ("bull", "bear")] == [
        "bull", "bear", "bull", "bear",
    ]  # fmt: skip
    assert nodes[-2:] == [("start", "research_manager"), ("finish", "research_manager")]
    finished = {e.name: e for e in heard.seen if isinstance(e, NodeFinished)}
    assert "decision" in finished["research_manager"].update
    assert not any(e.failed for e in finished.values())


def test_llm_calls_say_which_node_asked(stocked, tmp_path):
    heard = Listener()
    go(pipeline(stocked, tmp_path, FakeModel(), on_event=heard))
    calls = sorted(e.node for e in heard.seen if isinstance(e, LLMCalled))
    assert calls == ["fundamentals_analyst", "market_analyst", "news_analyst", "research_manager"]
    assert all(e.input_tokens == 100 and not e.cached for e in heard.seen if isinstance(e, LLMCalled))


def test_a_resumed_run_reports_only_what_it_still_runs(stocked, tmp_path):
    model = FakeModel(manager=[RuntimeError("power cut"), verdict("N1")])
    first = Listener()
    with pytest.raises(RuntimeError, match="power cut"):
        go(pipeline(stocked, tmp_path, model, on_event=first))
    assert first.nodes()[-1] == ("finish", "research_manager")
    assert [e.failed for e in first.seen if isinstance(e, NodeFinished)][-1] is True

    second = Listener()
    state = go(pipeline(stocked, tmp_path, model, cache_name="fresh.db", on_event=second))
    assert state["meta"].status == "ok"
    assert second.nodes() == [("start", "research_manager"), ("finish", "research_manager")]


def test_a_listener_that_breaks_does_not_stop_the_run(stocked, tmp_path, caplog):
    def broken(event):
        raise ValueError("display fault")

    quiet = go(pipeline(stocked, tmp_path / "a", FakeModel()))
    loud = go(pipeline(stocked, tmp_path / "b", FakeModel(), on_event=broken))
    assert dump_state(loud) == dump_state(quiet)
    assert "event callback failed" in caplog.text


def test_without_a_listener_the_nodes_are_not_wrapped(stocked, tmp_path):
    graph = pipeline(stocked, tmp_path, FakeModel())
    node = graph.builder.nodes["research_manager"].runnable
    assert getattr(node, "func", None).__name__ == "research_manager_node"


# --- ad-hoc runs ---


def test_an_adhoc_run_collects_first_and_uses_the_same_graph(store, tmp_path):
    seen = []

    def collect_news(ticker, decision_time):
        seen.append(("news", ticker))
        store.add([article(1, CLOSE - timedelta(hours=1)), article(2, CLOSE + timedelta(hours=1))])
        return []

    def fetch_statements(ticker):
        seen.append(("statements", ticker))
        stock(FundamentalsStore(tmp_path / "statements"), ticker)

    model = FakeModel(analyst=["Demand is strong [N1]."])
    graph = pipeline(
        store, tmp_path, model, with_statements=False,
        collect_news=collect_news, fetch_statements=fetch_statements,
    )  # fmt: skip
    state = go(graph, mode="adhoc")

    assert seen == [("news", "NVDA"), ("statements", "NVDA")]
    assert state["meta"].mode == "adhoc"
    assert [item.title for item in state["inputs"].news] == ["Chipmaker headline 1"]
    assert len(state["inputs"].fundamentals) == 42
    assert state["inputs"].gaps == []
    assert state["decision"].notes == []  # NVDA is in the universe
    assert sorted(role for role, _ in model.requests) == sorted(set(CONFIG.models) - {"bull", "bear"})


def test_a_backtest_never_collects_or_fetches(stocked, tmp_path):
    def forbidden(*args):
        raise AssertionError("a backtest must not reach out")

    model = FakeModel(manager=[verdict("N1")])
    graph = pipeline(
        stocked, tmp_path, model, with_statements=False,
        collect_news=forbidden, fetch_statements=forbidden,
    )  # fmt: skip
    state = go(graph)
    assert state["meta"].status == "ok"
    assert "Gap in fundamentals: no statements stored for this ticker." in state["decision"].notes


def test_stored_statements_are_not_fetched_again(stocked, tmp_path):
    fetched = []
    graph = pipeline(
        stocked, tmp_path, FakeModel(),
        collect_news=lambda ticker, when: [], fetch_statements=fetched.append,
    )  # fmt: skip
    go(graph, mode="adhoc")
    assert fetched == []


def test_failed_collection_is_a_gap_and_the_run_goes_on_with_what_is_stored(stocked, tmp_path):
    graph = pipeline(
        stocked, tmp_path, FakeModel(), with_statements=False,
        collect_news=lambda ticker, when: ["live collection failed: no items returned"],
        fetch_statements=lambda ticker: "rate or daily limit reached",
    )  # fmt: skip
    state = go(graph, mode="adhoc")

    assert state["meta"].status == "ok"
    assert len(state["inputs"].news) == 2
    assert state["decision"].notes == [
        "Gap in news: live collection failed: no items returned.",
        "Gap in fundamentals: fetch failed: rate or daily limit reached.",
        "Gap in fundamentals: no statements stored for this ticker.",
    ]


def test_each_source_that_could_not_be_collected_is_its_own_gap(stocked, tmp_path):
    asked = []

    def collect_news(ticker, decision_time):
        asked.append((ticker, decision_time))
        return ["live collection failed: no items returned", "Finnhub not fetched: no key"]

    state = go(pipeline(stocked, tmp_path, FakeModel(), collect_news=collect_news), mode="adhoc")
    assert asked == [("NVDA", state["meta"].decision_time)]
    assert state["decision"].notes[:2] == [
        "Gap in news: live collection failed: no items returned.",
        "Gap in news: Finnhub not fetched: no key.",
    ]


def test_an_adhoc_ticker_outside_the_universe_is_marked(store, tmp_path):
    store.add([article(1, CLOSE - timedelta(hours=1)).model_copy(update={"tickers": ["TSLA"]})])
    model = FakeModel(analyst=["Demand is strong [N1]."], market=["unused"], fundamentals=["unused"])

    state = go(pipeline(store, tmp_path, model, with_statements=False), ticker="TSLA", mode="adhoc")
    assert state["meta"].status == "ok"
    assert state["decision"].notes[-1] == (
        "Outside the studied universe: there is no backtest evidence for this ticker."
    )

    # the same ticker as a backtest is not marked: the note is about ad-hoc analysis
    again = go(pipeline(store, tmp_path, model, with_statements=False), ticker="TSLA", repeat=1)
    assert not any("universe" in note for note in again["decision"].notes)


# --- choosing analysts and indicators (docs/specs/10-configurable-components.md, task 11.4) ---

LATER = date(2026, 10, 9)  # the stored bars go on past the decision day


@pytest.fixture
def wicked(tmp_path):
    """Prices with highs and lows, so that every indicator can be computed."""
    with PriceStore(tmp_path / "wicked.db") as prices:
        prices.replace("NVDA", with_wicks(series(LATER, 267, drift=0.002)))
        prices.replace("SPY", with_wicks(series(LATER, 267, drift=0.001)))
        yield prices


def picking(*names: str) -> PricesConfig:
    return PricesConfig(lookback_days=250, benchmark="SPY", indicators=names)


@pytest.mark.parametrize("name", indicators.ALL)
def test_no_indicator_moves_when_every_later_bar_changes(wicked, name):
    before = prefetch_prices(wicked, "NVDA", CLOSE, picking(name))
    assert [item.name for item in before[0]] == [name] and before[2] == []

    for ticker in ("NVDA", "SPY"):
        bars = wicked.history(ticker, LATER, limit=1000)
        wild = {"close": 1.0, "high": 500.0, "low": 0.5, "volume": 9e9}
        wicked.replace(
            ticker, [bar if bar.day <= DAY else bar.model_copy(update=wild) for bar in bars]
        )
    assert prefetch_prices(wicked, "NVDA", CLOSE, picking(name)) == before

    # and the check has teeth: changing the decision day's own bar does change it
    bars = wicked.history("NVDA", LATER, limit=1000)
    moved = {"close": bars[0].close, "low": bars[0].close * 0.99, "volume": 3e6}
    wicked.replace(
        "NVDA", [bar if bar.day != DAY else bar.model_copy(update=moved) for bar in bars]
    )
    assert prefetch_prices(wicked, "NVDA", CLOSE, picking(name)) != before


def test_only_the_picked_indicators_are_shown_in_the_registry_order(wicked):
    shown, _, gaps = prefetch_prices(wicked, "NVDA", CLOSE, picking("kdj_d", "rsi_14"))
    assert [item.name for item in shown] == ["rsi_14", "kdj_d"]
    assert gaps == []


def test_a_picked_indicator_without_highs_and_lows_is_a_gap(prices):
    shown, _, gaps = prefetch_prices(prices, "NVDA", CLOSE, picking("rsi_14", "atr_14_pct"))
    assert [item.name for item in shown] == ["rsi_14"]
    assert [gap.reason for gap in gaps] == ["could not compute: atr_14_pct"]


ABSENT_NOTE = "that says nothing about the stock either way."


def test_only_the_chosen_analysts_run_and_the_others_are_said_to_be_absent(stocked, tmp_path):
    model = FakeModel(bull=["It will rise [P:ret_5d]."], manager=[verdict("P:ret_5d")])
    config = configured(analysts=("market",), debate_rounds=1)
    state = go(pipeline(stocked, tmp_path, model, with_statements=False, config=config))

    assert state["meta"].status == "ok"
    assert set(state["reports"]) == {"market"}
    assert [role for role, _ in model.requests] == [
        "market_analyst", "bull", "bear", "research_manager",
    ]  # fmt: skip
    inputs = state["inputs"]
    assert inputs.prices and inputs.news == [] and inputs.fundamentals == []
    assert inputs.gaps == [] and state["decision"].notes == []  # left out is not missing
    note = f"This run has no news or fundamentals analyst; {ABSENT_NOTE}"
    for role in ("bull", "bear", "research_manager"):
        assert note in model.asked(role)[0].messages[1].content


def test_choosing_all_three_asks_exactly_what_the_default_asks(stocked, tmp_path):
    asked = []
    for name, config in [("default", CONFIG), ("all", configured(analysts=ANALYST_KEYS))]:
        model = FakeModel()
        go(pipeline(stocked, tmp_path / name, model, config=config))
        asked.append(sorted((role, request.messages) for role, request in model.requests))
    assert asked[0] == asked[1]
    assert ABSENT_NOTE not in asked[0][-1][1][1].content  # the research manager's prompt


def test_when_every_chosen_analyst_has_nothing_the_run_fails(stocked, tmp_path):
    model = FakeModel()
    config = configured(analysts=("fundamentals",))
    state = go(pipeline(stocked, tmp_path, model, with_statements=False, config=config))
    assert state["meta"].status == "failed"
    assert "no report has any data" in state["meta"].failure
    assert model.requests == []  # the stored news is not looked at: its analyst is not chosen


def test_an_adhoc_run_only_brings_in_what_its_analysts_need(store, tmp_path):
    def forbidden(*args):
        raise AssertionError("nothing reads it in this config")

    model = FakeModel(manager=[verdict("P:ret_5d")])
    graph = pipeline(
        store, tmp_path, model, with_statements=False, config=configured(analysts=("market",)),
        collect_news=forbidden, fetch_statements=forbidden,
    )  # fmt: skip
    state = go(graph, mode="adhoc")
    assert state["meta"].status == "ok"
    assert state["inputs"].gaps == []


# Only DeepSeek in a pipeline config: it can be backtested (docs/specs/13).


@pytest.mark.parametrize("model", ["claude-opus-5-5", "openrouter:qwen/qwen4-max", "gpt-5"])
def test_a_pipeline_config_with_another_model_is_refused(model):
    with pytest.raises(ValueError, match="only name DeepSeek models"):
        configured(models={**CONFIG.models, "bull": model})
