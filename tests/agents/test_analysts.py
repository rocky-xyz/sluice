"""The analyst stage the council runs on, and what it is built from.

Config, citations, the price indicators and news choice, and the stage's graph:
ad-hoc collection, checkpoints and the events the live panel listens to.
The tool loop inside each analyst is tested in test_loop.py.
"""

import re
import sqlite3
import threading
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from sluice.agents import indicators, roles
from sluice.agents.config import PricesConfig, load_config
from sluice.agents.events import LLMCalled, NodeFinished, NodeStarted
from sluice.agents.llm import LLMError
from sluice.agents.prefetch import prefetch_prices, select_news
from sluice.agents.state import (
    Gap,
    Inputs,
    Meta,
    Report,
    ToolUse,
    cited_refs,
    make_run_id,
    malformed_citations,
    merge_meta,
)
from sluice.fundamentals.store import FundamentalsStore
from sluice.prices.store import PriceStore
from tests.agents.fakes import (
    CLOSE,
    CONFIG,
    DAY,
    Analysts,
    analysts_graph,
    article,
    configured,
    fails,
    run_analysts,
)
from tests.fundamentals.statements import stock
from tests.prices.series import series, with_wicks

ANALYST_ROLES = ("fundamentals_analyst", "market_analyst", "news_analyst")


def go(graph, **kwargs):
    return run_analysts(graph, **kwargs)


def roles_used(state) -> set[tuple[str, bool]]:
    return {(call.role, call.cached) for call in state["usage"]}


# --- choosing news ---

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
    one = configured(tools=None, **{"prices.indicators": ("rsi_14", "bb_pctb_20")})
    two = configured(tools=None, **{"prices.indicators": ("bb_pctb_20", "rsi_14")})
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



# --- choosing indicators (docs/specs/10-configurable-components.md, task 11.4) ---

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


# Only DeepSeek in a pipeline config: it can be backtested (docs/specs/13).


@pytest.mark.parametrize("model", ["claude-opus-5-5", "openrouter:qwen/qwen4-max", "gpt-5"])
def test_a_pipeline_config_with_another_model_is_refused(model):
    with pytest.raises(ValueError, match="only name DeepSeek models"):
        configured(models={**CONFIG.models, "news_analyst": model})


# --- the analyst stage ---


def test_a_config_without_tools_is_refused(stocked, tmp_path):
    with pytest.raises(ValueError, match=re.escape("pipeline t1 has no [tools]")):
        analysts_graph(stocked, tmp_path, Analysts(), config=configured(tools=None))


def test_the_analysts_run_side_by_side_between_prefetch_and_done(stocked, tmp_path):
    graph = analysts_graph(stocked, tmp_path, Analysts())
    edges = {(e.source, e.target) for e in graph.get_graph().edges}
    for role in ANALYST_ROLES:
        assert ("prefetch", role) in edges and (role, "analysts_done") in edges

    state = go(graph)
    assert state["meta"].status == "ok"
    assert set(state["reports"]) == {"market", "news", "fundamentals"}
    assert state["inputs"].gaps == []


# --- what the reports may be cited for downstream ---


def _use(*refs: str) -> ToolUse:
    return ToolUse(role="news_analyst", step=1, tool="search_news", arguments={}, refs=list(refs))


def test_only_what_the_tools_returned_and_a_report_cites_may_be_cited_downstream():
    reports = {
        "news": Report(text="Demand [N1; N2]. A guess [N7]."),
        "market": Report(text="No price data was available.", no_data=True),
    }
    assert roles.citable_refs(reports, [_use("N1", "N2", "N3")]) == {"N1", "N2"}
    assert roles.citable_refs(reports, []) == set()


def test_the_reports_prompt_holds_each_report_and_says_which_are_absent():
    meta = Meta(
        run_id="r", ticker="NVDA", decision_time=CLOSE, mode="backtest",
        config_version="t1", config_digest="d", repeat=0,
    )  # fmt: skip
    reports = {"news": Report(text="Demand is strong [N1].")}
    prompt = roles.reports_prompt(meta, reports, absent=["fundamentals"])
    assert "## news report\nDemand is strong [N1]." in prompt
    assert "This run has no fundamentals analyst; that says nothing" in prompt
    assert "no fundamentals" not in roles.reports_prompt(meta, reports)


def test_gaps_become_notes_and_an_adhoc_ticker_outside_the_universe_is_marked():
    meta = Meta(
        run_id="r", ticker="TSLA", decision_time=CLOSE, mode="adhoc",
        config_version="t1", config_digest="d", repeat=0,
    )  # fmt: skip
    inputs = Inputs(gaps=[Gap(kind="news", reason="Finnhub not fetched: no key")])
    assert roles.decision_notes(meta, inputs) == [
        "Gap in news: Finnhub not fetched: no key.", roles.OUTSIDE_UNIVERSE,
    ]  # fmt: skip
    # the same ticker as a backtest is not marked: the note is about ad-hoc analysis
    backtest = meta.model_copy(update={"mode": "backtest"})
    assert roles.decision_notes(backtest, inputs) == ["Gap in news: Finnhub not fetched: no key."]


# --- cache, repeats, checkpoints ---


def test_a_finished_run_is_returned_without_new_calls(stocked, tmp_path):
    model = Analysts()
    first = go(analysts_graph(stocked, tmp_path, model))
    again = go(analysts_graph(stocked, tmp_path, model))

    assert len(model.requests) == 6  # each analyst: a tool call, then its report
    assert again == first


def test_without_checkpoints_a_rerun_is_served_by_the_cache(stocked, tmp_path):
    model = Analysts()
    first = go(analysts_graph(stocked, tmp_path, model, checkpoints=False))
    again = go(analysts_graph(stocked, tmp_path, model, checkpoints=False))

    assert len(model.requests) == 6
    assert all(call.cached for call in again["usage"])
    assert again["reports"] == first["reports"] and again["retrieved"] == first["retrieved"]


def test_another_repeat_is_another_run_with_new_calls(stocked, tmp_path):
    model = Analysts()
    graph = analysts_graph(stocked, tmp_path, model)
    first, second = go(graph, repeat=0), go(graph, repeat=1)

    assert len(model.requests) == 12
    assert (first["meta"].repeat, second["meta"].repeat) == (0, 1)
    assert first["meta"].run_id != second["meta"].run_id


def test_an_interrupted_run_asks_again_only_the_analyst_that_was_cut_off(stocked, tmp_path):
    model = Analysts(fundamentals_analyst=fails(RuntimeError("power cut"), times=1))
    with pytest.raises(RuntimeError, match="power cut"):
        go(analysts_graph(stocked, tmp_path, model))

    # an empty cache: only the checkpoint can spare the other two a second call
    state = go(analysts_graph(stocked, tmp_path, model, cache_name="fresh.db"))
    assert state["meta"].status == "ok"
    assert len(model.asked("news_analyst")) == len(model.asked("market_analyst")) == 2
    assert roles_used(state) == {(role, False) for role in ANALYST_ROLES}


def test_a_failed_run_starts_over_and_only_asks_what_failed(stocked, tmp_path):
    model = Analysts(fundamentals_analyst=fails(LLMError("HTTP 401"), times=1))
    failed = go(analysts_graph(stocked, tmp_path, model))
    assert failed["meta"].status == "failed"
    assert failed["meta"].failure == "fundamentals_analyst: HTTP 401"

    state = go(analysts_graph(stocked, tmp_path, model))
    assert state["meta"].status == "ok"
    assert len(model.asked("news_analyst")) == 2
    assert roles_used(state) == {
        ("fundamentals_analyst", False), ("market_analyst", True), ("news_analyst", True),
    }  # fmt: skip


def test_checkpoints_are_read_back_as_the_same_objects_without_warnings(stocked, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = go(analysts_graph(stocked, tmp_path, Analysts()))
        saver = SqliteSaver(sqlite3.connect(tmp_path / "checkpoints.db"))
        assert saver.get_tuple({"configurable": {"thread_id": first["meta"].run_id}}) is not None
        again = go(analysts_graph(stocked, tmp_path, Analysts()))
    assert isinstance(again["meta"], Meta)
    assert again == first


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
    quiet = go(analysts_graph(stocked, tmp_path / "a", Analysts()))
    graph = analysts_graph(stocked, tmp_path / "b", Analysts(), on_event=Listener())
    loud = go(graph)
    assert loud == quiet
    snapshot = graph.get_state({"configurable": {"thread_id": loud["meta"].run_id}})
    assert snapshot.values == quiet


def test_every_node_reports_its_start_and_finish_once(stocked, tmp_path):
    heard = Listener()
    go(analysts_graph(stocked, tmp_path, Analysts(), on_event=heard))
    nodes = heard.nodes()
    assert nodes[:2] == [("start", "prefetch"), ("finish", "prefetch")]
    for kind in ("start", "finish"):
        assert sorted(n for k, n in nodes if k == kind and n in ANALYST_ROLES) == list(
            ANALYST_ROLES
        )
    assert nodes[-2:] == [("start", "analysts_done"), ("finish", "analysts_done")]
    finished = {e.name: e for e in heard.seen if isinstance(e, NodeFinished)}
    assert "reports" in finished["news_analyst"].update
    assert not any(e.failed for e in finished.values())


def test_llm_calls_say_which_node_asked(stocked, tmp_path):
    heard = Listener()
    go(analysts_graph(stocked, tmp_path, Analysts(), on_event=heard))
    calls = sorted(e.node for e in heard.seen if isinstance(e, LLMCalled))
    assert calls == sorted(ANALYST_ROLES * 2)
    assert all(e.input_tokens == 100 and not e.cached for e in heard.seen if isinstance(e, LLMCalled))


def test_a_resumed_run_reports_only_what_it_still_runs(stocked, tmp_path):
    model = Analysts(fundamentals_analyst=fails(RuntimeError("power cut"), times=1))
    first = Listener()
    with pytest.raises(RuntimeError, match="power cut"):
        go(analysts_graph(stocked, tmp_path, model, on_event=first))
    failed = [e.name for e in first.seen if isinstance(e, NodeFinished) and e.failed]
    assert failed == ["fundamentals_analyst"]

    second = Listener()
    graph = analysts_graph(stocked, tmp_path, model, cache_name="fresh.db", on_event=second)
    assert go(graph)["meta"].status == "ok"
    assert second.nodes() == [
        ("start", "fundamentals_analyst"), ("finish", "fundamentals_analyst"),
        ("start", "analysts_done"), ("finish", "analysts_done"),
    ]  # fmt: skip


def test_a_listener_that_breaks_does_not_stop_the_run(stocked, tmp_path, caplog):
    def broken(event):
        raise ValueError("display fault")

    quiet = go(analysts_graph(stocked, tmp_path / "a", Analysts()))
    loud = go(analysts_graph(stocked, tmp_path / "b", Analysts(), on_event=broken))
    assert loud == quiet
    assert "event callback failed" in caplog.text


def test_without_a_listener_the_nodes_are_not_wrapped(stocked, tmp_path):
    graph = analysts_graph(stocked, tmp_path, Analysts())
    node = graph.builder.nodes["news_analyst"].runnable
    assert getattr(node, "func", None).__qualname__.startswith("analyst_nodes.")


# --- ad-hoc runs ---


def test_an_adhoc_run_collects_first_and_its_analysts_see_what_came_in(store, tmp_path):
    seen = []

    def collect_news(ticker, decision_time):
        seen.append(("news", ticker))
        store.add([article(1, CLOSE - timedelta(hours=1)), article(2, CLOSE + timedelta(hours=1))])
        return []

    def fetch_statements(ticker):
        seen.append(("statements", ticker))
        stock(FundamentalsStore(tmp_path / "statements"), ticker)

    graph = analysts_graph(
        store, tmp_path, Analysts(), with_statements=False,
        collect_news=collect_news, fetch_statements=fetch_statements,
    )  # fmt: skip
    state = go(graph, mode="adhoc")

    assert seen == [("news", "NVDA"), ("statements", "NVDA")]
    assert state["meta"].mode == "adhoc"
    assert state["inputs"].gaps == []
    found = {u.tool: u for u in state["retrieved"]}
    assert [item.title for item in found["search_news"].items] == ["Chipmaker headline 1"]
    assert not state["reports"]["fundamentals"].no_data


def test_a_backtest_never_collects_or_fetches(stocked, tmp_path):
    def forbidden(*args):
        raise AssertionError("a backtest must not reach out")

    graph = analysts_graph(
        stocked, tmp_path, Analysts(), with_statements=False,
        collect_news=forbidden, fetch_statements=forbidden,
    )  # fmt: skip
    state = go(graph)
    assert state["meta"].status == "ok"
    assert state["reports"]["fundamentals"].no_data


def test_stored_statements_are_not_fetched_again(stocked, tmp_path):
    fetched = []
    graph = analysts_graph(
        stocked, tmp_path, Analysts(),
        collect_news=lambda ticker, when: [], fetch_statements=fetched.append,
    )  # fmt: skip
    go(graph, mode="adhoc")
    assert fetched == []


def test_failed_collection_is_a_gap_and_the_run_goes_on_with_what_is_stored(stocked, tmp_path):
    graph = analysts_graph(
        stocked, tmp_path, Analysts(), with_statements=False,
        collect_news=lambda ticker, when: ["live collection failed: no items returned"],
        fetch_statements=lambda ticker: "rate or daily limit reached",
    )  # fmt: skip
    state = go(graph, mode="adhoc")

    assert state["meta"].status == "ok"
    assert state["reports"]["news"].text == "Seen [N1]."
    assert state["inputs"].gaps == [
        Gap(kind="news", reason="live collection failed: no items returned"),
        Gap(kind="fundamentals", reason="fetch failed: rate or daily limit reached"),
    ]


def test_each_source_that_could_not_be_collected_is_its_own_gap(stocked, tmp_path):
    asked = []

    def collect_news(ticker, decision_time):
        asked.append((ticker, decision_time))
        return ["live collection failed: no items returned", "Finnhub not fetched: no key"]

    graph = analysts_graph(stocked, tmp_path, Analysts(), collect_news=collect_news)
    state = go(graph, mode="adhoc")
    assert asked == [("NVDA", state["meta"].decision_time)]
    assert [gap.reason for gap in state["inputs"].gaps] == [
        "live collection failed: no items returned",
        "Finnhub not fetched: no key",
    ]
