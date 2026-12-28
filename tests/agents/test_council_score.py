"""Scoring archived council runs (docs/specs/18): every number checked by hand."""

import json
import math
import statistics
from datetime import UTC, date, datetime, timedelta

import pytest

from sluice.agents import council_score as cs
from sluice.market_calendar import close_of
from sluice.prices.store import Bar, PriceStore
from tests.prices.series import trading_days

# Monday 2026-11-02 after the close (16:00 Eastern is 21:00 UTC after the clocks went back).
DECIDED = datetime(2026, 11, 2, 21, 30, tzinfo=UTC)
ENTRY, EXIT = date(2026, 11, 3), date(2026, 11, 16)  # 3 Nov counts as day 1, Veterans Day trades
AFTER = close_of(EXIT) + timedelta(minutes=1)
STEP = 0.01  # the stock's daily log excess return alternates +STEP, -STEP before the decision


def bar(day: date, open_: float, close: float) -> Bar:
    return Bar(day=day, open=open_, close=close, raw_close=close, volume=1)


@pytest.fixture
def prices(tmp_path):
    """SPY flat at 100 before the decision; NVDA zigzags by ±1% a day; then the window."""
    before = trading_days(date(2026, 11, 2), cs.VOL_DAYS + 1)
    window = [d for d in trading_days(EXIT, 30) if d >= ENTRY]
    stock = [bar(d, 100, 100 * math.exp(STEP * (i % 2))) for i, d in enumerate(before)]
    bench = [bar(d, 100, 100) for d in before]
    for d in window:
        stock.append(bar(d, 100 if d == ENTRY else 105, 110 if d == EXIT else 105))
        bench.append(bar(d, 200 if d == ENTRY else 201, 202 if d == EXIT else 201))
    with PriceStore(tmp_path / "prices.db") as store:
        store.replace("NVDA", stock)
        store.replace("SPY", bench)
        yield store


def row(**changes) -> dict:
    """An archive line as `council_archive.record` writes it."""
    line = {
        "run_id": "NVDA_x_r0",
        "ticker": "NVDA",
        "decision_time": DECIDED.isoformat(),
        "council_version": "v1",
        "council_digest": "d5467f7c",
        "pipeline_version": "v3",
        "bands": {"sigma": 0.1, "lower": -0.05, "upper": 0.05, "through": "2026-11-02"},
        "members": {
            "gemini": {"model": "g", "up": 0.5, "base": 0.3, "down": 0.2},
            "qwen": {"model": "q", "up": 0.2, "base": 0.3, "down": 0.5},
        },
        "aggregate": {"up": 0.4, "base": 0.3, "down": 0.3, "dispersion": 0.2, "level": "medium"},
        "chair": {"model": "c", "rating": "overweight", "confidence": 0.5},
        "cost_usd": 0.15,
        "origin": "scheduled",
    }
    return line | changes


def run(**changes) -> cs.Run:
    return cs._run(row(**changes))


# --- the outcome ---


def test_the_window_starts_at_the_next_open_and_ends_at_the_tenth_close():
    assert cs.window(DECIDED) == (ENTRY, EXIT)


def test_the_outcome_is_the_log_excess_return_from_open_to_close(prices):
    result = cs.outcome(run(), prices, AFTER)
    by_hand = math.log(110 / 100) - math.log(202 / 200)  # 0.0853598...
    assert result.y == pytest.approx(by_hand, abs=1e-12)
    assert (result.entry, result.exit, result.scenario) == (ENTRY, EXIT, "up")


@pytest.mark.parametrize("y, scenario", [
    (0.0501, "up"), (0.05, "base"), (0.0, "base"), (-0.05, "base"), (-0.0501, "down"),
])  # fmt: skip
def test_a_bound_itself_is_still_base(y, scenario):
    assert cs.scenario_of(y, -0.05, 0.05) == scenario


def test_an_open_window_is_pending_until_its_close(prices):
    result = cs.outcome(run(), prices, close_of(EXIT) - timedelta(seconds=1))
    assert isinstance(result, cs.Pending)
    assert result.ready == close_of(EXIT) == datetime(2026, 11, 16, 21, 0, tzinfo=UTC)


def test_a_closed_window_without_its_prices_is_pending_with_the_reason(prices):
    bars = prices.history("NVDA", EXIT, 1000)
    prices.replace("NVDA", [b for b in bars if b.day != EXIT])
    result = cs.outcome(run(), prices, AFTER)
    assert isinstance(result, cs.Pending)
    assert (result.ready, result.reason) == (None, "no NVDA price for 2026-11-16")


# --- scores ---


def test_rps_by_hand():
    p = {"down": 0.2, "base": 0.3, "up": 0.5}
    assert cs.rps(p, "up") == pytest.approx((0.2**2 + 0.5**2) / 2)  # 0.145
    assert cs.rps(p, "base") == pytest.approx((0.2**2 + 0.5**2) / 2)
    assert cs.rps(p, "down") == pytest.approx((0.8**2 + 0.5**2) / 2)  # 0.445


def test_a_sure_forecast_scores_near_0_when_right_and_near_1_when_wrong():
    sure = cs.floored({"down": 1.0, "base": 0.0, "up": 0.0})
    assert sure == pytest.approx({"down": 1 / 1.04, "base": 0.02 / 1.04, "up": 0.02 / 1.04})
    assert cs.rps(sure, "down") < 0.001
    assert cs.rps(sure, "up") > 0.94


def test_the_log_score_is_minus_the_log_of_what_happened():
    assert cs.log_score({"down": 0.2, "base": 0.3, "up": 0.5}, "up") == pytest.approx(math.log(2))


def test_floored_probabilities_that_need_no_floor_are_unchanged():
    p = {"down": 0.3, "base": 0.3, "up": 0.4}
    assert cs.floored(p) == pytest.approx(p)


def test_the_volatility_baseline_is_normal_with_the_recent_spread(prices):
    p = cs.volatility_baseline(run(), prices)
    # 20 daily excess returns alternating +1%, -1%: mean 0, sample sd 0.01·√(20/19)
    spread = STEP * math.sqrt(20 / 19) * math.sqrt(10)
    normal = statistics.NormalDist(0, spread)
    assert p["down"] == pytest.approx(normal.cdf(-0.05))
    assert p["up"] == pytest.approx(1 - normal.cdf(0.05))
    assert sum(p.values()) == pytest.approx(1)


def test_without_twenty_days_there_is_no_volatility_baseline(prices):
    early = run(decision_time=datetime(2026, 10, 1, 21, 0, tzinfo=UTC).isoformat())
    assert cs.volatility_baseline(early, prices) is None


def test_a_run_is_scored_for_every_forecaster(prices):
    result = cs.outcome(run(), prices, AFTER)
    scored = cs.score_run(run(), result, cs.volatility_baseline(run(), prices))
    assert list(scored.forecasts) == [
        cs.POOLED, "member:gemini", "member:qwen", cs.VOLATILITY, cs.UNIFORM,
    ]  # fmt: skip
    assert scored.rps[cs.POOLED] == pytest.approx((0.3**2 + 0.6**2) / 2)  # up happened
    assert scored.rps[cs.UNIFORM] == pytest.approx(((1 / 3) ** 2 + (2 / 3) ** 2) / 2)


# --- resampling whole days ---

D1, D2 = date(2026, 11, 2), date(2026, 11, 9)


def test_a_day_s_values_always_come_or_go_together():
    means = cs.bootstrap_means({D1: [1.0, 1.0], D2: [-1.0]}, draws=500, seed=0)
    # two D1s, two D2s, or one of each: no other mean is possible when days stay whole
    assert {round(m, 9) for m in means} <= {1.0, -1.0, round(1 / 3, 9)}
    assert len({round(m, 9) for m in means}) == 3


def test_the_same_archive_gives_the_same_interval():
    by_day = {D1: [0.1, 0.3], D2: [-0.2], date(2026, 11, 16): [0.05]}
    first, again = cs.block_bootstrap(by_day), cs.block_bootstrap(by_day)
    assert first == again
    assert first.mean == pytest.approx((0.1 + 0.3 - 0.2 + 0.05) / 4)
    assert (first.runs, first.days) == (4, 3)
    assert first.low <= first.mean <= first.high


def test_the_quantile_interpolates_between_ranks():
    assert cs._quantile([0.0, 1.0, 2.0, 3.0, 4.0], 0.05) == pytest.approx(0.2)
    assert cs._quantile([0.0, 1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.8)


def test_no_days_give_no_interval():
    assert cs.block_bootstrap({}) is None


# --- the chair ---


def test_the_chair_hits_when_the_direction_was_right_and_hold_is_not_counted(prices):
    result = cs.outcome(run(), prices, AFTER)  # y > 0
    scored = [
        cs.score_run(run(chair={"rating": r}), result, None) for r in ("overweight", "sell", "hold")
    ]
    record = cs.chair_record(scored)
    assert (record.hits, record.called) == (1, 2)
    assert record.mean_y["sell"] == (pytest.approx(result.y), 1)


# --- the archive and every run ---


def test_unreadable_lines_and_other_versions_are_skipped_and_counted(tmp_path, prices):
    path = tmp_path / "archive.jsonl"
    lines = [
        json.dumps(row()),
        json.dumps(row(run_id="other", council_digest="ffffffff")),
        "{not json",
        json.dumps({k: v for k, v in row().items() if k != "bands"}),
        "",
        json.dumps(row(run_id="late", decision_time="2026-12-10T21:30:00+00:00")),
    ]
    path.write_text("\n".join(lines) + "\n")
    runs, malformed = cs.read_archive(path)
    assert ([r.run_id for r in runs], malformed) == (["NVDA_x_r0", "other", "late"], 2)

    scores = cs.score(runs, prices, AFTER, "v1", "d5467f7c")
    assert [s.run.run_id for s in scores.scored] == ["NVDA_x_r0"]
    assert [p.run.run_id for p in scores.pending] == ["late"]
    assert scores.other_versions == 1


def test_a_line_without_an_origin_is_on_demand_and_an_unknown_one_unreadable(tmp_path):
    path = tmp_path / "archive.jsonl"
    old = {k: v for k, v in row(run_id="old").items() if k != "origin"}
    lines = [old, row(run_id="new"), row(run_id="odd", origin="adhoc")]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    before = path.read_bytes()
    runs, malformed = cs.read_archive(path)
    assert [(r.run_id, r.origin) for r in runs] == [("old", "on_demand"), ("new", "scheduled")]
    assert malformed == 1 and path.read_bytes() == before


def test_each_origin_is_scored_as_if_the_archive_held_no_other(prices):
    later = (DECIDED + timedelta(minutes=5)).isoformat()
    scheduled = [run(run_id="s1"), run(run_id="s2", decision_time=later)]
    # on demand: other forecasts and another decision day, still pending or closed
    wrong = {"up": 0.02, "base": 0.08, "down": 0.9}
    demanded = [
        run(run_id="d1", origin="on_demand", aggregate=wrong, chair={"rating": "sell"}),
        run(run_id="d2", origin="on_demand", decision_time="2026-12-10T21:30:00+00:00"),
        run(run_id="d3", origin="on_demand", council_digest="ffffffff"),
    ]
    mixed = [demanded[0], scheduled[0], demanded[1], scheduled[1], demanded[2]]
    both = cs.score_by_origin(mixed, prices, AFTER, "v1", "d5467f7c")
    for origin, alone in (("scheduled", scheduled), ("on_demand", demanded)):
        expected = cs.score(alone, prices, AFTER, "v1", "d5467f7c")
        assert both[origin] == expected
        for name in expected.forecasters():
            assert both[origin].edge(name) == expected.edge(name)
        assert both[origin].chair() == expected.chair()
    assert both["scheduled"].mean(cs.POOLED) != both["on_demand"].mean(cs.POOLED)


def test_a_missing_archive_has_nothing_to_score(tmp_path):
    assert cs.read_archive(tmp_path / "none.jsonl") == ([], 0)


def test_the_edge_over_the_volatility_baseline_is_per_run_and_grouped_by_day(prices):
    result = cs.outcome(run(), prices, AFTER)
    volatility = cs.volatility_baseline(run(), prices)
    scores = cs.Scores(scored=[
        cs.score_run(run(run_id=f"r{i}"), result, volatility) for i in range(2)
    ])  # fmt: skip
    edge = scores.edge(cs.POOLED)
    by_hand = cs.rps(cs.floored(volatility), "up") - (0.3**2 + 0.6**2) / 2
    assert edge.mean == pytest.approx(by_hand)
    assert (edge.runs, edge.days) == (2, 1)
    assert scores.mean(cs.POOLED) == (pytest.approx((0.3**2 + 0.6**2) / 2), 2)
    assert scores.edge(cs.VOLATILITY).mean == 0
