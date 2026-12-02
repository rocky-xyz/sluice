import math
from datetime import UTC, date, datetime

import pytest

from sluice.agents.config import BandsConfig, DispersionConfig
from sluice.agents.scenarios import (
    InsufficientHistory,
    aggregate,
    anonymous_labels,
    as_percent,
    bands_from_closes,
    compute_bands,
    dispersion_level,
)
from sluice.market_calendar import close_of, nth_trading_day
from sluice.prices.store import Bar, PriceStore

START = date(2026, 3, 2)  # a Monday
DAYS = [nth_trading_day(START, n) for n in range(1, 27)]  # 26 sessions; the 26th is "later"

# Hand example: the 10-day log excess returns ending on sessions 10..24 (0-based). The first
# three are left out by a 12-return window, so they are made extreme to show it.
RETURNS = [0.50, -0.50, 0.50] + [x / 100 for x in (4, -3, 20, 0, 7, 1, -2, 6, 3, 5, -1, 2)]
# Sorted, the last twelve are -3 -2 -1 0 1 2 3 4 5 6 7 20 (in %): median 2.5. Absolute
# deviations sorted: .5 .5 1.5 1.5 2.5 2.5 3.5 3.5 4.5 4.5 5.5 17.5: median 3.0 (%).
SIGMA = 1.4826 * 0.03
CONFIG = BandsConfig(window_days=12, min_samples=10, k=0.5)


def _stock_logs() -> list[float]:
    """Log closes over sessions 0..24 with the returns above against a flat benchmark."""
    logs = [0.0] * 10
    for r in RETURNS:
        logs.append(logs[-10] + r)
    return logs


def _series(logs, days=DAYS):
    return [(day, 100 * math.exp(x)) for day, x in zip(days, logs, strict=False)]


FLAT = [(day, 400.0) for day in DAYS[:25]]


def test_the_bands_match_the_hand_example():
    bands = bands_from_closes(_series(_stock_logs()), FLAT, CONFIG)
    assert bands.samples == 12
    assert bands.sigma == pytest.approx(SIGMA)
    assert bands.upper == pytest.approx(0.5 * SIGMA) and bands.lower == -bands.upper
    assert bands.through == DAYS[24]


def test_the_benchmark_return_is_taken_off():
    # The benchmark rising 1% a session makes every 10-day excess return 10 points lower,
    # which moves the median but not the spread around it.
    rising = [(day, 400 * math.exp(0.01 * i)) for i, day in enumerate(DAYS[:25])]
    stock = [(day, close * math.exp(0.01 * i)) for i, (day, close) in
             enumerate(_series(_stock_logs()))]  # fmt: skip
    assert bands_from_closes(stock, rising, CONFIG).sigma == pytest.approx(SIGMA)


def test_too_few_returns_stop_before_any_model():
    # 25 closes give 15 ten-day returns, fewer than the window of 20 asks for.
    with pytest.raises(InsufficientHistory, match="15 ten-day returns.*16 needed"):
        bands_from_closes(_series(_stock_logs()), FLAT, BandsConfig(
            window_days=20, min_samples=16, k=0.5))  # fmt: skip


def test_a_day_one_series_lacks_is_skipped():
    stock = _series(_stock_logs())
    gap = DAYS[20]
    bench = [(day, close) for day, close in FLAT if day != gap]
    without = [(day, close) for day, close in stock if day != gap]
    assert bands_from_closes(stock, bench, CONFIG) == bands_from_closes(without, bench, CONFIG)
    assert bands_from_closes(stock, bench, CONFIG).samples == 12  # 24 joined days, 14 returns


def _bar(day, close):
    return Bar(day=day, open=close, close=close, raw_close=close, volume=1.0)


def test_compute_bands_reads_only_sessions_closed_by_the_decision(tmp_path):
    later = DAYS[25]
    with PriceStore(tmp_path / "prices.db") as prices:
        stock = [_bar(day, close) for day, close in _series(_stock_logs())]
        prices.replace("NVDA", [*stock, _bar(later, 1e6)])  # a close after the decision
        prices.replace("SPY", [_bar(day, close) for day, close in FLAT] + [_bar(later, 1.0)])
        # Half an hour before session 25 closes: session 24 is the last closed one.
        decision = datetime.fromtimestamp(close_of(later).timestamp() - 1800, UTC)
        bands = compute_bands("NVDA", decision, prices, CONFIG, "SPY")
    assert bands.through == DAYS[24]
    assert bands.sigma == pytest.approx(SIGMA)


def test_percent_is_the_excess_over_the_benchmark():
    assert as_percent(math.log(1.02)) == pytest.approx(2.0)
    assert as_percent(-math.log(1.02)) == pytest.approx(-100 * (1 - 1 / 1.02))


DISPERSION = DispersionConfig(low=0.15, high=0.30)


def test_three_members_pool_to_the_hand_example():
    members = {
        "a": {"up": 0.5, "base": 0.3, "down": 0.2},
        "b": {"up": 0.2, "base": 0.5, "down": 0.3},
        "c": {"up": 0.3, "base": 0.3, "down": 0.4},
    }
    pooled = aggregate(members, DISPERSION)
    # Medians .3 .3 .3 sum to .9: renormalised, a third each.
    assert pooled.probabilities == pytest.approx({"up": 1 / 3, "base": 1 / 3, "down": 1 / 3})
    # a-b: (.3+.2+.1)/2 = .3; a-c: (.2+0+.2)/2 = .2; b-c: (.1+.2+.1)/2 = .2; mean .2333.
    assert pooled.dispersion == pytest.approx(0.7 / 3)
    assert pooled.level == "medium"
    assert pooled.tilts == pytest.approx({"a": 0.3, "b": -0.1, "c": -0.1})


def test_two_members_take_the_middle_mean_after_each_is_normalised():
    members = {
        "x": {"up": 1.2, "base": 0.6, "down": 0.2},  # sums to 2: .6 .3 .1 once normalised
        "y": {"up": 0.2, "base": 0.4, "down": 0.4},
    }
    pooled = aggregate(members, DISPERSION)
    assert pooled.probabilities == pytest.approx({"up": 0.4, "base": 0.35, "down": 0.25})
    assert pooled.dispersion == pytest.approx((0.4 + 0.1 + 0.3) / 2)
    assert pooled.level == "high"
    assert pooled.tilts == pytest.approx({"x": 0.5, "y": -0.2})


def test_members_that_agree_have_no_dispersion():
    same = {"up": 0.3, "base": 0.4, "down": 0.3}
    pooled = aggregate({"a": same, "b": same, "c": same}, DISPERSION)
    assert pooled.dispersion == 0 and pooled.level == "low"
    assert pooled.probabilities == pytest.approx(same)


def test_a_dispersion_on_a_threshold_is_medium():
    assert dispersion_level(0.15, DISPERSION) == "medium"
    assert dispersion_level(0.30, DISPERSION) == "medium"
    assert dispersion_level(0.1499, DISPERSION) == "low"
    assert dispersion_level(0.3001, DISPERSION) == "high"


def test_pooling_one_member_is_refused():
    with pytest.raises(ValueError, match="at least two"):
        aggregate({"a": {"up": 0.3, "base": 0.4, "down": 0.3}}, DISPERSION)


MEMBERS = ("gemini", "qwen", "deepseek")


def test_the_labels_are_fixed_by_the_run_id():
    run = "NVDA_20261202T1430Z_council-v1-abcd1234_r0"
    labels = anonymous_labels(run, MEMBERS)
    assert labels == anonymous_labels(run, tuple(reversed(MEMBERS)))  # not by listing order
    assert list(labels) == ["A", "B", "C"] and sorted(labels.values()) == sorted(MEMBERS)


def test_other_runs_get_other_orders():
    orders = {
        tuple(anonymous_labels(f"NVDA_2026120{d}T1430Z_council-v1-abcd1234_r0", MEMBERS).values())
        for d in range(1, 10)
    }
    assert len(orders) > 1


def test_too_short_a_history_says_how_many_days_there_are():
    eight = _series(_stock_logs())[:8]
    with pytest.raises(InsufficientHistory) as raised:
        bands_from_closes(eight, FLAT, CONFIG)
    assert f"8 trading days of prices since {eight[0][0]}" in str(raised.value)
    assert "about a year of trading" in str(raised.value)


def test_no_prices_at_all_say_so():
    with pytest.raises(InsufficientHistory, match=r"0 ten-day returns .*\(no prices\)"):
        bands_from_closes([], FLAT, CONFIG)
