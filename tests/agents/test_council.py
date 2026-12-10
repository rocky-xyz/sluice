"""The council graph (docs/specs/13-multi-model.md, task 14.6), on fake models only."""

import json
import threading
from datetime import timedelta

import pytest

from sluice.agents.cache import CallCache
from sluice.agents.config import (
    BandsConfig,
    ChairConfig,
    CouncilConfig,
    CouncilPrompts,
    DispersionConfig,
    council_run_id,
)
from sluice.agents.council import (
    CouncilDeps,
    build_council_graph,
    run_council,
    scenarios_text,
)
from sluice.agents.council_state import COUNCIL_STATE_MODELS, dump_council_state
from sluice.agents.events import NodeStarted
from sluice.agents.graph import Deps, open_checkpointer
from sluice.agents.llm import CachedLLM, LLMError, LLMRequest, LLMResponse
from sluice.agents.scenarios import anonymous_labels
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore
from tests.agents.fakes import CLOSE, CONFIG, DAY, Analysts, article, fails, finds_nothing
from tests.fundamentals.statements import stock
from tests.prices.series import series

MEMBERS = {
    "gemini": "openrouter:google/gemini-4-argon",
    "qwen": "openrouter:qwen/qwen4-max",
    "deepseek": "deepseek-v4-pro",
}
CHAIR_MODEL = "claude-opus-5-5"
COUNCIL = CouncilConfig(
    version="c1",
    digest="cafe0123",
    pipeline=CONFIG.version,
    temperature=0.0,
    retries=2,
    bands=BandsConfig(window_days=250, min_samples=200, k=0.43),
    members=MEMBERS,
    chair=ChairConfig(model=CHAIR_MODEL, effort="high"),
    dispersion=DispersionConfig(low=0.15, high=0.30),
    prompts=CouncilPrompts(member="You weigh three scenarios.", chair="You chair the panel."),
)
MEMBER_OF_MODEL = {model: name for name, model in MEMBERS.items()}


def view(up=0.3, base=0.4, down=0.3, refs=("N1",), summary="A view.") -> str:
    def part(p):
        return {
            "probability": p,
            "drivers": [{"claim": "Demand is strong.", "refs": list(refs)}],
            "invalidation": "Orders slow down.",
        }

    return json.dumps({"up": part(up), "base": part(base), "down": part(down), "summary": summary})


def chair_answer(*refs: str, rating: str = "overweight") -> str:
    return json.dumps(
        {
            "rating": rating,
            "confidence": 0.55,
            "evidence": [
                {"claim": "Demand is strong.", "direction": "bullish", "refs": list(refs)}
            ],
            "rationale": "The panel leans up.",
            "consensus": "Demand is strong.",
            "disagreements": "How long it lasts.",
            "watch": ["Next month's orders"],
        }
    )


GOOD = {
    "gemini": view(0.5, 0.3, 0.2, summary="SUMMARY-ONE"),
    "qwen": view(0.3, 0.4, 0.3, summary="SUMMARY-TWO"),
    "deepseek": view(0.2, 0.5, 0.3, summary="SUMMARY-THREE"),
}


class Panel(Analysts):
    """The analysts as in `fakes.Analysts`; members and the chair by model.

    A member's or the chair's queue answers in turn and repeats its last answer;
    an exception is raised.
    """

    def __init__(self, members=None, chair=None, **analysts):
        super().__init__(**analysts)
        members = {**{m: [a] for m, a in GOOD.items()}, **(members or {})}
        self.answers = {name: list(queue) for name, queue in members.items()}
        self.answers["chair"] = list(chair or [chair_answer("N1")])

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.model == CHAIR_MODEL:
            role = "chair"
        elif request.model in MEMBER_OF_MODEL:
            role = MEMBER_OF_MODEL[request.model]
        else:
            return super().complete(request)
        self.requests.append((role, request))
        queue = self.answers[role]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return LLMResponse(text=answer, input_tokens=100, output_tokens=20)


@pytest.fixture
def stocked(tmp_path):
    store = NewsStore(tmp_path / "news.db")
    store.add([article(1, CLOSE - timedelta(days=2)), article(2, CLOSE - timedelta(seconds=1))])
    return store


def council(
    store,
    tmp_path,
    model,
    days=260,
    cache="llm.db",
    checkpoints="checkpoints.db",
    config=CONFIG,
    **extra,
):
    prices = PriceStore(tmp_path / "prices.db")
    if prices.latest("NVDA") is None:
        prices.replace("NVDA", series(DAY, days, drift=0.002))
        prices.replace("SPY", series(DAY, 260, drift=0.001))
    statements = FundamentalsStore(tmp_path / "statements")
    stock(statements, "NVDA")
    llm = CachedLLM(CallCache(tmp_path / cache), model, sleep=lambda _: None)
    saver = open_checkpointer(tmp_path / checkpoints, COUNCIL_STATE_MODELS) if checkpoints else None
    deps = CouncilDeps(Deps(store, prices, statements, llm, config, **extra), COUNCIL)
    return build_council_graph(deps, saver)


def go(graph):
    return run_council(graph, COUNCIL, "NVDA", CLOSE)


def run_id() -> str:
    return council_run_id("NVDA", CLOSE, COUNCIL)


# --- the whole run ---


def test_the_graph_runs_bands_first_and_the_chair_last(stocked, tmp_path):
    graph = council(stocked, tmp_path, Panel())
    nodes = [n for n in graph.get_graph().nodes if not n.startswith("__")]
    assert nodes == [
        "bands",
        "prefetch",
        "analysts_done",
        "member_gemini",
        "member_qwen",
        "member_deepseek",
        "aggregate",
        "chair",
        "market_analyst",
        "news_analyst",
        "fundamentals_analyst",
    ]


def test_a_run_pools_the_members_and_the_chair_rates(stocked, tmp_path):
    state = go(council(stocked, tmp_path, Panel()))

    assert state["meta"].status == "ok"
    assert state["meta"].mode == "adhoc"
    assert state["meta"].run_id == run_id()
    assert state["meta"].config_version == "council-c1"
    assert set(state["views"]) == set(MEMBERS)
    # by hand: medians up .3, base .4, down .3 -> sum 1; pairwise TV .2, .3, .1 -> mean .2
    pooled = state["aggregate"]
    assert pooled.probabilities == pytest.approx({"up": 0.3, "base": 0.4, "down": 0.3})
    assert pooled.dispersion == pytest.approx(0.2)
    assert pooled.level == "medium"
    assert pooled.tilts == pytest.approx({"gemini": 0.3, "qwen": 0.0, "deepseek": -0.1})
    assert state["labels"] == anonymous_labels(run_id(), list(MEMBERS))
    assert state["chair"].rating == "overweight"
    assert state["chair"].watch == ["Next month's orders"]
    assert sorted(call.role for call in state["usage"]) == sorted(
        [
            "chair",
            *["fundamentals_analyst", "market_analyst", "news_analyst"] * 2,  # a tool, a report
            "member_deepseek",
            "member_gemini",
            "member_qwen",
        ]
    )


def test_the_members_see_the_reports_and_the_bands_but_not_each_other(stocked, tmp_path):
    model = Panel()
    state = go(council(stocked, tmp_path, model))

    bands = scenarios_text(state["bands"])
    for member, model_name in MEMBERS.items():
        [request] = model.asked(member)
        assert request.model == model_name
        assert request.temperature == COUNCIL.temperature
        assert request.json_mode
        prompt = request.messages[1].content
        assert bands in prompt
        assert "## news report\nSeen [N1]." in prompt  # the news analyst's report
        for other in GOOD.values():
            assert json.loads(other)["summary"] not in prompt


def test_the_chair_sees_labels_and_never_a_member_or_model_name(stocked, tmp_path):
    model = Panel()
    state = go(council(stocked, tmp_path, model))

    [request] = model.asked("chair")
    assert request.model == CHAIR_MODEL
    assert request.effort == "high"
    prompt = request.messages[1].content
    for name, model_name in MEMBERS.items():
        assert name not in prompt.lower()
        assert model_name not in prompt
    order = [prompt.index(f"### Member {label}") for label in "ABC"]
    assert order == sorted(order)
    for label, member in state["labels"].items():
        section = prompt.split(f"### Member {label}")[1].split("###")[0]
        assert json.loads(GOOD[member])["summary"] in section
    assert "Median probabilities, renormalised: up 0.30, base 0.40, down 0.30" in prompt
    assert "0.20, medium" in prompt


def test_the_chair_notes_coverage_gaps(stocked, tmp_path):
    graph = council(stocked, tmp_path, Panel(), collect_news=lambda ticker, when: ["live collection failed: no items returned"])
    state = go(graph)
    assert "Gap in news: live collection failed: no items returned." in state["chair"].notes


def test_a_rerun_is_all_cached_and_saves_the_same_state(stocked, tmp_path):
    first = go(council(stocked, tmp_path, Panel()))
    model = Panel()
    again = go(council(stocked, tmp_path, model, checkpoints="fresh.db"))

    assert all(call.cached for call in again["usage"])
    assert model.requests == []
    assert _uncached(again) == _uncached(first)


def _uncached(state) -> str:
    """The saved state as text, but for each call's `cached` flag, which a rerun flips."""
    saved = dump_council_state(state)
    saved["usage"] = [{k: v for k, v in call.items() if k != "cached"} for call in saved["usage"]]
    return json.dumps(saved)


def test_a_finished_run_is_returned_from_its_checkpoint(stocked, tmp_path):
    first = go(council(stocked, tmp_path, Panel()))
    model = Panel()
    again = go(council(stocked, tmp_path, model))
    assert model.requests == []
    assert dump_council_state(again) == dump_council_state(first)


# --- stopping early ---


def test_too_short_a_history_stops_before_fetching_or_asking(stocked, tmp_path):
    collected = []
    model = Panel()
    graph = council(
        stocked, tmp_path, model, days=150, collect_news=lambda ticker, when: collected.append(ticker) or []
    )
    state = go(graph)

    assert state["meta"].status == "failed"
    assert state["meta"].failure.startswith("bands: ")
    assert "200 needed" in state["meta"].failure
    assert model.requests == []
    assert collected == []
    assert "inputs" not in state


def test_no_data_in_any_report_stops_before_the_members(stocked, tmp_path):
    nothing = dict.fromkeys(Panel.TOOL, finds_nothing)
    model = Panel(**nothing)
    state = go(council(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert state["meta"].failure == "members: no report has any data"
    assert not any(role in MEMBERS or role == "chair" for role, _ in model.requests)


def test_a_failed_analyst_stops_before_the_members(stocked, tmp_path):
    model = Panel(news_analyst=fails(LLMError("down", retryable=False)))
    state = go(council(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert state["meta"].failure.startswith("news_analyst: ")
    assert not any(role in MEMBERS or role == "chair" for role, _ in model.requests)


# --- members' answers ---


def _broken(**changes) -> str:
    answer = json.loads(view())
    for path, value in changes.items():
        *parents, last = path.split(".")
        node = answer
        for part in parents:
            node = node[int(part)] if part.isdigit() else node[part]
        if value is None:
            del node[last]
        else:
            node[last] = value
    return json.dumps(answer)


BROKEN = {
    "below the floor": _broken(**{"up.probability": 0.01, "base.probability": 0.69}),
    "above the ceiling": _broken(
        **{"up.probability": 0.97, "base.probability": 0.02, "down.probability": 0.01}
    ),
    "not adding up": _broken(**{"up.probability": 0.35}),
    "a scenario missing": _broken(down=None),
    "no driver": _broken(**{"base.drivers": []}),
    "a driver without refs": _broken(**{"base.drivers": [{"claim": "Up.", "refs": []}]}),
    "an id not in the reports": _broken(**{"up.drivers": [{"claim": "Up.", "refs": ["N3"]}]}),
    "no invalidation": _broken(**{"down.invalidation": ""}),
    "not json": "I think it goes up.",
}


@pytest.mark.parametrize("answer", list(BROKEN.values()), ids=list(BROKEN))
def test_a_member_that_keeps_answering_badly_fails_the_run(stocked, tmp_path, answer):
    model = Panel(members={"qwen": [answer]})
    state = go(council(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert state["meta"].failure.startswith("member qwen (openrouter:qwen/qwen4-max): ")
    assert len(model.asked("qwen")) == 1 + COUNCIL.retries
    assert model.asked("chair") == []
    assert "chair" not in state or state["chair"] is None
    assert [c.role for c in state["usage"]].count("member_qwen") == 1 + COUNCIL.retries


def test_a_member_asked_again_after_a_bad_answer_can_still_pass(stocked, tmp_path):
    model = Panel(members={"gemini": [BROKEN["not adding up"], GOOD["gemini"]]})
    state = go(council(stocked, tmp_path, model))

    assert state["meta"].status == "ok"
    assert len(model.asked("gemini")) == 2
    assert state["views"]["gemini"].summary == "SUMMARY-ONE"


def test_a_slightly_off_sum_is_kept_as_answered_and_normalised_when_pooled(stocked, tmp_path):
    model = Panel(members={"gemini": [view(0.505, 0.3, 0.2)]})  # adds up to 1.005
    state = go(council(stocked, tmp_path, model))

    assert state["views"]["gemini"].up.probability == 0.505
    assert sum(state["aggregate"].probabilities.values()) == pytest.approx(1)
    assert state["aggregate"].tilts["gemini"] == pytest.approx((0.505 - 0.2) / 1.005)


# --- the chair ---


def test_a_chair_citing_an_unknown_id_is_asked_again_then_fails(stocked, tmp_path):
    model = Panel(chair=[chair_answer("N3")])
    state = go(council(stocked, tmp_path, model))

    assert state["meta"].status == "failed"
    assert state["meta"].failure.startswith(f"chair ({CHAIR_MODEL}): ")
    assert len(model.asked("chair")) == 1 + COUNCIL.retries


def test_after_the_chair_fails_a_rerun_asks_only_the_chair(stocked, tmp_path):
    down = LLMError("HTTP 529: overloaded", retryable=True)
    failed = go(council(stocked, tmp_path, Panel(chair=[down])))
    assert failed["meta"].status == "failed"

    model = Panel()
    state = go(council(stocked, tmp_path, model))
    assert state["meta"].status == "ok"
    assert [role for role, _ in model.requests] == ["chair"]
    fresh = [call.role for call in state["usage"] if not call.cached]
    assert fresh == ["chair"]


def test_the_council_must_run_the_pipeline_it_names(stocked, tmp_path):
    other = CONFIG.model_copy(update={"version": "t2"})
    with pytest.raises(ValueError, match="runs pipeline t1, not t2"):
        council(stocked, tmp_path, Panel(), config=other)


def test_a_listener_hears_every_council_step(stocked, tmp_path):
    heard, lock = [], threading.Lock()

    def listen(event):
        if isinstance(event, NodeStarted):
            with lock:
                heard.append(event.name)

    state = go(council(stocked, tmp_path, Panel(), on_event=listen))
    assert state["meta"].status == "ok"
    assert heard[:2] == ["bands", "prefetch"]
    assert heard[-2:] == ["aggregate", "chair"]
    assert {f"member_{m}" for m in MEMBERS} <= set(heard)
