"""The champion's graph and final states, frozen before task 14.5 moved its parts out.

`build_graph`'s prefetch and analyst nodes became shared with the council graph
(docs/specs/13-multi-model.md). These cases pin what the pipeline did before
that: the compiled graph's nodes and edges, and each final state as saved, key
order included. Set SLUICE_WRITE_GOLDEN=1 to write the file again; it was
written once from the code before the change and should not need it.
"""

import json
import os
import threading
from datetime import timedelta
from pathlib import Path

import pytest

from sluice.agents.state import dump_state
from sluice.news.store import NewsStore
from tests.agents.test_loop import TOOLED, Agents, manager_asking, news_answering
from tests.agents.test_pipeline import (
    CLOSE,
    FakeModel,
    article,
    configured,
    debating,
    go,
    pipeline,
)

GOLDEN = Path(__file__).parent / "data" / "champion_golden.json"


def _news(path: Path) -> NewsStore:
    store = NewsStore(path)
    store.add(
        [
            article(1, CLOSE - timedelta(days=2)),
            article(2, CLOSE - timedelta(seconds=1)),
            article(3, CLOSE),
            article(4, CLOSE + timedelta(hours=1)),
        ]
    )
    return store


def _prefetch_with_debate(tmp_path, **extra):
    config = debating(1)
    return pipeline(_news(tmp_path / "news.db"), tmp_path, FakeModel(), config=config, **extra), {}


def _tools_with_followup(tmp_path, **extra):
    model = Agents(
        research_manager=manager_asking(("news", "Is the latest story confirmed?")),
        news_analyst=news_answering,
    )
    graph = pipeline(_news(tmp_path / "news.db"), tmp_path, model, config=TOOLED, **extra)
    return graph, {"config": TOOLED}


def _two_analysts(tmp_path, **extra):
    config = configured(analysts=("market", "news"), debate_rounds=1)
    return pipeline(_news(tmp_path / "news.db"), tmp_path, FakeModel(), config=config, **extra), {
        "config": config
    }


def _adhoc_with_gaps(tmp_path, **extra):
    graph = pipeline(
        _news(tmp_path / "news.db"), tmp_path, FakeModel(), with_statements=False,
        collect_news=lambda ticker, when: ["live collection failed: no items returned"],
        fetch_statements=lambda ticker: "rate or daily limit reached",
        **extra,
    )  # fmt: skip
    return graph, {"mode": "adhoc"}


CASES = {
    "prefetch_with_debate": _prefetch_with_debate,
    "tools_with_followup": _tools_with_followup,
    "two_analysts": _two_analysts,
    "adhoc_with_gaps": _adhoc_with_gaps,
}


def _run(graph, options: dict) -> dict:
    options = dict(options)
    config = options.pop("config", None)
    if config is None:
        return go(graph, **options)
    from sluice.agents.graph import run

    return run(graph, config, "NVDA", CLOSE, mode=options.pop("mode", "backtest"))


def _shape(graph) -> dict:
    drawn = graph.get_graph()
    return {
        "nodes": list(drawn.nodes),
        "edges": sorted([e.source, e.target, e.conditional] for e in drawn.edges),
    }


def _observed(tmp_path: Path, case: str, **extra) -> dict:
    graph, options = CASES[case](tmp_path, **extra)
    state = _run(graph, options)
    # json text keeps key order: the saved state must match character for character
    return {"graph": _shape(graph), "state": json.dumps(dump_state(state), indent=1)}


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN.read_text())


def test_write_golden(tmp_path):
    if not os.environ.get("SLUICE_WRITE_GOLDEN"):
        pytest.skip("the golden file is written only on request")
    GOLDEN.parent.mkdir(exist_ok=True)
    cases = {case: _observed(tmp_path / case, case) for case in CASES}
    GOLDEN.write_text(json.dumps(cases, indent=1) + "\n")


@pytest.mark.parametrize("case", list(CASES))
def test_the_champion_graph_and_state_are_as_before(tmp_path, golden, case):
    assert _observed(tmp_path, case) == golden[case]


@pytest.mark.parametrize("case", list(CASES))
def test_listening_still_gives_the_state_of_before(tmp_path, golden, case):
    seen, lock = [], threading.Lock()

    def listen(event):
        with lock:
            seen.append(event)

    observed = _observed(tmp_path, case, on_event=listen)
    assert observed["state"] == golden[case]["state"]
    assert observed["graph"]["nodes"] == golden[case]["graph"]["nodes"]
    assert seen
