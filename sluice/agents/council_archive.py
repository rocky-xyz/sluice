"""One line per successful council run, for scoring it later (docs/specs/13, task 14.7).

The line holds what a later scoring command needs and nothing it can redo:
the bands, each member's probabilities (normalised), the pooled view, the
chair's rating and what the run's answers cost. A run is written once: its
run id already in the file means it is there. It also says why the run was
made (docs/specs/20): on a schedule fixed beforehand, or because the user
wanted a look. Lines written before that was kept have no origin.
"""

import json
from pathlib import Path

from sluice import paths
from sluice.agents.config import CouncilConfig
from sluice.agents.council_state import CouncilState
from sluice.agents.scenarios import SCENARIOS
from sluice.costs import at_list_price

ARCHIVE = paths.COUNCIL_ARCHIVE
SCHEDULED, ON_DEMAND = "scheduled", "on_demand"
ORIGINS = (SCHEDULED, ON_DEMAND)


def record(state: CouncilState, council: CouncilConfig) -> dict:
    """The archive line of a finished run.

    `cost_usd` prices every answer the run used at list price, cached ones too,
    DeepSeek at peak: an upper bound on what the run cost, however many
    sessions it took.
    """
    meta, bands, pooled, chair = state["meta"], state["bands"], state["aggregate"], state["chair"]
    members = {}
    for name, view in state["views"].items():
        given = view.probabilities()
        total = sum(given.values())
        members[name] = {"model": council.members[name]} | {s: given[s] / total for s in SCENARIOS}
    cost, unpriced = at_list_price(
        (call.model, call.input_tokens, call.output_tokens) for call in state.get("usage", [])
    )
    return {
        "run_id": meta.run_id,
        "ticker": meta.ticker,
        "decision_time": meta.decision_time.isoformat(),
        "council_version": council.version,
        "council_digest": council.digest,
        "pipeline_version": council.pipeline,
        "bands": {
            "sigma": bands.sigma,
            "lower": bands.lower,
            "upper": bands.upper,
            "through": bands.through.isoformat(),
        },
        "members": members,
        "aggregate": {
            **pooled.probabilities,
            "dispersion": pooled.dispersion,
            "level": pooled.level,
        },
        "chair": {
            "model": council.chair.model,
            "rating": chair.rating,
            "confidence": chair.confidence,
        },
        "cost_usd": round(cost, 4),
        **({"unpriced": list(unpriced)} if unpriced else {}),
    }


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as lines:
        return [json.loads(line) for line in lines if line.strip()]


def past_costs(council: CouncilConfig, path: Path = ARCHIVE) -> list[float]:
    """`cost_usd` of each archived run of this very council: its version and digest."""
    return [
        row["cost_usd"]
        for row in _rows(path)
        if row.get("council_version") == council.version
        and row.get("council_digest") == council.digest
    ]


def archived(run_id: str, path: Path = ARCHIVE) -> bool:
    return any(row.get("run_id") == run_id for row in _rows(path))


def append(state: CouncilState, council: CouncilConfig, origin: str, path: Path = ARCHIVE) -> bool:
    """Add the run's line; False when it failed or is already there.

    `origin` has no default, so that no way of running the council forgets to say.
    """
    if origin not in ORIGINS:
        raise ValueError(f"unknown origin: {origin}")
    meta = state["meta"]
    if meta.status != "ok" or state.get("chair") is None or archived(meta.run_id, path):
        return False
    line = record(state, council) | {"origin": origin}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps(line, ensure_ascii=False) + "\n")
    return True
