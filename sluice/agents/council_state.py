"""The council's state and answers (docs/specs/13-multi-model.md, task 14.6).

A council run shares the pipeline's channels up to the analysts (`meta`,
`inputs`, `reports`, `usage`, `retrieved`) and adds its own: the bands, each
member's three scenarios, the pooled view, the chair's anonymous labels and
the chair's decision. Members' probabilities are kept as they answered; code
normalises them where it pools them.
"""

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field, model_validator

from sluice.agents.scenarios import SCENARIOS, Aggregate, Bands
from sluice.agents.state import (
    STATE_MODELS,
    Call,
    Inputs,
    Meta,
    Report,
    ToolUse,
    Verdict,
    merge_meta,
    merge_reports,
)

MIN_PROBABILITY = 0.02  # never 0: a log score afterwards would be infinite
MAX_PROBABILITY = 0.96  # leaves the other two scenarios their minimum
SUM_TOLERANCE = 0.01  # how far the three may add up from 1


class Driver(BaseModel):
    claim: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class ScenarioView(BaseModel):
    """One member's take on one scenario."""

    probability: float = Field(ge=MIN_PROBABILITY, le=MAX_PROBABILITY)
    drivers: list[Driver] = Field(min_length=1)
    invalidation: str = Field(min_length=1)  # the signal that this path is not happening


class MemberView(BaseModel):
    """What a member must answer with: the three scenarios and a short summary."""

    up: ScenarioView
    base: ScenarioView
    down: ScenarioView
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _adds_up(self) -> "MemberView":
        total = sum(self.probabilities().values())
        if abs(total - 1) > SUM_TOLERANCE:
            raise ValueError(f"the probabilities add up to {total:.3f}, not 1")
        return self

    def probabilities(self) -> dict[str, float]:
        return {scenario: getattr(self, scenario).probability for scenario in SCENARIOS}

    def refs(self) -> set[str]:
        return {
            ref
            for scenario in SCENARIOS
            for driver in getattr(self, scenario).drivers
            for ref in driver.refs
        }


class ChairAnswer(Verdict):
    """What the chair must answer with: a rating as the research manager's, and the panel."""

    consensus: str = Field(min_length=1)
    disagreements: str = Field(min_length=1)
    watch: list[str] = Field(default=[])  # information that would settle a disagreement


class ChairDecision(ChairAnswer):
    notes: list[str] = Field(default=[])  # added by code: coverage gaps, out-of-universe ticker


def merge_views(
    old: dict[str, MemberView] | None, new: dict[str, MemberView]
) -> dict[str, MemberView]:
    return {**(old or {}), **new}


class CouncilState(TypedDict, total=False):
    """The channels of a council run. Channels with a merge rule may be written in parallel."""

    meta: Annotated[Meta, merge_meta]
    inputs: Inputs
    reports: Annotated[dict[str, Report], merge_reports]
    usage: Annotated[list[Call], operator.add]
    retrieved: Annotated[list[ToolUse], operator.add]
    bands: Bands
    views: Annotated[dict[str, MemberView], merge_views]
    aggregate: Aggregate
    labels: dict[str, str]  # anonymous label -> member, in the order the chair saw them
    chair: ChairDecision | None


# Every class stored in a channel; the checkpointer needs the list to read them back.
COUNCIL_STATE_MODELS = (
    *STATE_MODELS,
    Bands,
    Aggregate,
    Driver,
    ScenarioView,
    MemberView,
    ChairDecision,
)


def dump_council_state(state: CouncilState) -> dict:
    """The full state as JSON-ready data, every channel present (`retrieved` if used)."""

    def dumped(channel: str) -> dict | None:
        value = state.get(channel)
        return value.model_dump(mode="json") if value is not None else None

    return {
        "meta": state["meta"].model_dump(mode="json"),
        "inputs": state.get("inputs", Inputs()).model_dump(mode="json"),
        "reports": {k: v.model_dump(mode="json") for k, v in state.get("reports", {}).items()},
        "bands": dumped("bands"),
        "views": {k: v.model_dump(mode="json") for k, v in state.get("views", {}).items()},
        "aggregate": dumped("aggregate"),
        "labels": state.get("labels", {}),
        "chair": dumped("chair"),
        "usage": [call.model_dump(mode="json") for call in state.get("usage", [])],
        **(
            {"retrieved": [use.model_dump(mode="json") for use in retrieved]}
            if (retrieved := state.get("retrieved"))
            else {}
        ),
    }
