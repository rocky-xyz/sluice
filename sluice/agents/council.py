"""The council graph (docs/specs/13-multi-model.md, task 14.6). Decisions made now only.

START → bands → prefetch → the analysts side by side → analysts_done
      → the members side by side → aggregate → chair → END

`bands` comes first so that a stock with too short a price history stops
before anything is fetched or any model is asked. Prefetch and the analysts
are the pipeline's own nodes, built by the same functions as the champion's,
for the pipeline version the council names. Each member weighs the three
scenarios on the reports alone, without seeing the others; code pools them;
the chair sees the members under anonymous labels and gives the rating. Any
node that fails ends the run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from sluice.agents import roles, scenarios
from sluice.agents.config import CouncilConfig, council_run_id
from sluice.agents.council_state import (
    ChairAnswer,
    ChairDecision,
    CouncilState,
    MemberView,
)
from sluice.agents.graph import (
    ANALYSTS_DONE,
    Deps,
    add_analysts,
    node_adder,
    prefetch_node,
    resume,
)
from sluice.agents.llm import LLMError, LLMRequest, LLMResponse, Message
from sluice.agents.roles import _calls
from sluice.agents.scenarios import SCENARIOS, Aggregate, Bands, InsufficientHistory
from sluice.agents.state import Meta, Report
from sluice.news.labels import BENCHMARK
from sluice.universe import canonical

BANDS = "bands"
PREFETCH = "prefetch"
AGGREGATE = "aggregate"
CHAIR = "chair"


def member_node_name(member: str) -> str:
    """A member's node, also its role in `usage`: `member_<name>`."""
    return f"member_{member}"


@dataclass(frozen=True)
class CouncilDeps:
    """The pipeline's dependencies for its prefetch and analysts, and the council itself.

    `pipeline.config` must be the pipeline version the council names, and
    `pipeline.llm` must reach every provider the council's models need.
    """

    pipeline: Deps
    council: CouncilConfig


# --- prompts ---


def scenarios_text(bands: Bands) -> str:
    """The three scenarios with their bounds, as the members and the chair read them."""
    upper, lower = scenarios.as_percent(bands.upper), scenarios.as_percent(bands.lower)
    return (
        f"## Scenarios\nThe stock's excess return over {BENCHMARK} from the next open to the "
        f"close {scenarios.HORIZON} trading days later, (1 + stock) / (1 + {BENCHMARK}) − 1:\n"
        f"- up: above {upper:+.1f}%\n"
        f"- base: from {lower:+.1f}% to {upper:+.1f}%\n"
        f"- down: below {lower:+.1f}%"
    )


def member_prompt(meta: Meta, reports: dict[str, Report], bands: Bands, absent: list[str]) -> str:
    """The reports and the scenarios: nothing from the other members."""
    return f"{roles.reports_prompt(meta, reports, [], None, absent)}\n\n{scenarios_text(bands)}"


def _refs(refs: list[str]) -> str:
    return f"[{', '.join(refs)}]"


def _view_text(label: str, view: MemberView, tilt: float) -> str:
    lines = [f"### Member {label}"]
    for scenario in SCENARIOS:
        part = getattr(view, scenario)
        lines.append(f"{scenario}: probability {part.probability:.2f}")
        lines += [f"- driver: {d.claim} {_refs(d.refs)}" for d in part.drivers]
        lines.append(f"- invalidation: {part.invalidation}")
    lines.append(f"Summary: {view.summary}")
    lines.append(f"Net tilt, up minus down: {tilt:+.2f}")
    return "\n".join(lines)


def chair_prompt(
    meta: Meta,
    reports: dict[str, Report],
    bands: Bands,
    views: Mapping[str, MemberView],
    pooled: Aggregate,
    labels: Mapping[str, str],
    absent: list[str],
) -> str:
    """Reports, scenarios, the members under their labels only, and what code pooled."""
    panel = [
        _view_text(label, views[member], pooled.tilts[member]) for label, member in labels.items()
    ]
    median = ", ".join(f"{s} {pooled.probabilities[s]:.2f}" for s in SCENARIOS)
    pooled_text = (
        "## Pooled by code\n"
        f"Median probabilities, renormalised: {median}\n"
        "Dispersion (mean pairwise total-variation distance, 0 to 1): "
        f"{pooled.dispersion:.2f}, {pooled.level}"
    )
    return "\n\n".join(
        [
            roles.reports_prompt(meta, reports, [], None, absent),
            scenarios_text(bands),
            "## Panel",
            *panel,
            pooled_text,
        ]
    )


# --- nodes ---


def _fail(meta: Meta, failure: str) -> dict:
    return {"meta": meta.model_copy(update={"status": "failed", "failure": failure})}


def bands_node(deps: CouncilDeps):
    def node(state: CouncilState) -> dict:
        meta = state["meta"]
        try:
            bands = scenarios.compute_bands(
                meta.ticker,
                meta.decision_time,
                deps.pipeline.prices,
                deps.council.bands,
                BENCHMARK,
            )
        except InsufficientHistory as error:
            return _fail(meta, f"{BANDS}: {error}")
        return {"bands": bands}

    return node


def analysts_done_node(state: CouncilState) -> dict:
    """Waits for the analysts; with no data in any report no member is asked."""
    meta = state["meta"]
    if meta.status == "ok" and not roles.has_data(state.get("reports", {})):
        return _fail(meta, "members: no report has any data")
    return {}


def member_node(deps: CouncilDeps, member: str):
    council = deps.council
    model = council.members[member]
    role = member_node_name(member)

    def node(state: CouncilState) -> dict:
        meta, inputs, reports = state["meta"], state["inputs"], state["reports"]
        citable = roles.citable_refs(inputs, reports, state.get("retrieved"))

        def check(answer: LLMResponse) -> MemberView:
            view = MemberView.model_validate_json(answer.text)
            if unknown := sorted(view.refs() - citable):
                raise ValueError(f"the drivers cite ids that are not in the reports: {unknown}")
            return view

        prompt = member_prompt(
            meta, reports, state["bands"], roles.absent_analysts(deps.pipeline.config)
        )
        request = LLMRequest(
            model=model,
            messages=(
                Message(role="system", content=council.prompts.member.strip()),
                Message(role="user", content=prompt),
            ),
            temperature=council.temperature,
            json_mode=True,
        )
        try:
            view, answers = deps.pipeline.llm.complete_checked(
                request, check, meta.repeat, council.retries
            )
        except LLMError as error:
            failure = f"member {member} ({model}): {error}"
            return _fail(meta, failure) | {"usage": _calls(role, model, error.answers)}
        return {"views": {member: view}, "usage": _calls(role, model, answers)}

    return node


def aggregate_node(deps: CouncilDeps):
    def node(state: CouncilState) -> dict:
        meta = state["meta"]
        if meta.status != "ok":  # a member failed: nothing to pool
            return {}
        views = state["views"]
        pooled = scenarios.aggregate(
            {member: view.probabilities() for member, view in views.items()},
            deps.council.dispersion,
        )
        return {
            "aggregate": pooled,
            "labels": scenarios.anonymous_labels(meta.run_id, list(deps.council.members)),
        }

    return node


def chair_node(deps: CouncilDeps):
    chair = deps.council.chair

    def node(state: CouncilState) -> dict:
        meta, inputs, reports = state["meta"], state["inputs"], state["reports"]
        citable = roles.citable_refs(inputs, reports, state.get("retrieved"))

        def check(answer: LLMResponse) -> ChairAnswer:
            decision = ChairAnswer.model_validate_json(answer.text)
            used = {ref for evidence in decision.evidence for ref in evidence.refs}
            if unknown := sorted(used - citable):
                raise ValueError(f"the evidence cites ids that are not in the reports: {unknown}")
            return decision

        prompt = chair_prompt(
            meta,
            reports,
            state["bands"],
            state["views"],
            state["aggregate"],
            state["labels"],
            roles.absent_analysts(deps.pipeline.config),
        )
        request = LLMRequest(
            model=chair.model,
            messages=(
                Message(role="system", content=deps.council.prompts.chair.strip()),
                Message(role="user", content=prompt),
            ),
            json_mode=True,
            effort=chair.effort,
        )
        try:
            answer, answers = deps.pipeline.llm.complete_checked(
                request, check, meta.repeat, deps.council.retries
            )
        except LLMError as error:
            failure = f"{CHAIR} ({chair.model}): {error}"
            return _fail(meta, failure) | {"usage": _calls(CHAIR, chair.model, error.answers)}
        notes = roles.decision_notes(meta, inputs)
        return {
            "chair": ChairDecision(**answer.model_dump(), notes=notes),
            "usage": _calls(CHAIR, chair.model, answers),
        }

    return node


# --- graph ---


def _ok_or_end(then):
    def route(state: CouncilState):
        return END if state["meta"].status == "failed" else then

    return route


def build_council_graph(
    deps: CouncilDeps, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """The council's graph; see the module's docstring for its shape."""
    council, pipeline = deps.council, deps.pipeline.config
    if pipeline.version != council.pipeline:
        raise ValueError(
            f"council {council.version} runs pipeline {council.pipeline}, not {pipeline.version}"
        )
    members = {member_node_name(m): member_node(deps, m) for m in council.members}

    graph = StateGraph(CouncilState)
    add = node_adder(graph, deps.pipeline.on_event)
    add(BANDS, bands_node(deps))
    add(PREFETCH, prefetch_node(deps.pipeline))
    add(ANALYSTS_DONE, analysts_done_node)
    for name, node in members.items():
        add(name, node)
    add(AGGREGATE, aggregate_node(deps))
    add(CHAIR, chair_node(deps))

    graph.add_edge(START, BANDS)
    graph.add_conditional_edges(BANDS, _ok_or_end(PREFETCH), [PREFETCH, END])
    add_analysts(graph, deps.pipeline, add, after=PREFETCH)
    graph.add_conditional_edges(ANALYSTS_DONE, _ok_or_end(list(members)), [*members, END])
    graph.add_edge(list(members), AGGREGATE)
    graph.add_conditional_edges(AGGREGATE, _ok_or_end(CHAIR), [CHAIR, END])
    graph.add_edge(CHAIR, END)
    return graph.compile(checkpointer=checkpointer)


def run_council(
    graph: CompiledStateGraph,
    council: CouncilConfig,
    ticker: str,
    decision_time: datetime,
) -> CouncilState:
    """One council run, always ad hoc: there is no way to backtest with it.

    Resumes as the pipeline's `run` does: a finished run is returned as stored,
    an interrupted one continues, a failed one starts over on cached answers.
    """
    ticker = canonical(ticker)
    meta = Meta(
        run_id=council_run_id(ticker, decision_time, council),
        ticker=ticker,
        decision_time=decision_time,
        mode="adhoc",
        config_version=f"council-{council.version}",
        config_digest=council.digest,
        repeat=0,
    )
    return resume(graph, meta)
