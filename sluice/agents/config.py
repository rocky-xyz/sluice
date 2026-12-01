import hashlib
import re
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sluice.agents import indicators
from sluice.agents.llm import ANTHROPIC_KEY, Effort, key_for
from sluice.agents.state import make_run_id

CONFIG_ROOT = Path("configs")
# The analysts a config may pick (docs/specs/10-configurable-components.md), in the
# order their reports are keyed; the same names as their report channels.
ANALYST_KEYS = ("market", "news", "fundamentals")
AnalystKey = Literal["market", "news", "fundamentals"]


def _no_repeats(names: tuple[str, ...], what: str) -> None:
    if not names:
        raise ValueError(f"{what} is empty; leave it out for the default")
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"{what} names {', '.join(repeated)} more than once")


class NewsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lookback_days: int = Field(gt=0)
    max_items: int = Field(gt=0)
    # Weighted news (docs/specs/07-agent-pipeline.md, task 5.1). Off by default, so a
    # config file written before it means what it always meant.
    weighted: bool = False
    min_relevance: float = Field(default=0.5, ge=0, le=1)  # Jev relevance below it is left out
    scoring_config: str = "v1"  # whose scores and weight tables are used


class PricesConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lookback_days: int = Field(gt=0)  # trading days of history the indicators are computed on
    benchmark: str = Field(min_length=1)
    # Which indicators the market analyst sees (task 11.3). None: the original eleven, so a
    # config written before it means what it always meant.
    indicators: tuple[str, ...] | None = None

    @field_validator("indicators")
    @classmethod
    def _known_indicators(cls, names: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if names is None:
            return None
        _no_repeats(names, "indicators")
        if unknown := sorted(set(names) - set(indicators.ALL)):
            raise ValueError(f"unknown indicators: {', '.join(unknown)}")
        return names

    @property
    def selected_indicators(self) -> tuple[str, ...]:
        """The indicators shown, in the registry's order whatever the order written."""
        chosen = set(self.indicators or indicators.NAMES)
        return tuple(name for name in indicators.ALL if name in chosen)


class FundamentalsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lag_days: int = Field(ge=0)  # a quarter counts as published this long after it ends
    quarters: int = Field(gt=0)  # how many of the latest visible quarters are shown


class ToolsConfig(BaseModel):
    """The rules of the analysts' tool loop (docs/specs/08-agent-harness.md, task 9.3).

    A config without a [tools] section prefetches, as before; with one, the
    analysts call tools within these limits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_calls: int = Field(default=6, ge=0)  # per analyst; then it must write its report
    followup_rounds: int = Field(default=1, ge=0)  # the research manager sending questions back
    followup_calls: int = Field(default=3, ge=0)  # per analyst answering one
    history_max_days: int = Field(default=250, gt=0)  # get_price_history
    search_max_limit: int = Field(default=20, gt=0)  # items per search_news call
    # Send the model's thinking back with its tool calls; off, since answers came back
    # right without it in the task 9.2 check, and it costs input tokens every step.
    pass_reasoning: bool = False


class PipelineConfig(BaseModel):
    """One version of everything about the pipeline that may be changed and compared."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str  # the file's name
    digest: str  # short hash of the file, so an edit in place does not pass as the same version
    debate_rounds: int = Field(ge=0)  # one round is a bull turn then a bear turn; 0 skips it
    temperature: float = Field(ge=0)
    retries: int = Field(ge=0)
    models: dict[str, str]  # role -> model
    prices: PricesConfig
    news: NewsConfig
    fundamentals: FundamentalsConfig
    prompts: dict[str, str]  # role -> system prompt
    tools: ToolsConfig | None = None  # None: the data is prefetched, as in v1 and v2
    analysts: tuple[AnalystKey, ...] | None = None  # None: all three (task 11.3)

    @field_validator("analysts")
    @classmethod
    def _analysts_once_each(cls, keys: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if keys is not None:
            _no_repeats(keys, "analysts")
        return keys

    @field_validator("models")
    @classmethod
    def _deepseek_only(cls, models: dict[str, str]) -> dict[str, str]:
        # A pipeline config may be backtested; other models learnt from after DeepSeek's
        # training cutoff, so they would leak the future into the validation period (spec 13).
        if others := sorted({m for m in models.values() if not m.startswith("deepseek-")}):
            raise ValueError(
                f"[models] may only name DeepSeek models, since a pipeline config can be "
                f"backtested; not {', '.join(others)}"
            )
        return models

    @model_validator(mode="after")
    def _choices_fit_together(self) -> Self:
        chosen = self.selected_analysts
        if self.prices.indicators is not None and "market" not in chosen:
            raise ValueError("[prices] indicators is set but the market analyst is not chosen")
        if self.news.weighted and "news" not in chosen:
            raise ValueError("[news] weighted is on but the news analyst is not chosen")
        if self.tools is not None and (
            chosen != ANALYST_KEYS or self.prices.indicators is not None
        ):
            raise ValueError("a config with [tools] takes all three analysts and no indicators")
        return self

    @property
    def selected_analysts(self) -> tuple[str, ...]:
        """The analysts that run, in the order of `ANALYST_KEYS`."""
        chosen = set(self.analysts or ANALYST_KEYS)
        return tuple(key for key in ANALYST_KEYS if key in chosen)


def load_config(version: str = "v1", root: Path = CONFIG_ROOT) -> PipelineConfig:
    """Read `<root>/pipeline/<version>.toml`. A misspelt or unknown key is an error."""
    raw = (root / "pipeline" / f"{version}.toml").read_bytes()
    return PipelineConfig(
        version=version,
        digest=hashlib.sha256(raw).hexdigest()[:8],
        **tomllib.loads(raw.decode()),
    )


# The council (docs/specs/13-multi-model.md): models of several makers each weigh three
# scenarios, code pools them, a Claude chair rates. It runs only for decisions made now, never
# in a backtest, so it is not a pipeline config and the evolution loop neither reads nor writes it.
COUNCIL_POINTER = "CURRENT"  # names the version `sluice` runs, as pipeline/CHAMPION does
_MEMBER_NAME = re.compile(r"[a-z][a-z0-9_]*")  # a member's name becomes part of a node's name


def _is_claude(model: str) -> bool:
    return key_for(model) == ANTHROPIC_KEY


class BandsConfig(BaseModel):
    """How the up / base / down bands are set: ±k × 1.4826 × MAD of trailing excess returns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_days: int = Field(gt=0)  # trading days of 10-day excess returns behind the scale
    min_samples: int = Field(gt=0)  # fewer usable returns: the run stops before any model call
    k: float = Field(gt=0)

    @model_validator(mode="after")
    def _enough_room(self) -> Self:
        if self.min_samples > self.window_days:
            raise ValueError("[bands] min_samples is more than window_days could ever give")
        return self


class ChairConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    effort: Effort


class DispersionConfig(BaseModel):
    """Where the members' mean pairwise total-variation distance turns medium, then high."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not 0 < self.low < self.high < 1:
            raise ValueError("[dispersion] needs 0 < low < high < 1")
        return self


class CouncilPrompts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    member: str = Field(min_length=1)
    chair: str = Field(min_length=1)


class CouncilConfig(BaseModel):
    """One version of the council. `digest` covers the pipeline file it names too."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str  # the file's name
    digest: str  # short hash of this file and the pipeline file together
    pipeline: str  # whose prefetch and analysts run: a version, never CHAMPION
    temperature: float = Field(ge=0)  # the members'; Claude takes none
    retries: int = Field(ge=0)  # per answer, as in the pipeline configs
    bands: BandsConfig
    members: dict[str, str]  # name -> model; the route follows the prefix
    chair: ChairConfig
    dispersion: DispersionConfig
    prompts: CouncilPrompts

    @field_validator("pipeline")
    @classmethod
    def _a_version(cls, pipeline: str) -> str:
        if pipeline == "CHAMPION":
            raise ValueError("pipeline must name a version, not CHAMPION, which moves")
        return pipeline

    @field_validator("members")
    @classmethod
    def _members(cls, members: dict[str, str]) -> dict[str, str]:
        if len(members) < 2:
            raise ValueError("[members] needs at least two members")
        if bad := sorted(name for name in members if not _MEMBER_NAME.fullmatch(name)):
            raise ValueError(
                f"member names are lowercase letters, digits and _: not {', '.join(bad)}"
            )
        models = list(members.values())
        if repeated := sorted({m for m in models if models.count(m) > 1}):
            raise ValueError(f"[members] names {', '.join(repeated)} more than once")
        for model in models:
            key_for(model)  # an unknown prefix: no provider to route it to
        if claude := sorted(m for m in models if _is_claude(m)):
            raise ValueError(f"Claude may only be the chair, not a member: {', '.join(claude)}")
        return members

    @field_validator("chair")
    @classmethod
    def _claude_chairs(cls, chair: ChairConfig) -> ChairConfig:
        key_for(chair.model)
        if not _is_claude(chair.model):
            raise ValueError(f"the chair must be a Claude model, not {chair.model}")
        return chair

    def required_keys(self, pipeline: PipelineConfig) -> tuple[str, ...]:
        """The environment variables a run needs for its models, the analysts' included."""
        models = {*self.members.values(), self.chair.model, *pipeline.models.values()}
        return tuple(sorted({key_for(model) for model in models}))


def load_council(version: str, root: Path = CONFIG_ROOT) -> CouncilConfig:
    """Read `<root>/council/<version>.toml`; the pipeline it names must load too."""
    raw = (root / "council" / f"{version}.toml").read_bytes()
    fields = tomllib.loads(raw.decode())
    pipeline = fields.get("pipeline")
    config = CouncilConfig(version=version, digest="", **fields)  # checks the fields first
    path = root / "pipeline" / f"{pipeline}.toml"
    if not path.is_file():
        raise ValueError(f"council {version} names pipeline {pipeline}, which has no file {path}")
    pipeline_raw = path.read_bytes()
    load_config(pipeline, root)  # a pipeline that would not run is refused here, not mid-run
    digest = hashlib.sha256(raw + b"\0" + pipeline_raw).hexdigest()[:8]
    return config.model_copy(update={"digest": digest})


def current_council(root: Path = CONFIG_ROOT) -> str:
    return (root / "council" / COUNCIL_POINTER).read_text().strip()


def council_run_id(ticker: str, decision_time: datetime, council: CouncilConfig) -> str:
    """A council run's id: the pipeline's form, its config part `council-<version>`."""
    return make_run_id(ticker, decision_time, f"council-{council.version}", council.digest, 0)
