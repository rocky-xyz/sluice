import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from sluice.agents.config import council_run_id, current_council, load_config, load_council

CONFIGS = Path(__file__).parents[2] / "configs"


def test_the_shipped_council_loads_with_its_pipeline():
    council = load_council(current_council(CONFIGS), CONFIGS)
    assert council.version == "v1" and len(council.digest) == 8
    assert council.pipeline == "v3"
    assert council.members == {
        "gemini": "openrouter:google/gemini-4-argon",
        "qwen": "openrouter:qwen/qwen4-max",
        "deepseek": "deepseek-v4-pro",
    }
    assert (council.chair.model, council.chair.effort) == ("claude-opus-5-5", "high")
    assert (council.bands.window_days, council.bands.min_samples, council.bands.k) == (
        250, 200, 0.43,
    )  # fmt: skip
    assert (council.dispersion.low, council.dispersion.high) == (0.15, 0.30)
    assert "json" in council.prompts.member.lower() and "json" in council.prompts.chair.lower()
    assert council.required_keys(load_config("v3", CONFIGS)) == (
        "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY",
    )  # fmt: skip


@pytest.fixture
def root(tmp_path):
    """A copy of the shipped council and pipeline v3, to edit."""
    (tmp_path / "council").mkdir()
    (tmp_path / "pipeline").mkdir()
    shutil.copy(CONFIGS / "council" / "v1.toml", tmp_path / "council" / "v1.toml")
    shutil.copy(CONFIGS / "pipeline" / "v3.toml", tmp_path / "pipeline" / "v3.toml")
    return tmp_path


def _variant(root: Path, old: str, new: str) -> None:
    path = root / "council" / "v1.toml"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


MEMBERS = """gemini = "openrouter:google/gemini-4-argon"
qwen = "openrouter:qwen/qwen4-max"
deepseek = "deepseek-v4-pro"
"""


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (MEMBERS, 'gemini = "deepseek-flash"\nclaude = "claude-opus-5-5"\n',
         "Claude may only be the chair"),
        ('model = "claude-opus-5-5"', 'model = "deepseek-v4-pro"', "chair must be a Claude"),
        (MEMBERS, 'gemini = "openrouter:google/gemini-4-argon"\n', "at least two members"),
        (MEMBERS, 'gemini = "deepseek-v4-pro"\ndeepseek = "deepseek-v4-pro"\n',
         "deepseek-v4-pro more than once"),
        (MEMBERS, 'gemini = "gpt-6"\ndeepseek = "deepseek-v4-pro"\n', "no provider for model"),
        ('model = "claude-opus-5-5"', 'model = "anthropic/claude"', "no provider for model"),
        (MEMBERS, 'Gemini = "deepseek-flash"\ndeepseek = "deepseek-v4-pro"\n',
         "member names are lowercase"),
        ('pipeline = "v3"', 'pipeline = "CHAMPION"', "not CHAMPION"),
        ('effort = "high"', 'effort = "extreme"', "effort"),
        ("low = 0.15", "low = 0.35", "0 < low < high < 1"),
        ("min_samples = 200", "min_samples = 300", "min_samples is more than window_days"),
        ("k = 0.43", "k = 0", "greater than 0"),
        ("retries = 2", "retries = 2\nrounds = 3", "rounds"),
    ],
)  # fmt: skip
def test_a_council_that_breaks_a_rule_is_refused(root, old, new, message):
    _variant(root, old, new)
    with pytest.raises(ValidationError, match=message):
        load_council("v1", root)


def test_a_council_naming_a_missing_pipeline_is_refused(root):
    _variant(root, 'pipeline = "v3"', 'pipeline = "v9"')
    with pytest.raises(ValueError, match="names pipeline v9, which has no file"):
        load_council("v1", root)


def test_a_council_naming_a_pipeline_that_would_not_load_is_refused(root):
    path = root / "pipeline" / "v3.toml"
    path.write_text(path.read_text().replace('bull = "deepseek-flash"', 'bull = "gpt-6"'))
    with pytest.raises(ValidationError, match="may only name DeepSeek models"):
        load_council("v1", root)


def test_the_digest_follows_both_the_council_and_its_pipeline(root):
    before = load_council("v1", root).digest
    assert load_council("v1", root).digest == before

    _variant(root, "k = 0.43", "k = 0.44")
    edited_council = load_council("v1", root).digest

    pipeline = root / "pipeline" / "v3.toml"
    pipeline.write_text(pipeline.read_text() + "\n# an edit\n")
    edited_pipeline = load_council("v1", root).digest

    assert len({before, edited_council, edited_pipeline}) == 3


def test_a_council_run_id_names_the_council_version_and_digest():
    council = load_council("v1", CONFIGS)
    when = datetime(2026, 12, 2, 14, 30, tzinfo=UTC)
    assert council_run_id("NVDA", when, council) == (
        f"NVDA_20261202T1430Z_council-v1-{council.digest}_r0"
    )
