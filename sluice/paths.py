"""Where sluice keeps its data and finds its configs (docs/specs/19).

The data home is the first of: `SLUICE_HOME`; the current directory, when it is
a sluice checkout; `~/.sluice`. In a checkout the paths stay relative, as they
are written in the README. Every default path is one of the constants here,
fixed when the program starts; a path given on the command line is the user's
own and is read against the current directory.

The configs are the checkout's when run in one, else those shipped with the
package, so an installed sluice runs the council its version was released with.
"""

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

ENV_HOME = "SLUICE_HOME"
PACKAGED_CONFIGS = Path(__file__).parent / "_configs"  # put there by the wheel build


def is_checkout(directory: Path) -> bool:
    """Whether `directory` is the top of sluice's source tree."""
    try:
        project = tomllib.loads((directory / "pyproject.toml").read_text(encoding="utf-8"))
        return project["project"]["name"] == "sluice"
    except (OSError, ValueError, KeyError, TypeError):
        return False


def find_home(environ: Mapping[str, str], cwd: Path = Path()) -> Path:
    if given := environ.get(ENV_HOME, "").strip():
        return Path(given).expanduser().absolute()
    return cwd if is_checkout(cwd) else Path.home() / ".sluice"


def find_configs(cwd: Path = Path(), packaged: Path = PACKAGED_CONFIGS) -> Path:
    if is_checkout(cwd):
        return cwd / "configs"
    if packaged.is_dir():
        return packaged
    return Path(__file__).parent.parent / "configs"  # an editable install, run from elsewhere


def home_problem(home: Path) -> str | None:
    """Make the data home when it is missing; why it cannot be written to, or None."""
    try:
        home.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return f"cannot create the data directory {home}: {exc.strerror or exc}"
    if not os.access(home, os.W_OK | os.X_OK):
        return f"cannot write to the data directory {home}: permission denied"
    return None


HOME = find_home(os.environ)
CONFIGS = find_configs()

ENV_FILE = HOME / ".env"
DATA = HOME / "data"
NEWS_DB = DATA / "news.db"
COLLECTED = DATA / "raw"  # the private collection repository's archive; most users have none
LOCAL = DATA / "local"
LOCAL_RAW = LOCAL / "raw"  # what this machine fetched, apart from the collection repository
STATEMENTS = LOCAL_RAW / "alphavantage"
PRICES_DB = LOCAL / "prices.db"
LLM_CACHE_DB = LOCAL / "llm_cache.db"
CHECKPOINTS_DB = LOCAL / "checkpoints.db"
SESSIONS = LOCAL / "sessions"
LAST_SESSION = LOCAL / "session-last.json"
COUNCIL_ARCHIVE = LOCAL / "council" / "archive.jsonl"
COUNCIL_SCORES = LOCAL / "council" / "scores.md"
