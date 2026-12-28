"""`sluice init`: ask for the API keys, check them, keep them in the data home (docs/specs/19).

Every question comes before the one write, so stopping half way changes
nothing. A key is never echoed, printed or put in a message: errors name the
service and what it answered, never the request.
"""

import os
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests
from rich.console import Console

from sluice.agents.llm import ANTHROPIC_KEY, BASE_URL, OPENROUTER_KEY, OPENROUTER_URL
from sluice.agents.llm import ENV_KEY as DEEPSEEK_KEY
from sluice.news import finnhub

TIMEOUT = 15  # seconds; a person is waiting
SHAPE = re.compile(r"[A-Za-z0-9._~+/=:\-]+")  # what can stand unquoted in .env and in a header

VALID, INVALID = "valid", "invalid"  # any other verdict says why the key could not be checked

Get = Callable[..., requests.Response]
Check = Callable[[str, Get], str]


def _ask_service(get: Get, url: str, headers: dict[str, str], params: dict | None = None) -> str:
    try:
        response = get(
            url, headers=headers, params=params, timeout=TIMEOUT,
            allow_redirects=False,  # the key goes to this service and nowhere else
        )  # fmt: skip
    except requests.RequestException as exc:
        return type(exc).__name__
    if response.status_code == 200:
        return VALID
    return INVALID if response.status_code == 401 else f"HTTP {response.status_code}"


def _deepseek(key: str, get: Get) -> str:
    return _ask_service(get, f"{BASE_URL}/user/balance", {"Authorization": f"Bearer {key}"})


def _openrouter(key: str, get: Get) -> str:
    # not /models: that list is public and answers any key
    return _ask_service(get, f"{OPENROUTER_URL}/key", {"Authorization": f"Bearer {key}"})


def _anthropic(key: str, get: Get) -> str:
    headers = {"x-api-key": key, "anthropic-version": "2026-10-21"}
    return _ask_service(get, "https://api.anthropic.com/v1/models", headers, {"limit": 1})


def _finnhub(key: str, get: Get) -> str:
    # the request sluice itself makes, for one day
    day = (datetime.now(UTC).date() - timedelta(days=1)).isoformat()
    params = {"symbol": "KO", "from": day, "to": day}
    return _ask_service(get, finnhub.URL, {"X-Finnhub-Token": key}, params)


@dataclass(frozen=True)
class Key:
    name: str
    required: bool
    use: str  # what it is for; for an optional key also what is missing without it
    check: Check | None  # None: a check would cost the user something


KEYS = (
    Key(DEEPSEEK_KEY, True, "DeepSeek: the analysts and one council member", _deepseek),
    Key(OPENROUTER_KEY, True, "OpenRouter: the Gemini and Qwen members", _openrouter),
    Key(ANTHROPIC_KEY, True, "Anthropic: the Claude chair", _anthropic),
    Key(
        "FINNHUB_API_KEY", False,
        "Finnhub: two weeks of news; without it only Yahoo's latest items", _finnhub,
    ),
    Key(
        "ALPHA_VANTAGE_API_KEY", False,
        "Alpha Vantage: quarterly statements; without it the fundamentals analyst has none. "
        "Not checked: the free key allows 25 calls a day",
        None,
    ),
)  # fmt: skip


def _line_of(name: str) -> re.Pattern[str]:
    return re.compile(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=")


def updated(text: str, new: Mapping[str, str]) -> str:
    """`text` of a .env file with `new` set in place, or added at the end; the rest untouched."""
    lines = text.splitlines(keepends=True)
    for name, value in new.items():
        pattern, found = _line_of(name), False
        for i, line in enumerate(lines):
            if pattern.match(line):  # every one: the last of several would win
                ending = line[len(line.rstrip("\r\n")) :]
                lines[i], found = f"{name}={value}{ending}", True
        if not found:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(f"{name}={value}\n")
    return "".join(lines)


def save(path: Path, new: Mapping[str, str]) -> None:
    """Set `new` in the .env at `path`, readable by its owner only; all of it or nothing."""
    path = path.resolve()  # a link stays a link
    exists = path.exists()
    if new:
        old = path.read_text(encoding="utf-8") if exists else ""
        # beside the file, so the replacement is one step; mkstemp makes it 600
        handle, name = tempfile.mkstemp(dir=path.parent, prefix=".env.")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
                out.write(updated(old, new))
            os.replace(name, path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
    elif exists:
        path.chmod(0o600)


def ask_all(
    console: Console,
    current: Mapping[str, str],
    prompt: Callable[[str], str],
    get: Get = requests.get,
) -> dict[str, str]:
    """The keys the user typed that are to be saved; those kept or skipped are not in it.

    `current` holds the keys already set; `prompt` asks without echoing.
    """
    new = {}
    for key in KEYS:
        console.print(f"\n{key.name} ({'required' if key.required else 'optional'})", style="bold")
        console.print(key.use, markup=False)
        value = _ask_one(console, key, current.get(key.name, "").strip(), prompt, get)
        if value is not None:
            new[key.name] = value
    return new


def _ask_one(
    console: Console, key: Key, stored: str, prompt: Callable[[str], str], get: Get
) -> str | None:
    """A typed key to save, or None to leave things as they are."""
    question = "  already set; Enter keeps it: " if stored else "  key (hidden; Enter skips): "
    refused = False
    while True:
        typed = prompt(question).strip()
        if not typed and (not stored or refused):
            return None
        value = typed or stored
        if typed and not SHAPE.fullmatch(typed):
            console.print("  That does not look like a key.", style="yellow")
            continue
        if key.check is None:
            return typed or None
        verdict = key.check(value, get)
        if verdict == VALID:
            console.print("  The key works.", style="green")
            return typed or None
        if verdict != INVALID:
            kept = "saved" if typed else "kept"
            console.print(
                f"  Could not check the key ({verdict}); {kept} as it is.", style="yellow"
            )
            return typed or None
        console.print(f"  {key.name} was refused: the service says it is invalid.", style="red")
        refused = True
        kept = "keeps the one already set" if stored else "skips"
        question = f"  another key (hidden; Enter {kept}): "


def missing(current: Mapping[str, str]) -> list[str]:
    """The required keys not set."""
    return [k.name for k in KEYS if k.required and not current.get(k.name, "").strip()]
