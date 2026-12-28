"""Whether the news store is fresh enough for a decision made now (docs/specs/14, task 15.1).

Two ways it can be behind. Not imported: the collected archive under
`data/raw/` holds records the store lacks, so `sluice news import` is due.
Not pulled: the newest collected record is more than a day old, so the
collection repository needs `git -C data pull` first; nothing here runs git.
Sources are compared one by one, each against its import mark: the newest
fetch time the archive held when it was last imported (docs/specs/15). A
decision made now collects news for its ticker straight into the store, so the
store's own newest fetch time cannot tell whether the archive was imported; it
is used only for a source not imported since marks were kept. Without an
archive (no collection repository cloned) there is nothing to be behind of:
every run collects its ticker's news live (docs/specs/19).
"""

import json
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from sluice import paths
from sluice.news import finnhub, yahoo
from sluice.news.archive import ImportResult
from sluice.news.store import NewsStore

RAW = paths.COLLECTED
SOURCES = (yahoo.SOURCE, finnhub.SOURCE)
MAX_AGE = timedelta(hours=24)  # collection runs hourly on weekdays, every 4 hours at weekends
PULL = f"git -C {shlex.quote(str(paths.DATA))} pull && sluice news import"


@dataclass(frozen=True)
class Freshness:
    unimported: tuple[str, ...]  # sources whose collected records the store lacks
    stale: bool  # the newest collected record is older than the limit
    newest: datetime | None  # the newest collected record; None without an archive
    age: timedelta | None

    @property
    def fresh(self) -> bool:
        return not self.unimported and not self.stale

    def problems(self) -> list[str]:
        """What to tell the user, with the command to run; empty when fresh."""
        out = []
        if self.unimported:
            out.append(
                f"{RAW} holds {' and '.join(self.unimported)} news the news store lacks: "
                "run sluice news import first."
            )
        if self.stale:
            when = (
                f"{self.newest:%Y-%m-%d %H:%M} UTC, {self.age / timedelta(hours=1):.0f} hours ago"
            )
            out.append(f"The newest collected news is from {when}: run {PULL} first.")
        return out


def judge(
    collected: Mapping[str, datetime],
    imported: Mapping[str, datetime],
    now: datetime,
    max_age: timedelta = MAX_AGE,
) -> Freshness:
    """How fresh the store is, from each source's newest collected and imported fetch time."""
    if not collected:
        return Freshness((), False, None, None)
    unimported = tuple(
        sorted(s for s, t in collected.items() if s not in imported or t > imported[s])
    )
    newest = max(collected.values())
    age = now - newest
    return Freshness(unimported, age > max_age, newest, age)


def newest_collected(raw: Path = RAW, sources: tuple[str, ...] = SOURCES) -> dict[str, datetime]:
    """Source -> fetch time of its newest archived record, to the second as the store keeps it.

    Records are appended in time order to one file a day, so the last line of
    the newest file that has any is the newest. A source without one is left out.
    """
    out = {}
    for source in sources:
        for path in sorted((raw / source).glob("*.jsonl"), reverse=True):
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            if lines:
                fetched = datetime.fromisoformat(json.loads(lines[-1])["fetched_at"])
                out[source] = fetched.replace(microsecond=0)
                break
    return out


def check(now: datetime, raw: Path = RAW, db: Path = paths.NEWS_DB) -> Freshness:
    collected = newest_collected(raw)
    with NewsStore(db) as store:
        # a mark, where there is one, says how far the archive was imported
        imported = store.newest_fetched() | store.import_marks()
    return judge(collected, imported, now)


def import_directory(
    directory: Path, store: NewsStore, raw: Path = RAW
) -> list[tuple[Path, ImportResult]]:
    """Load every source's archived records under `directory`; the store's clusters are not rebuilt.

    Importing the collected archive `raw` also marks how far it was imported.
    """
    marks = newest_collected(directory) if directory.resolve() == raw.resolve() else {}
    results = [(directory / m.SOURCE, m.import_archive(directory, store)) for m in (yahoo, finnhub)]
    store.mark_imported(marks)
    return results


def describe(folder: Path, result: ImportResult) -> str:
    return (
        f"{folder}: {result.records} records, {result.inserted} new, "
        f"{result.skipped} known, {result.dropped} dropped"
    )


def import_collected(raw: Path = RAW, db: Path = paths.NEWS_DB) -> str:
    """`sluice news import` for the collected archive only; one line on what it added."""
    with NewsStore(db) as store:
        results = import_directory(raw, store, raw)
        store.rebuild_clusters()
    new = sum(result.inserted for _, result in results)
    return f"Imported {new} new news items from {raw}."
