# sluice

A multi-model council for equity research. Three analysts fetch point-in-time
data through tools and write cited reports; models from several makers each
weigh three scenarios for the stock on those reports; code pools them; a Claude
chair gives the rating.

This is a research and decision-support tool. It does not place orders, and
nothing here is financial advice.

> sluice keeps only the council and the data it needs. The research project it
> came from (per-item news scoring, learned weights, sizing in code, portfolio
> backtests, guarded self-improvement, and the one evaluation on a sealed test
> period) is kept at the tag [`research-final`](https://github.com/rocky-xyz/sluice/tree/research-final);
> see Background.

## How a run works

![sluice council: sources, point-in-time stores, the price bands, three tool-using analysts, three members weighing scenarios, code pooling, a Claude chair, and what a run leaves](assets/council.svg)

The diagram is plain SVG (`assets/council.svg`).

- **Bands.** The scenarios are the stock's excess return over SPY from the next
  open to ten trading days later landing above, inside or below ±0.43 × a robust
  scale (1.4826 × MAD) of its own trailing ten-day excess returns. A stock with
  fewer than 200 such returns (about a year of prices) is refused before any
  model is called, and so is SPY itself.
- **Analysts.** Each gets only its own tools (`get_indicators`,
  `get_price_history`, `search_news`, `get_fundamentals`), at most six calls,
  and every tool answers only with what was published before the decision time.
  A report must cite the ids its tools returned; one that cites anything else,
  or nothing, is sent back with the reason.
- **Members.** Each sees the three reports and the bands, never the sources or
  the other members, and answers with a probability, drivers (cited) and what
  would show it is not happening, for each scenario. Answers that do not add
  up, fall outside the allowed range or cite an unknown id are asked again.
- **Pool.** Code takes the per-scenario median, renormalised, and the mean
  pairwise total-variation distance between members as their disagreement
  (low, medium, high).
- **Chair.** Gives a five-step rating (buy to sell) with a confidence, cited
  evidence, what the members agree on, where they differ and what to watch.

The council runs only for a decision made now. Its members were trained after
the period this project's backtests used, so a backtest would leak the future;
the report says it is not backtested. Each successful run adds one line to
`data/local/council/archive.jsonl`, to score its probabilities once the ten days
are over.

## Design rules

- **Point-in-time.** The analysts' tools return only what was published before
  the decision time; a day's price bar counts only once its session has closed.
- **Everything is cached.** Every model call is cached in
  `data/local/llm_cache.db` and each run is checkpointed in
  `data/local/checkpoints.db`, so a run that broke off resumes where it stopped
  and a finished one costs nothing to show again.
- **Configs are versioned.** Models, prompts and limits live in `configs/`, one
  file per version; a run's id carries a hash of its config.
- **The LLMs only extract and weigh information.** Nothing here sizes positions.

## Layout

```
sluice/
  agents/        the council: tools, tool loop, analysts, members, pooling, chair, LLM client
  session/       the terminal session: welcome, questions, live panel, report
  news/          collection, storage, deduplication, import from the raw archive
  prices/        daily bars from Yahoo, stored point-in-time
  fundamentals/  quarterly statements from Alpha Vantage, archived as fetched
configs/         council/ and pipeline/v3.toml, one file per version
tests/
```

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
uv tool install git+https://github.com/rocky-xyz/sluice
sluice init      # asks for the API keys, checks them and saves them
sluice           # in a terminal: a ticker, analysed now by the council
```

If the shell cannot find `sluice`, run `uv tool update-shell` and open a new
terminal.

| Key | Needed | For |
|---|---|---|
| `DEEPSEEK_API_KEY` | yes | the analysts and one member |
| `OPENROUTER_API_KEY` | yes | the Gemini and Qwen members |
| `ANTHROPIC_API_KEY` | yes | the Claude chair |
| `FINNHUB_API_KEY` | no | two weeks of news; without it only Yahoo's latest items |
| `ALPHA_VANTAGE_API_KEY` | no | quarterly statements; without it the fundamentals analyst has none |

`sluice init` checks each key with a request that generates nothing, except
Alpha Vantage's, whose free key allows only 25 calls a day. A key that cannot be
checked, for example offline, is saved all the same. Run it again to change a
key; Enter keeps the one already set. Keys set in the environment win over the
saved ones.

Everything sluice stores is in `~/.sluice`: the keys in `.env`, readable by you
only, and the data under `data/`. Set `SLUICE_HOME` to keep it elsewhere. Run
from the top of a source checkout, sluice uses the checkout itself, and its
`configs/`. Data paths in this README are relative to that directory.

## Usage

```bash
sluice                                   # in a terminal: a ticker, analysed now by the council
sluice init                              # set or check the API keys
sluice --version
sluice news collect                      # fetch recent Yahoo Finance news for the universe
sluice news collect --tickers NVDA,AMD   # or for chosen tickers
sluice news collect --source all         # Yahoo Finance and Finnhub (needs FINNHUB_API_KEY)
sluice news import                       # rebuild the store from the raw archive
sluice fundamentals fetch                # quarterly statements from Alpha Vantage (resumable; 25 calls a day)
sluice council run                       # checks and the estimate for the 11 companies; --yes runs them
sluice council score                     # score archived runs whose ten days are over (calls no model)
```

`sluice` on its own shows a welcome page, asks for a ticker, summarises the
council it will run (`configs/council/CURRENT`) with an estimate of its cost,
and asks to confirm. Without one of the three keys it names what is missing and
stops; outside a terminal it only prints the help. The estimate is the mean
cost of this council version's archived runs, or assumed token counts before
there are any; a run costs about $0.12 to $0.16 (December 2026).

Each run fetches its ticker's own news (see Data). With a collection repository
in `data/`, it also checks first that the news store is fresh. When `data/raw/`
holds news the store lacks, it offers to import it on the spot (about ten
seconds). When the newest collected news is more than a
day old, it says so with the command to run
(`git -C data pull && sluice news import`; it never runs git itself) and asks
"Run anyway?", defaulting to no.

While the run goes, a live panel shows each step's status and time, every model
call with its tokens, the latest finished output, and a footer with calls,
tokens, elapsed time and the dollars spent so far (DeepSeek at its peak or
off-peak price by the hour in Beijing, cached answers free). A terminal smaller
than 80x24 gets one line per event instead. Afterwards it prints the run and the
gaps in its data, the analysts' reports, the members' scenarios and the chair's
rating, and saves the full state as JSON under `data/local/sessions/`.

## Scoring the council

The council cannot be backtested, so it is tested forward: every successful run
is archived, and `sluice council score` scores the runs whose window has
closed, from the archive and stored prices alone. The outcome is measured as
the bands are: the log excess return over SPY from the open after the decision
to the tenth session's close, and which band it lands in. Each run is scored
for the pooled view, each member and two baselines that use no model: one third
each, and a normal distribution with the spread of the stock's last 20 daily
excess returns, which is the bar to beat. The main measure is the ranked
probability score (RPS, lower is better; it treats down < base < up as ordered),
with the log score next to it. A forecaster's edge over the volatility baseline
comes with a 90% interval from redrawing whole decision days, since stocks
decided on one day share that day's market; with fewer than 20 decision days
the report says the numbers are noise. The chair's rating is checked for
direction (buy and overweight are right when the stock beats SPY, underweight
and sell when it trails; hold is not counted). The report is printed and
written to `data/local/council/scores.md`; runs whose window is still open are
listed with the time they can be scored.

Only runs made on a schedule count. A run made because something happened says
how the council does on such days, not on ordinary ones, so the archive keeps
each run's origin: `scheduled` for `sluice council run --scheduled`, `on_demand`
for everything else. The report gives the scheduled runs first, as the forward
test, and the on-demand ones apart, marked as a biased sample; the two are never
added up. sluice records what you say and cannot tell whether a run really was on
schedule: use `--scheduled` only for days fixed beforehand.

`sluice council run` makes those runs regular: it decides every ticker (by
default the 11 companies) as of one moment, so they share a decision day.
Before any model is asked it refuses to start during the New York session,
on collected news more than a day old, on a ticker without the price history its bands
need, or on statements whose latest quarter ended more than 152 days ago
(92 for the report, 60 for the vendor), naming the command that fixes it.
Collected news not yet in the store is imported first. Without `--yes` it
only prints the checks and the estimate. Each run is saved and archived as an
interactive one is; one that fails leaves the others alone, and the command
to rerun only those is printed at the end.

A schedule for the forward test: every fifth trading day, after the US close
(Beijing morning, before 9 when DeepSeek is off-peak),

```bash
git -C data pull && sluice news import   # only with a collection repository
sluice council run --scheduled         # look at the checks and the estimate
sluice council run --scheduled --yes   # about $0.15 a ticker
```

for about three months, then `sluice council score` once the last windows
have closed.

## Data

`news collect` adds new items to `data/news.db` and archives the raw vendor
responses as JSONL. `news import` loads archived items from every source into
the store, so the database can always be rebuilt. Reprints (same headline within
12 hours) are grouped: a search returns each story once, with a reprint count as
of the decision time, its publisher when known, and the trading session it was
published in (pre-market, regular, post-market or closed, from the NYSE
calendar). Scheduled collection runs in a separate private data repository,
cloned to `data/`; sluice works without it. Items collected by hand are archived
under `data/local/` so they never conflict with it.

A run first collects the ticker's news from Yahoo Finance, then its Finnhub news
over the news analyst's window (one request a day, about 15 seconds; needs
`FINNHUB_API_KEY`). Finnhub is skipped only when Yahoo answered and the scheduled
collection covers the ticker, with Finnhub news from the last 24 hours. What could not be collected is reported as a gap and
the run goes on with what is stored. A ticker outside the studied universe is
marked as having no backtest evidence.

Daily prices come from Yahoo Finance and are kept in `data/local/prices.db`; a
ticker is fetched the first time it is needed. From them the code computes
ratio-only indicators (trailing and excess returns, volatility, distance from
moving averages, RSI, relative volume); no price level is shown to a model.

Quarterly statements come from Alpha Vantage (`ALPHA_VANTAGE_API_KEY`) and are
kept as the vendor sent them under `data/local/raw/alphavantage/`. The free key
allows 25 calls a day and a ticker takes three, so `fundamentals fetch` stops at
the limit and continues the next day; a run fetches a ticker's statements only
when none are stored. A quarter counts as published 60 days after it ends. The
fundamentals tool gives revenue, margins, net income and free cash flow, each
with its change from a year earlier, and, for companies that report in dollars,
price-to-earnings and price-to-sales over four quarters. The statements are the
vendor's current version: a later restatement of an old quarter is not undone.
A quarter stored more than 120 days after the one before may add up several
quarters (a newly listed company's first report can), so it keeps its own
figures but gets no year-on-year change, is not the base for one a year later,
and is left out of the four-quarter valuation.

## Development

```bash
git clone https://github.com/rocky-xyz/sluice.git
cd sluice
uv sync            # creates .venv from uv.lock, including the dev tools
uv run ruff check .
uv run pytest -q   # tests marked `integration` are skipped by default
```

In the checkout, run commands with `uv run` (for example `uv run sluice init`),
or activate the environment once with `source .venv/bin/activate`.

## Background

At the tag `research-final`, sluice is a full research pipeline: news scored item by item with
Jev, source and event-type weights fitted from event studies, a bull/bear
debate and a research manager, position sizing in code, walk-forward portfolio
backtests, and an evolution loop whose changes pass a gate only if they beat
run-to-run noise. Its one evaluation on a sealed test period (50 trading days,
11 stocks) found that the LLM ratings ranked stocks no better than chance
(Spearman −0.05 to −0.16 against the next ten days' excess return), while plain
volatility scaling, ignoring the ratings, was the best strategy; with so few
days every difference was within noise. The council was added after that
evaluation, for decisions made now; it has not been backtested and cannot be.
The current version keeps it alone, with the analysts' tool loop it runs on.

## Acknowledgements

Parallel analysts that hand their reports to a decision maker follow the
architecture of [TradingAgents](https://github.com/TauricResearch/TradingAgents).
No code or prompts are copied from it; it is used only as an architectural
reference.

## License

[MIT](LICENSE)
