# sluice

A multi-agent equity research pipeline that scores every news item, learns how
much each source and event type should count, and turns the result into
position sizes with code rather than with an LLM.

This is a research and decision-support tool. It does not place orders, and
nothing here is financial advice.

> **Status: research prototype, evaluated.** Every roadmap step below is built
> and tested, and the one evaluation on the sealed test period has been run. The
> LLM ratings showed no stock-picking skill there either; plain volatility
> scaling was the only part that helped. See the results below.

## Why

Multi-agent LLM pipelines for stock research usually hand analysts a raw list of
headlines, filter noise with hand-picked thresholds, and stop at a rating. sluice
is built around the parts that are normally skipped:

- **Per-item news scoring.** Each news item is scored for relevance, stance,
  novelty, rumour and event type, instead of being summarised as free text.
- **Learned weights.** Source and event-type weights are fitted from
  point-in-time event studies, with shrinkage and uncertainty, not set by hand.
- **Sizing in code.** LLMs and the scorer only extract information. Position
  sizes come from a plain Python function: market regime, weighted signals,
  volatility scaling, caps.
- **Portfolio-level evaluation.** Walk-forward backtests with holdings, fills
  and costs, reported against buy-and-hold and index baselines.
- **Guarded self-improvement.** An LLM proposes config changes; a gate accepts
  one only if its validation gain exceeds run-to-run noise.

The goal is rigour, not a claim of profitability.

## Architecture

![sluice architecture: sources, point-in-time stores, the v3 agent pipeline with its tools, the multi-model council, the MCP server, code-only sizing, backtest, two-layer guarded evolution and configs](assets/Frame.png)

The diagram's source is `assets/architecture.svg`; it imports into Figma as
editable layers.

Not shown in the diagram:

- **Earlier pipeline versions.** The diagram shows v3, the current champion.
  v1 gets its data prefetched by code instead of through tools, with no
  follow-up round; v2 is v1 that also filters news by Jev relevance and gives
  the news analyst each source's track record and the news signal. The sealed
  test period was evaluated with v1.
- **Patterns (side study).** Candlestick rules on ten years of S&P 500 bars,
  tested against a baseline; a `get_patterns` tool is built but not offered to
  the analysts.

## Design rules

- **Point-in-time.** A feature may only use information published before the
  decision or news timestamp. Trades and labels start at the next open.
- **Everything is cached.** Every LLM and scorer call is cached, so changing
  weights, the sizing formula or the regime definition never triggers new calls.
- **Evolvable things live in `configs/`.** One file per version; every change
  is a diff that can be reverted.
- **Evaluation is frozen.** The evolution loop cannot change metrics or data
  splits. The test period is sealed and evaluated once.
- **Walk-forward only.** No shuffling across time.

## Layout

```
sluice/
  news/         collection, storage, deduplication, features, event study, weights
  prices/       daily bars from Yahoo, stored point-in-time
  fundamentals/ quarterly statements from Alpha Vantage, archived as fetched
  scoring/      versioned question specs, scorer client, score cache
  agents/       multi-agent pipeline: graph, state, roles, tools, tool loop, LLM client
  session/      the terminal session: welcome, questions, live panel, report
  patterns/     candlestick rules, pivots, weekly bars, event study, get_patterns
  sizing/       regime detection, weighting, position sizing, risk caps
  evaluation/   portfolio backtest, metrics, data splits, calibration (frozen)
  evolution/    proposer, gate, config store, experiment log
  mcp_server.py the MCP server: v3's data tools for outside agents, read-only
configs/        every evolvable parameter, one file per version
scripts/  tests/
```

## Install

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rocky-xyz/sluice.git
cd sluice
uv sync            # creates .venv from uv.lock, including the dev tools
```

The MCP SDK, needed only by `sluice mcp`, comes with `uv sync` (it is in the
dev group); an install without the dev tools gets it from the `mcp` extra
(`pip install 'sluice[mcp]'`).

Run commands with `uv run` (for example `uv run sluice --version`), or
activate the environment once with `source .venv/bin/activate`; the examples
below assume it is active.

## Usage

```bash
sluice                                   # in a terminal: a ticker, analysed now by the multi-model council (or the champion config)
sluice --dev                             # the same, plus backtesting a past close and picking or building a config
sluice --version
sluice news collect                      # fetch recent Yahoo Finance news for the universe
sluice news collect --tickers NVDA,AMD   # or for chosen tickers
sluice news collect --source all         # Yahoo Finance and Finnhub (needs FINNHUB_API_KEY)
sluice news backfill                     # archive a year of Finnhub company news (resumable)
sluice news resolve-links                # record where Finnhub's article links lead (resumable)
sluice news resolve-publishers           # read the publisher named on Yahoo-hosted article pages (resumable)
sluice news import                       # rebuild the store from the raw archive
sluice news fit-weights                  # fit and save one source/event-type weight table per month
sluice fundamentals fetch                # quarterly statements from Alpha Vantage (resumable; 25 calls a day)
sluice batch                             # backtest the universe on every tenth trading day (resumable)
sluice batch --config v2                 # the same with weighted news (needs TYPESAFE_API_KEY and fit-weights)
sluice score                             # score stored news with Jev (needs TYPESAFE_API_KEY; resumable)
sluice evaluate                          # portfolio backtest of v1 and v2 ratings on the validation period
sluice evaluate --sizing v1              # the same, plus the sizing formula and its controls
sluice evaluate --final test_1           # the one evaluation of the sealed test period: champion vs every baseline
sluice score-reports                     # Jev's stance on each analyst report of the validation runs
sluice evolve seed                       # log the sizing configs already seen; put the two controls through the gate
sluice evolve try --set k=0.3           # one hand-written sizing change through the gate (uses a trial)
sluice evolve propose --dry-run          # ask the LLM proposer for one sizing change, without using a trial
sluice evolve propose                    # the same, then put it through the gate (needs DEEPSEEK_API_KEY)
sluice evolve status                     # champion, trials left, experiment log
sluice evolve rollback v1                # point the champion back at an older sizing version
sluice evolve screen --set tools.max_calls=4         # estimate a pipeline change's screen; add --yes to run it
sluice evolve screen --prompt news_analyst=new.txt   # the same for one role's whole prompt
sluice evolve full --set tools.max_calls=4 --yes     # full validation run of a screened change
sluice evolve pipeline-status                        # pipeline champion, screens and full evaluations left
sluice evolve propose-pipeline                       # ask the LLM for one pipeline change; screen it with --proposal
sluice patterns universe                 # read today's S&P 500 once into configs/universe/ (pattern study)
sluice patterns fetch                    # ten years of daily bars for it, in a store of its own (resumable)
sluice patterns review                   # a page of examples of each pattern, to judge the definitions by eye
sluice patterns study                    # label every pattern event, fit one statistics table per month (walk-forward)
sluice mcp                               # serve the local data to MCP clients over stdio, read-only
```

`news collect` adds new items to `data/news.db` and archives the raw vendor
responses as JSONL. `news backfill` archives history from Finnhub, one ticker
and one day per request, and resumes where it stopped. `news resolve-links`
follows Finnhub's redirect links to learn the original address, and with it the
publisher, of articles that Finnhub only attributes to an aggregator. For those
whose link lands back on a Yahoo page, `news resolve-publishers` reads the
publisher that page names in its metadata; it keeps only that name, not the
page. `news import` loads
archived items from every source into the store, so the database can always be
rebuilt. Reprints (same headline within 12 hours) are grouped: a query returns
each story once, with a reprint count as of the decision time, its publisher
when known, and the trading session it was published in (pre-market, regular,
post-market or closed, from the NYSE calendar). Scheduled
collection runs in a separate private data repository,
cloned to `data/`; items collected by hand are archived under `data/local/` so
they never conflict with it.

`sluice` on its own, in a terminal, is the way to run the pipeline for one
ticker (it needs `DEEPSEEK_API_KEY`). After a welcome page it asks for a ticker
and analyses it as of now with the pipeline champion (`configs/pipeline/CHAMPION`).
`sluice --dev` is for comparing methods: it also asks whether to decide now or at
a past close, and which config; "New..." in that list ticks analysts, market
indicators, debate depth and news weighting, and writes them as a new config
first. While the run goes, a live panel shows each step's
status and time, every model call with its tokens, the latest finished report,
and a footer with calls, tokens, elapsed time and the dollars spent so far:
DeepSeek at its peak or off-peak price by the hour in Beijing, Jev at its rate,
cached answers free. A terminal smaller than 80x24 gets one line per event
instead. Afterwards it prints the inputs, the analysts' reports, the debate and
the decision, and saves the full run state as JSON under `data/local/sessions/`.
Outside a terminal, `sluice` only prints the help.

Before a decision made now, `sluice` checks that the news store is fresh. When
the collection repository under `data/raw/` holds news the store lacks, it
offers to import it on the spot (about ten seconds). When the newest collected
news is more than a day old, it says so with the command to run
(`git -C data pull && sluice news import`; it never runs git itself) and asks
"Run anyway?", defaulting to no. Backtests read the news of their day and are
not checked.

**Multi-model council.** When `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` and
`ANTHROPIC_API_KEY` are all set, `sluice` asks whether to use the council
(`configs/council/CURRENT`) instead, with an estimate of its cost (the mean of
its archived runs, else assumed tokens). The council's prefetch and analysts are
those of the pipeline version it names. Then Gemini and Qwen (through
OpenRouter) and DeepSeek each give, on their own and without seeing the others,
the probability that the stock's excess return over SPY from the next open to
ten trading days later lands above, inside or below a band of ±0.43 × a robust
scale of its own trailing ten-day excess returns, with the drivers behind each
and what would show it is not happening. Code pools them (per-scenario median,
renormalised) and measures how far apart they are (mean pairwise total-variation
distance). A Claude chair that sees the members only as Member A, B and C gives
the usual rating with what they agree on, where they differ and what to watch.
There is no bull/bear debate. Other makers' models were trained after the
validation period began, so the council is offered only for a decision made now:
never in `sluice batch` or a `--dev` backtest, and not for SPY or a stock with
less than about a year of prices. The report is marked as not backtested; each
successful run also adds one line to `data/local/council/archive.jsonl` for
scoring the probabilities once the ten days are over. A run costs about $0.12
to $0.16 (December 2026). Without the keys, `sluice` runs the champion and says
which key is missing.

The pipeline itself: code fetches what was known at the
decision time; a market analyst, a news analyst and a fundamentals analyst each
write a report that cites its sources by id, side by side; a bullish and a
bearish debater argue from those reports for a configured number of rounds; and
a research manager gives a five-step rating with a confidence and an evidence
list. Only the analysts see the data. Answers that cite an id that was never
given, or that no report cites, are rejected and asked again. The pipeline
extracts and weighs information; it does not size positions.

A run at a past close is a backtest that decides at that trading day's close
and touches no network except the model. A run decided now is ad hoc: it
decides now, first collects the ticker's news from Yahoo Finance and, if none
are stored, its statements from Alpha Vantage (three calls), and uses the last
finished trading day's prices. A ticker outside the scheduled collection also
gets its Finnhub news over the analysts' news window (one request a day, about
15 seconds; needs `FINNHUB_API_KEY`), and so does any ticker when Yahoo fails. Both use the same graph, roles and config. A
ticker outside the studied universe is marked as having no backtest evidence. Model calls
are cached in `data/local/llm_cache.db` and each run is checkpointed, so
repeating a finished run costs nothing. Models, prompts and limits live in `configs/pipeline/`, one file per
version.

`batch` runs the backtest over a grid: by default the eleven companies of the
universe on every tenth trading day since 2026-01-02, four runs at a time. Runs
are independent of each other, so neither their order nor the number of workers
changes a result. Each run's full state is saved as JSON under
`data/local/runs/<config>-<digest>/<ticker>/`, next to a `ratings.jsonl` with
one line per run (rating, confidence, gaps, tokens). A finished run is never
paid for twice: rerunning the command resumes what broke off and returns the
rest from checkpoints. It refuses to start while statements or prices are
missing for a ticker, because such a run would finish with a gap and stay that
way.

Daily prices come from Yahoo Finance and are kept in `data/local/prices.db`; a
ticker is fetched the first time it is needed. A day's bar counts only once its
session has closed, so a run at the close of day T sees T's bar and nothing
later. From them the code computes ratio-only indicators (trailing and excess
returns, volatility, distance from moving averages, RSI, relative volume) for
the market analyst.

Quarterly statements come from Alpha Vantage (`ALPHA_VANTAGE_API_KEY`) and are
kept as the vendor sent them under `data/local/raw/alphavantage/`. The free key
allows 25 calls a day and a ticker takes three, so `fundamentals fetch` stops at
the limit and continues the next day; the pipeline itself only reads what is
stored. A quarter counts as published 60 days after it ends. The fundamentals
analyst gets the latest four such quarters (revenue, margins, net income, free
cash flow, each with its change from a year earlier) and, for companies that
report in dollars, price-to-earnings and price-to-sales over four quarters.
The statements are the vendor's current version: a later restatement of an old
quarter is not undone. A quarter stored more than 120 days after the one before
may add up several quarters (a newly listed company's first report can), so it
keeps its own figures but gets no year-on-year change, is not the base for one a
year later, and is left out of the four-quarter valuation; the report lists it
as a gap.

**MCP server.** `sluice mcp` lets an outside agent read the same point-in-time
data the v3 analysts get, through the
[Model Context Protocol](https://modelcontextprotocol.io) over stdio. It offers
`get_indicators`, `get_price_history`, `search_news` and `get_fundamentals`,
each with the v3 config's arguments and limits plus two required ones: `ticker`
and `as_of`, the decision time as an ISO 8601 time with a UTC offset, no later
than now. A call without them, or with an `as_of` in the future, is refused
before anything is read; a valid one goes to the very function the analysts
call, so the answer is the pipeline's word for word and holds nothing published
after `as_of`. The news and price stores are opened read-only, so SQLite refuses
any write, and nothing is fetched: the server only knows what earlier collection
and runs stored. Lines starting with "Server note:" follow the answer when the
ticker is outside the studied universe or the stores end before `as_of`. Start
it from the repository after `sluice news import` and a run that stored prices,
for example in Claude Code:

```bash
claude mcp add sluice -- uv run --directory /path/to/sluice sluice mcp
```

API keys are read from the environment or from a local `.env` file; see
`.env.example`. Further subcommands will be added as each roadmap step lands.

## Development

```bash
uv run ruff check .
uv run pytest -q   # tests marked `integration` are skipped by default
```

## Roadmap

- [x] Packaging and package skeleton
- [x] News store and daily collection (Yahoo Finance, Finnhub backfill)
- [x] Multi-agent pipeline skeleton
- [x] Per-item news scoring with Jev
- [x] News event study and learned source/event-type weights
- [x] Weighted news wired into the pipeline (v2): no better than unweighted (v1)
  on the validation period
- [x] Position sizing and portfolio backtest: volatility scaling is the one
  part that helped; the rating tilt adds noise, not skill
- [x] Evolution loop over sizing parameters: no change passed the gate
- [x] Agent harness (v3): analysts with tools and a follow-up round, with a
  two-stage gate for prompts and rules: v3 was not better than v1 (exploratory:
  the validation period had been looked at many times)
- [x] Candlestick pattern study (cuorou, harami, falling wedge) on the S&P 500:
  no pattern beat the baseline reliably; the tool is not wired in
- [x] The one evaluation on the sealed test period (see Results)
- [x] Multi-model council for decisions made now: three makers' models weigh
  three scenarios, a Claude chair rates; archived for scoring, not backtested
- [x] MCP server: pipeline v3's data tools for outside agents, read-only and
  point in time

## Results

The one evaluation on the sealed test period (decisions on 2026-08-10 to
2026-10-06, 50 trading days, 11 stocks, 3 repeats, 0.1% costs). The configuration
was fixed before it was opened: pipeline v1 (unweighted news) with sizing v1.

| Strategy | Sharpe (annualised) |
|---|---|
| Pipeline v1 + sizing formula, three repeats | −0.47 / −0.63 / −0.20 |
| Volatility scaling + exposure, ignoring the ratings | **+0.25** |
| Equal weight, rebalanced | +0.07 |
| Equal weight, bought once | −0.03 |
| SPY buy-and-hold | −0.25 |
| QQQ buy-and-hold | −0.18 |

- The ratings ranked stocks the wrong way round (Spearman −0.05 to −0.16 against
  the next ten days' excess return; stocks rated overweight then trailed SPY by
  3.4% on average). On the validation period they showed no skill either.
- Scaling each stock by its volatility, without any rating, was the best
  strategy on both periods.
- Fifty trading days is short: the standard error of an annualised Sharpe ratio
  is about 2.2, so every difference above is within noise.

The conclusion so far: in this setup, the LLM pipeline adds noise, not skill;
the parts written as plain code (point-in-time data, sizing, evaluation) are what
held up.

## Acknowledgements

The overall architecture (parallel analysts, a bull/bear debate and a final
decision) is inspired by
[TradingAgents](https://github.com/TauricResearch/TradingAgents). No code or
prompts are copied from it; it is used only as an architectural reference. It
was set up as an external baseline outside this repository, but to save cost it
is not run on the test period, and the final evaluation reports it as missing.

## License

[MIT](LICENSE)
