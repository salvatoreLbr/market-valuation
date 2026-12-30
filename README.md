# market-valuation

A Streamlit web app and CLI for valuing listed stocks:

- **fair value** from a DCF with Monte Carlo simulated revenues;
- **backtests of technical trading strategies**: RSI, MFI, return distribution and Elliott waves.

Data comes from Yahoo Finance (through `yahooquery`) and from Damodaran's datasets (Excel files in `market_info/`). Results are stored in PostgreSQL through SQLAlchemy.

> This is a personal analysis tool, not financial advice: backtest results do
> not guarantee future returns.

The web app's interface is in Italian.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Database](#database)
- [Usage](#usage)
- [Methodology](#methodology)
- [Architecture](#architecture)
- [Development](#development)
- [Project status and known limitations](#project-status-and-known-limitations)
- [License](#license)

## Features

**Web app (Streamlit)**

- Home and public pages: list of the available analyses and their results
  (fair value, technical backtests, quantitative strategies).
- Login and sign-up, with passwords stored as bcrypt hashes.
- For registered users:
  - ticker search;
  - stock and index detail pages;
  - market overview;
  - personal lists of favourite stocks (watchlists);
  - immediate signal updates with the saved backtest parameters;
  - parameter recalculation and analysis of new tickers (a few seconds per ticker).

Analyses and parameters are shared: for each ticker, the latest saved analysis applies, whichever user ran it. Lists are personal.

**CLI (`company`)**

- Company information, balance sheet, income statement and cash flow.
- Fair value calculation.
- Backtest of a single strategy, or of all strategies on a ticker.
- Update of the saved strategies.

**Batch**

- `batch_backtest.py`: backtests all strategies on a basket of stocks and tracks progress in the database.

## Requirements

- Python 3.14, managed with [uv](https://docs.astral.sh/uv/).
- PostgreSQL for a shared deployment. Without any configuration the app uses a local SQLite database (see [Configuration](#configuration)); Alembic migrations are PostgreSQL-only.
- Internet access for Yahoo Finance.

## Installation

```bash
git clone <repo-url>
cd market-valuation
uv sync            # creates .venv and installs dependencies and the dev group
```

## Configuration

All secrets are read from `.streamlit/secrets.toml`, or from Streamlit Cloud secrets, through `config.get_config()`. Reading is *lazy*: importing the package reads no secrets and opens no connections.

Example of `.streamlit/secrets.toml` (the file is in `.gitignore` and must never be committed):

```toml
[db]
DATABASE_SERVER = "host:5432"
DATABASE_NAME = "market_valuation"
DATABASE_USER = "user"
DATABASE_PSW = "password"

[login]
ROUNDS = 12        # bcrypt cost (optional, default 12)
```

These values build the URL `postgresql+psycopg2://USER:PSW@SERVER/NAME`. The driver is explicit because SQLAlchemy 2.1 would use psycopg 3, which is not installed, for a `postgresql://` URL without a driver. `.streamlit/secrets.toml` is looked up in the folder the command is run from (or in `~/.streamlit/`), so run the web app, CLI and batch from the repository root.

**Which database is used.** On first access, the application picks, in this order:

1. the URL in the `MV_DATABASE_URL` environment variable, if set;
2. the PostgreSQL database configured in the `[db]` section of `secrets.toml`;
3. otherwise a **local SQLite database**, `local_market_valuation.db`, created with all its tables in the folder the command is run from.

With the local database, the CLI and the web app work right away, with no configuration. The database starts empty, so sign up before logging in to the web app. The file is excluded from git (`*.db`).

> The `Config` object holds credentials: never print or log it.

## Database

Main tables (`db/models.py`):

| Table | Contents |
|---|---|
| `Users` | users, password hash and role (`user` / `admin`) |
| `StocksSimulationEV`, `DataSimulationEV` | fair value (DCF + Monte Carlo) and yearly data |
| `StocksSimulationRSIMFI` | best RSI/MFI combination per ticker |
| `StocksSimulationRetDistribution` | return distribution strategy |
| `StocksSimulationElliottWaves` | Elliott wave strategy |
| `Trades` | simulated trades of each strategy |
| `StocksAnalytics`, `Lists`, `Watchlist`, `BatchProcess` | stock records, watchlists and batch progress |

**New database.** Alembic migrations modify an existing schema: the chain does not create the tables. To start from scratch:

```bash
uv run python -c "from market_valuation.db.main import init_db; init_db()"
uv run alembic stamp head
```

**Schema changes.** The schema is changed only through migrations:

```bash
uv run alembic revision --autogenerate -m "description"
uv run alembic upgrade head
```

Alembic reads the URL from the `MV_DATABASE_URL` environment variable (a `postgresql://` URL is converted to `postgresql+psycopg2://`) or, if missing, from `get_config()`. Never write the URL in `alembic.ini`.

```bash
MV_DATABASE_URL="postgresql://user:password@host/db" uv run alembic current
```

## Usage

### Web app

```bash
make webapp        # streamlit run src/market_valuation/app.py
```

### CLI

The `company` command is defined in `pyproject.toml` and runs with `uv run company <command>`.

| Command | Description |
|---|---|
| `find_ticker COMPANY [COUNTRY]` | find a company's ticker |
| `get_info TICKER` | general information |
| `get_balance_sheet TICKER [--detail/--no-detail] [--currency]` | balance sheet |
| `get_income_statement TICKER [...]` | income statement |
| `get_cashflow TICKER [--currency]` | cash flow statement |
| `fair_value TICKER` | fair value with DCF and Monte Carlo |
| `backtest TICKER --indicator rsi-mfi\|ret\|elliott-waves` | backtest of one strategy (full grid), saved to the database |
| `backtest_all TICKER` | fair value and all strategies |
| `rsi_mfi TICKER DAYS BUY_LEVEL SELL_LEVEL [PERIOD] [INTERVAL]` | a single RSI/MFI combination, with a chart in `output/` |
| `ret TICKER BUY_LEVEL SELL_LEVEL --buy-frequency ... --sell-frequency ...` | a single combination of the return distribution strategy |
| `elliott_waves TICKER [WINDOW] [PERC_WAVE_2] [PERC_WAVE_4] [--horizon-distr]` | a single Elliott wave combination |
| `update_all_strategies USER_ID TICKER` | recompute the saved strategies with their best parameters |

The frequencies of `ret` are in Italian: `GIORNALIERA` (daily), `SETTIMANALE` (weekly), `MENSILE` (monthly), `TRIMESTRALE` (quarterly) and `ANNUALE` (yearly).

Examples:

```bash
uv run company find_ticker "Ferrari" Italy
uv run company fair_value RACE.MI
uv run company backtest ENI.MI --indicator elliott-waves
uv run company elliott_waves ISP.MI 10 0.4 0.2 --horizon-distr weekly
```

### Batch

```bash
uv run python -m market_valuation.batch_backtest
```

The list of stocks (`STOCKS_LIST`) is defined in the module; the batch date is the current day. Stocks already processed that day are skipped (`BatchProcess` table).

## Methodology

Modelling choices are documented in the module docstrings. In short:

### Fair value (DCF + Monte Carlo)

- **Revenues** simulated with a geometric Brownian motion:
  - yearly steps over 3 years;
  - drift = mean growth of the valid (positive) revenues;
  - sigma = annual volatility of the stock price;
  - fixed seed (`DEFAULT_SEED`).
- **Cash flows:** FCFF = NOPAT + depreciation − capex − ΔNWC, with NOPAT = EBIT − taxes on positive EBIT. Ratios to revenues are computed year by year, excluding invalid years.
- **Rates:**
  - WACC with after-tax cost of debt, equity at market value and financial debt;
  - CAPM with the risk-free rate from the 10-year US Treasury yield (`^TNX`, 4% fallback) and Damodaran's equity risk premium by country.
- **Terminal value:** TV = NOPAT_n / WACC, assuming that new investments return exactly the WACC.
- **Price:** price = (EV − net debt) / shares. With fewer than 3 valid years, the historical EV is not computed.
- **P/E heuristic** with a benchmark of 20.

### Common backtest conventions

- Signals are observed at the close of t−1 and executed on day t.
- Entry at the `high` and exit at the `low` (conservative execution). Buy & hold runs from the first `high` to the last `low`.
- A position still open at the end of the series is valued at the last `low`.
- Long only, one position at a time. If a buy and a sell fall on the same day, no trade is made (with one exception for Elliott waves, see below).
- **Transaction costs:** every buy and every sell costs 0.1% of the traded value (`TRANSACTION_COST_RATE`). Buy & hold pays only the entry, like any position still open.
- **Out-of-sample check:** parameters are chosen on the first 70% of the price history (`TRAIN_FRACTION`) and measured on the remaining 30%, starting with no position. Signal updates keep the parameters and the start date, so the check period grows with new prices.
- Both values are in `single_name/backtest_engine.py` and can be passed to `BackTesting`.
- No look-ahead: indicators and statistics use only data up to t−1. Returns are `C_t / C_{t-w} − 1`, with 252 trading days per year.

### Strategies

- **RSI / MFI:**
  - Wilder's RSI on close-to-close changes; MFI excluding neutral flows;
  - grid over the window and the buy and sell levels.
- **Return distribution:**
  - z-score of the period return (daily, weekly, monthly) against the distribution of past returns;
  - buy below the buy threshold, sell above the sell threshold.
- **Elliott waves** (`single_name/elliot_waves.py`):
  - alternating highs and lows, built in real time; an extreme counts only once confirmed, `window` sessions later;
  - impulse rules:
    - wave 2 does not fall below the start of wave 1;
    - wave 3 goes beyond the end of wave 1;
    - wave 4 does not overlap wave 1;
    - wave 5 goes beyond the end of wave 3;
    - wave 3 is never the shortest;
  - buy at the end of wave 2 and of wave 4, if the Monte Carlo probability of reaching the wave 3 / wave 5 target exceeds the threshold (horizon equal to the duration of wave 1);
  - sell at the end of wave 5, or when the wave count of the open position is invalidated;
  - exception: when a buy and a sell fall on the same day, the sell takes precedence.

Backtest grids are vectorized with numpy, with no process pools.

## Architecture

```
src/market_valuation/
├── app.py, pages/          # Streamlit web app (the only place using streamlit, plus config.get_config)
├── cli.py                  # click command `company`: parsing and printing
├── cmd_cli.py              # service layer shared by pages, CLI and batch
├── batch_backtest.py       # batch backtest on a basket of stocks
├── config.py               # Config (secrets), read lazily
├── progress.py             # progress and message callbacks (tqdm + UI)
├── chart.py                # plotly/matplotlib figures, no streamlit
├── company.py              # company model (financials, debt, risk-free rate…)
├── montecarlo_engine.py    # seeded geometric Brownian motion
├── auth/                   # authentication (bcrypt), no streamlit
├── db/                     # lazy engine, models, pydantic schemas, CRUD, Gateway
├── info_provider/          # Yahoo (with in-memory TTL cache) and Damodaran adapters
├── single_name/
│   ├── backtest_engine.py      # pure numpy kernels (RSI, MFI, z-score, trades)
│   ├── analysis_functions.py   # fundamental analysis and strategy wrappers
│   ├── backtesting_strategy.py # BackTesting orchestration (data → strategies → Gateway)
│   ├── elliot_waves.py         # Elliott wave strategy
│   └── utils.py                # result dataclasses
├── portfolio_management/   # portfolio management (not used by the app yet)
└── stats/                  # statistical analysis
```

Principles:

- **Computation separate from UI and database.** Computation code does not import streamlit or access the database:
  - progress goes through the callbacks in `progress.py`;
  - saving goes through the `Gateway` (`db/gateway.py`);
  - results are dataclasses.
- **No side effects on import.** The engine is created on the first `get_db()`, and tests can replace it with `db.database.set_engine`.
- **Network only through the cache.** Every Yahoo call goes through the `_fetch_*` functions of `info_provider/get_info_yahoo.py`, stored in a per-process in-memory TTL cache (no files on disk).
- **Database only through `db/crud.py`.** Code uses `get_table` with `filter_dict`, `get_latest`, `create_table` and `delete_record`, without loading whole tables.

## Development

| Purpose | Command |
|---|---|
| Environment | `uv sync` |
| Lint + format | `make lint` |
| Tests (no network) | `uv run pytest` |
| Integration tests (real Yahoo API) | `uv run pytest -m integration` |
| Tests of one module | `uv run pytest tests/test_single_name/test_backtest_engine.py` |
| Dependency security check | `make security-check` (pip-audit + pysentry) |

Project rules (details in [CLAUDE.md](CLAUDE.md), in Italian):

- **Variable names end with their type:** `prices_df`, `close_series`, `high_array`, `trade_list`, `params_dict`, `company_obj`…
- **New dependencies:** first check that numpy, pandas or scipy are not enough. Then run `uv add package==version` and `make security-check`; if vulnerabilities come up, the dependency is not added.
- **Unit tests without network:** synthetic data or fixtures only. Tests that use the network or a real database must be marked as integration.
- **Performance:** no Python loops over DataFrame rows; heavy computation belongs in `backtest_engine.py`, on numpy arrays.
- **Financial conventions:** not changed without discussion. If a formula departs from theory, the choice is documented in the docstring.
- **Language:** identifiers in English; text shown to users in Italian.
- **Git:** do not work on `main`. Never commit `secrets.toml`, `*.db`, `output/`, `temp/` or `.DS_Store`.

## Project status and known limitations

- **Results saved before December 2026 are not comparable.** After that month's refactor (backtest kernels, DCF, Elliott waves), new results differ from those saved earlier. Since the same month, returns are net of costs and parameters are chosen only on the first 70% of the history: the out-of-sample check is available after a new backtest. For Elliott waves, the wave 3 and wave 5 thresholds no longer exist (saved as `NULL`).
- **Technical debt:** the dictionaries saved by the strategies could become dataclasses with `to_record_dict()`.
- **Alembic migrations:** they work only on PostgreSQL.

## License

[MIT](LICENSE) © 2023 Salvatore Albore
