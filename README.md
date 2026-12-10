# Aquis PoC · Five-Stock News Sentiment

Dashboard for the **Web-Based Market Manipulation Intelligence PoC** (Aquis Exchange), with two parts:

- **News sentiment (live):** collects Finnhub company news for AMZN, AAPL, GOOGL, MSFT and INTC, scores every
  summary with **VADER** and **FinBERT**, and stores the results in SQLite/CSV.
- **LOBSTER order book (historical):** a rolling Z-score of one-minute mid-price returns for Amazon (AMZN) Level 1 data
  on 21 June 2012, with planted-anomaly tests. An optional extra analysis looks for cancellation patterns across five stocks.

> News sentiment is supporting intelligence only. It does not detect or prove market manipulation.

The news pipeline logic comes from `notebooks/Full3final_PoC_Aquis_HB-Copy1-2.ipynb` and is unchanged.
The AMZN Z-score analysis is in `notebooks/FullLOBSTER_AMZN_L1_Full.ipynb` and `backend/lobster_zscore.py`.
The optional five-stock cancellation analysis is in `notebooks/LOBSTER_Analysis_PoC.ipynb` and `backend/lobster.py`.

## How it fits together

```
Finnhub API ──► backend/pipeline.py ──► data/five_stock_news.db  (SQLite, full history)
               (VADER + FinBERT)    ├─► data/five_stock_sentiment_results.csv
                                    └─► docs/data/news.json      (what the dashboard reads)

docs/index.html  ◄── /api/news         when served by backend/server.py   (live mode)
                 ◄── data/news.json    when hosted on GitHub Pages         (published mode)
```

The dashboard works out which source is available by itself:

| Where it runs | Data comes from | How it updates |
|---|---|---|
| `uvicorn backend.server:app` (your laptop or a host) | `/api/news`, read live from SQLite | Polls every 30 s. The **Refresh now** button runs the pipeline on demand. |
| GitHub Pages | `docs/data/news.json` | GitHub Actions runs the pipeline every 6 h and commits new data. The page checks every 5 min. |

## LOBSTER: Amazon rolling Z-score (shown on the LOBSTER tab)

Same steps as `notebooks/FullLOBSTER_AMZN_L1_Full.ipynb`:

| Step | What happens |
|---|---|
| Load | `AMZN_2012-06-21_L1_cleaned.csv`, 09:30 to 16:00 (end excluded): 57,515 events |
| Group | One-minute intervals: last mid-price, mean spread, order removals (types 2, 3), executed shares (types 4, 5) |
| Returns | Percentage change of the minute-end mid-price |
| Z-score | (return − mean of the previous 10 returns) ÷ their standard deviation; flagged when abs(z) ≥ 3 |
| Tests | +1.0 pp at 10:15, then ±0.10 and ±0.25 pp at 10:15 and 15:15, each against the unchanged baseline |

Result for 21 June 2012: 379 evaluable minutes, 12 flagged (3.17%): 8 up and 4 down. The +1.0 pp test moved the score
from 0.03 to 13.68. 3 of the 8 smaller tests were caught.

```bash
python -m backend.lobster_zscore
```

This writes `docs/data/lobster_amzn.json`, which the dashboard reads.

- If `data/lobster/AMZN_2012-06-21_L1_cleaned.csv` is present, everything is recalculated from the CSV. The script also
  saves the three result CSVs to `data/lobster_results/`, and the dashboard draws interactive charts for all 390 minutes.
- If the CSV is not present, the numbers are read from the saved outputs of the notebook. The dashboard then shows the
  notebook's two chart images (`docs/assets/lobster/`) instead of interactive charts.

The GitHub Actions workflow re-runs it whenever the cleaned CSV is in `data/lobster/`.
Change `WINDOW`, `THRESHOLD` and the test settings at the top of `backend/lobster_zscore.py`.

## LOBSTER: five-stock cancellation patterns (optional)

1. Download the LOBSTER sample files for the five stocks (lobsterdata.com → Data samples). Use the **level 1** files:
   the level 10 order-book files can be bigger than GitHub's 100 MB file limit.
2. Unzip the CSV files into `data/lobster/`. File names look like
   `AMZN_2012-06-21_34200000_57600000_message_1.csv` and `AMZN_2012-06-21_34200000_57600000_orderbook_1.csv`.
3. Run either the notebook `notebooks/LOBSTER_Analysis_PoC.ipynb` or:
   ```bash
   python -m backend.lobster
   ```
   This writes `docs/data/lobster.json` (read by the dashboard's **LOBSTER order book** tab) and `data/lobster_results.db`.
4. Commit `docs/data/lobster.json`. You can also commit the CSVs: the GitHub Actions workflow re-runs the analysis whenever they are present.

What it measures for each stock:

| Measure | Meaning |
|---|---|
| Cancel ratio | Cancellations (types 2 and 3) ÷ new orders (type 1) |
| Order-to-trade | New orders ÷ executions (types 4 and 5) |
| Fast-cancel share | Orders deleted within 1 second of submission, matched by order ID |
| Flagged minutes | Minutes where cancellations or fast cancels are ≥ 3 standard deviations above that stock's daily average |
| Spread, mid-price, imbalance | From the best bid and ask (level 1) after each event |

The thresholds are `FAST_CANCEL_SECONDS` and `Z_THRESHOLD` at the top of `backend/lobster.py` (and in the notebook).
A flag means the activity was unusual, not that manipulation happened.

## Deploy on GitHub (Pages + Actions)

1. Create a new repository on GitHub and push this folder to it:
   ```bash
   git init
   git add .
   git commit -m "Aquis sentiment dashboard"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. Add your Finnhub key as a secret: **Settings → Secrets and variables → Actions → New repository secret**.
   Name it `FINNHUB_API_KEY`. Never commit the key to a file.
3. Turn on Pages: **Settings → Pages → Build and deployment → Deploy from a branch**, branch `main`, folder `/docs`.
4. Run the pipeline once: **Actions → Update sentiment data → Run workflow**.
   The first run takes about 5 minutes because it installs PyTorch and downloads FinBERT. Later runs use a cache.
5. Open `https://<you>.github.io/<repo>/`.

Until the first run finishes, the site shows starter data copied from the notebook. That text is shortened with "...".
The first run replaces it.

To change the schedule, edit the `cron` line in `.github/workflows/update-data.yml`.

## Run the live backend locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export FINNHUB_API_KEY=your_key
uvicorn backend.server:app --port 8000
```

Open http://localhost:8000 and press **Refresh now** to collect news.

Optional environment variables:

| Variable | Purpose |
|---|---|
| `AUTO_REFRESH_MINUTES` | Run the pipeline automatically every N minutes while the server runs. |
| `REFRESH_TOKEN` | Require this token before anyone can trigger a refresh (recommended on a public host). |
| `CORS_ORIGINS` | Comma-separated sites allowed to call the API (default `*`). |
| `MAX_ARTICLES`, `DAYS_BACK` | Articles per stock (default 5) and look-back days (default 7). |

### Hosting the live backend (optional)

GitHub Pages can only host static files, so it cannot run the Python API. For a live API on the internet:

1. Deploy this repository to a Python host such as Render, Railway or Fly.io.
   Use the start command `uvicorn backend.server:app --host 0.0.0.0 --port $PORT` and set `FINNHUB_API_KEY` and `REFRESH_TOKEN`.
2. In `docs/index.html`, set `const API_BASE = "https://your-api-host";` and set `CORS_ORIGINS` on the host to your Pages address.

Free hosts usually wipe local files when they restart, so the SQLite history there is temporary.
The GitHub Actions copy in `data/` is the permanent record.

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | `{"ok": true}` |
| GET | `/api/news` | `{"meta": {...}, "articles": [...]}` |
| GET | `/api/lobster_amzn` | AMZN rolling Z-score results (from `docs/data/lobster_amzn.json`) |
| GET | `/api/lobster` | Five-stock cancellation results (from `docs/data/lobster.json`) |
| GET | `/api/status` | Whether a refresh is running, plus the last result or error |
| POST | `/api/refresh` | Starts the pipeline (header `X-Refresh-Token` if `REFRESH_TOKEN` is set) |

## Files

```
backend/pipeline.py            notebook pipeline as a script (python -m backend.pipeline)
backend/lobster_zscore.py      AMZN rolling Z-score analysis (python -m backend.lobster_zscore)
backend/lobster.py             five-stock cancellation analysis (python -m backend.lobster)
backend/server.py              FastAPI live API, also serves the dashboard
docs/index.html                dashboard (no build step, no external libraries)
docs/data/news.json            news data published for GitHub Pages
docs/data/lobster_amzn.json    AMZN Z-score results shown on the LOBSTER tab
docs/assets/lobster/           the notebook's two AMZN charts
docs/data/lobster.json         five-stock cancellation results (created when you run that analysis)
data/                          SQLite + CSV history (created by the first run)
data/lobster/                  put the LOBSTER CSV files here
notebooks/                     the news notebook and the two LOBSTER notebooks
.github/workflows/update-data.yml   scheduled pipeline
```
