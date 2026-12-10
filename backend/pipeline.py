"""
Five-stock Finnhub news sentiment pipeline.

This is the logic from Full3final_PoC_Aquis_HB-Copy1-2.ipynb turned into a script,
so it can run on a schedule (GitHub Actions) or on demand (backend/server.py).
The collection, VADER, FinBERT and storage steps work the same way as in the notebook.

Run it:
    FINNHUB_API_KEY=your_key python -m backend.pipeline
    python -m backend.pipeline --export-only     # rebuild docs/data/news.json from the database
"""

import argparse
import json
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "five_stock_news.db"
CSV_PATH = DATA_DIR / "five_stock_sentiment_results.csv"
WEB_JSON = ROOT / "docs" / "data" / "news.json"

TICKERS = ["AMZN", "AAPL", "GOOGL", "MSFT", "INTC"]
MAX_ARTICLES = int(os.getenv("MAX_ARTICLES", "5"))
DAYS_BACK = int(os.getenv("DAYS_BACK", "7"))
FINNHUB_URL = "https://finnhub.io/api/v1/company-news"
TABLE = "news_sentiment"


def log(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------- 1) collect
def collect_news(api_key, start_date, end_date):
    """Collect up to MAX_ARTICLES usable articles per ticker from Finnhub."""
    articles = []
    seen_urls = set()

    for ticker in TICKERS:
        log("\nCollecting news for:", ticker)
        params = {
            "symbol": ticker,
            "from": start_date.isoformat(),
            "to": end_date.isoformat(),
            "token": api_key,
        }
        try:
            response = requests.get(FINNHUB_URL, params=params, timeout=30)
            response.raise_for_status()
        except requests.RequestException as error:
            # Don't print the request URL: it contains the API key.
            status = getattr(getattr(error, "response", None), "status_code", "no response")
            raise RuntimeError(f"Could not collect news for {ticker} (HTTP {status}).") from None

        all_news = response.json()
        if not isinstance(all_news, list):
            raise RuntimeError(f"Unexpected news data for {ticker}.")

        selected = 0
        for item in all_news:
            if not isinstance(item, dict):
                continue

            headline = str(item.get("headline") or "").strip()
            summary = str(item.get("summary") or "").strip()
            article_url = str(item.get("url") or "").strip()

            if not headline or not summary or not article_url.startswith(("https://", "http://")):
                continue
            if article_url in seen_urls:
                continue

            timestamp = item.get("datetime")
            try:
                published = datetime.fromtimestamp(int(timestamp), timezone.utc).isoformat()
            except (TypeError, ValueError, OverflowError, OSError):
                published = ""

            articles.append({
                "ticker": ticker,
                "headline": headline,
                "summary": summary,
                "source": str(item.get("source") or "").strip(),
                "url": article_url,
                "published_utc": published,
            })
            seen_urls.add(article_url)
            selected += 1
            if selected >= MAX_ARTICLES:
                break

        log("Records returned:", len(all_news))
        log("Articles selected:", selected)

    news_df = pd.DataFrame(articles, columns=[
        "ticker", "headline", "summary", "source", "url", "published_utc"
    ])
    if news_df.empty:
        raise RuntimeError("No usable news articles were collected.")

    log("\nTotal articles collected:", len(news_df))
    return news_df


# ---------------------------------------------------------------- 2) prepare
def prepare(news_df):
    news_df = news_df[news_df["summary"].fillna("").str.strip() != ""].copy()
    if news_df.empty:
        raise ValueError("No usable summaries were found.")
    news_df["sentiment_text"] = news_df["summary"]
    news_df["text_type"] = "finnhub_summary"
    log("Summaries ready for analysis:", len(news_df))
    return news_df


# ---------------------------------------------------------------- 3) VADER
def vader_label(score):
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    else:
        return "neutral"


def run_vader(news_df):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    vader = SentimentIntensityAnalyzer()
    news_df["vader_score"] = [
        vader.polarity_scores(text)["compound"] for text in news_df["sentiment_text"]
    ]
    news_df["vader_label"] = news_df["vader_score"].apply(vader_label)
    return news_df


# ---------------------------------------------------------------- 4) FinBERT
_finbert = None


def get_finbert():
    """Load FinBERT once and reuse it (the server may run the pipeline many times)."""
    global _finbert
    if _finbert is None:
        from transformers import pipeline

        _finbert = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            top_k=None,
            device=-1,  # CPU
        )
    return _finbert


def run_finbert(news_df):
    finbert = get_finbert()
    predictions = finbert(
        news_df["sentiment_text"].tolist(),
        truncation=True,
        batch_size=5,
    )

    finbert_labels, finbert_confidences = [], []
    for result in predictions:
        top_prediction = max(result, key=lambda choice: choice["score"])
        finbert_labels.append(top_prediction["label"].lower())
        finbert_confidences.append(round(top_prediction["score"], 3))

    news_df["finbert_label"] = finbert_labels
    news_df["finbert_confidence"] = finbert_confidences
    news_df["models_agree"] = news_df["vader_label"] == news_df["finbert_label"]
    return news_df


# ---------------------------------------------------------------- 5) store
def save(news_df):
    """Add new articles to SQLite and the CSV, keeping the first copy of each ticker + URL."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        try:
            old_news = pd.read_sql_query(f"SELECT * FROM {TABLE}", connection)
        except pd.errors.DatabaseError:
            old_news = pd.DataFrame(columns=news_df.columns)

        all_news = pd.concat([old_news, news_df], ignore_index=True)
        all_news = all_news.drop_duplicates(subset=["ticker", "url"], keep="first")
        all_news.to_sql(TABLE, connection, if_exists="replace", index=False)

    all_news.to_csv(CSV_PATH, index=False)
    log("Total articles saved:", len(all_news))
    return all_news


def load_store():
    """Read every saved article. Returns an empty table if nothing is saved yet."""
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as connection:
        try:
            return pd.read_sql_query(f"SELECT * FROM {TABLE}", connection)
        except pd.errors.DatabaseError:
            return pd.DataFrame()


# ---------------------------------------------------------------- web export
def to_payload(all_news, source):
    """Shape the saved articles the way the front end reads them (same for the API and news.json)."""
    df = all_news.copy()
    if "collected_at" not in df.columns:
        df["collected_at"] = ""
    df = df.astype(object).where(pd.notna(df), None)
    articles = df.to_dict(orient="records")

    # Count articles per run. Rows saved before run tracking have no collected_at.
    run_counts = df["collected_at"].fillna("").astype(str).replace("None", "").value_counts()
    run_list = sorted(
        [{"collected_at": k, "count": int(v)} for k, v in run_counts.items()],
        key=lambda r: r["collected_at"], reverse=True,
    )
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source,
            "tickers": TICKERS,
            "total_articles": len(articles),
            "runs": run_list,
        },
        "articles": articles,
    }


def export_web(all_news=None, source="github-actions"):
    if all_news is None:
        all_news = load_store()
    payload = to_payload(all_news, source)
    WEB_JSON.parent.mkdir(parents=True, exist_ok=True)
    WEB_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("Front-end data written:", WEB_JSON.relative_to(ROOT), f"({payload['meta']['total_articles']} articles)")
    return payload


# ---------------------------------------------------------------- full run
def run(api_key=None, source="github-actions", export=True):
    api_key = (api_key or os.getenv("FINNHUB_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("No Finnhub API key. Set the FINNHUB_API_KEY environment variable.")

    end_date = date.today()
    start_date = end_date - timedelta(days=DAYS_BACK)
    log("Stocks:", TICKERS)
    log("Articles per stock:", MAX_ARTICLES)
    log("Date range:", start_date, "to", end_date)

    news_df = collect_news(api_key, start_date, end_date)
    news_df = prepare(news_df)
    news_df = run_vader(news_df)
    news_df = run_finbert(news_df)

    # Tag this batch so the front end can show each run separately.
    news_df["collected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    all_news = save(news_df)
    if export:
        export_web(all_news, source)

    agree = int(news_df["models_agree"].sum())
    return {
        "collected": len(news_df),
        "agree": agree,
        "total_saved": len(all_news),
        "collected_at": news_df["collected_at"].iloc[0],
    }


def main():
    parser = argparse.ArgumentParser(description="Five-stock Finnhub sentiment pipeline")
    parser.add_argument("--export-only", action="store_true", help="only rebuild docs/data/news.json")
    args = parser.parse_args()
    try:
        if args.export_only:
            export_web()
        else:
            result = run()
            log(f"\nDone: {result['collected']} new articles, models agree on {result['agree']}.")
    except Exception as error:  # clear message in the Actions log, non-zero exit
        log("Pipeline failed:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
