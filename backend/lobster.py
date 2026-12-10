"""
LOBSTER order-book analysis for the five stocks.

This takes the LOBSTER message and order-book files for AMZN, AAPL, GOOG, MSFT and INTC
and looks for unusual order activity that can be linked with manipulation such as
spoofing or layering: lots of orders that are cancelled quickly, high order-to-trade
ratios and minutes with a sudden spike in cancellations.

It works the same way as notebooks/LOBSTER_Analysis_PoC.ipynb.

Run it:
    python -m backend.lobster
The results go to docs/data/lobster.json (for the dashboard) and data/lobster_results.db.

The aim isn't to prove market manipulation, but to flag activity that would be worth
a closer look by a surveillance analyst.
"""

import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parent.parent

# I'm keeping the raw LOBSTER CSV files in this folder.
LOBSTER_DIR = ROOT / "data" / "lobster"

# This is where I'm saving the results.
DB_PATH = ROOT / "data" / "lobster_results.db"
WEB_JSON = ROOT / "docs" / "data" / "lobster.json"

# These are the five stocks in the LOBSTER sample files.
# LOBSTER uses GOOG for Google, while the news pipeline uses GOOGL.
TICKERS = ["AMZN", "AAPL", "GOOG", "MSFT", "INTC"]

# Normal trading hours in seconds after midnight (9:30 to 16:00).
MARKET_OPEN = 34200
MARKET_CLOSE = 57600

# An order cancelled within this many seconds counts as a "fast cancel".
FAST_CANCEL_SECONDS = 1.0

# A minute is flagged if its cancellations are this many standard deviations above the day's average.
Z_THRESHOLD = 3.0

# LOBSTER event types (from the LOBSTER documentation).
EVENT_TYPES = {
    1: "submission",
    2: "partial_cancel",
    3: "deletion",
    4: "execution_visible",
    5: "execution_hidden",
    6: "cross_trade",
    7: "trading_halt",
}

# The column names for LOBSTER message files.
MESSAGE_COLUMNS = ["time", "type", "order_id", "size", "price", "direction"]


def log(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------- 1) find the files
def find_files(ticker):
    """Find the message and order-book file for one ticker, e.g. AMZN_2012-06-21_34200000_57600000_message_10.csv"""
    messages = sorted(LOBSTER_DIR.glob(f"{ticker}_*_message_*.csv"))
    books = sorted(LOBSTER_DIR.glob(f"{ticker}_*_orderbook_*.csv"))
    if not messages or not books:
        return None
    message_file, book_file = messages[0], books[0]

    # I'm reading the trading date and the number of book levels from the file name.
    date_match = re.search(r"_(\d{4}-\d{2}-\d{2})_", message_file.name)
    level_match = re.search(r"_(\d+)\.csv$", book_file.name)
    return {
        "message": message_file,
        "orderbook": book_file,
        "date": date_match.group(1) if date_match else "",
        "level": int(level_match.group(1)) if level_match else 1,
    }


# ---------------------------------------------------------------- 2) load one stock
def load_stock(files):
    # LOBSTER files have no header row, so I'm adding the column names myself.
    messages = pd.read_csv(files["message"], header=None)
    messages = messages.iloc[:, :6]
    messages.columns = MESSAGE_COLUMNS

    # The order-book file has 4 columns per level: ask price, ask size, bid price, bid size.
    # I only need the best level (level 1), so I'm reading the first four columns.
    book = pd.read_csv(files["orderbook"], header=None, usecols=[0, 1, 2, 3])
    book.columns = ["ask_price", "ask_size", "bid_price", "bid_size"]

    # Each row in the message file matches the same row in the order-book file.
    if len(messages) != len(book):
        raise ValueError(f"Message and order-book files have different lengths ({len(messages)} vs {len(book)}).")

    df = pd.concat([messages, book], axis=1)

    # LOBSTER prices are stored as dollars x 10,000, so I'm converting them back to dollars.
    for column in ["price", "ask_price", "bid_price"]:
        df[column] = df[column] / 10000

    # LOBSTER uses very large or negative dummy prices when one side of the book is empty.
    # I'm treating those as missing.
    df.loc[(df["ask_price"] <= 0) | (df["ask_price"] >= 9999999), "ask_price"] = np.nan
    df.loc[(df["bid_price"] <= 0) | (df["bid_price"] >= 9999999), "bid_price"] = np.nan

    # I'm keeping only normal trading hours and removing trading-halt messages.
    df = df[(df["time"] >= MARKET_OPEN) & (df["time"] <= MARKET_CLOSE) & (df["type"] != 7)].copy()

    # I'm working out the spread, mid-price and order-book imbalance at the best level.
    df["spread"] = df["ask_price"] - df["bid_price"]
    df["mid_price"] = (df["ask_price"] + df["bid_price"]) / 2
    total_size = df["bid_size"] + df["ask_size"]
    df["imbalance"] = np.where(total_size > 0, (df["bid_size"] - df["ask_size"]) / total_size, np.nan)

    # I'm labelling each message with the minute it happened in (0 = 9:30).
    df["minute"] = ((df["time"] - MARKET_OPEN) // 60).astype(int).clip(upper=389)
    return df


# ---------------------------------------------------------------- 3) order lifetimes
def order_lifetimes(df):
    """How long each order lived between being submitted and fully deleted."""
    submitted = df[df["type"] == 1].groupby("order_id")["time"].first()
    deleted = df[df["type"] == 3].groupby("order_id")["time"].first()

    # I'm only keeping orders where I saw both the submission and the deletion.
    lifetimes = (deleted - submitted).dropna()
    lifetimes = lifetimes[lifetimes >= 0]
    return lifetimes, deleted


# ---------------------------------------------------------------- 4) summary for one stock
def summarise(df, lifetimes):
    submissions = int((df["type"] == 1).sum())
    cancellations = int(df["type"].isin([2, 3]).sum())
    executions = int(df["type"].isin([4, 5]).sum())
    fast_cancels = int((lifetimes < FAST_CANCEL_SECONDS).sum())

    executed = df[df["type"].isin([4, 5])]
    first_mid = df["mid_price"].dropna()

    return {
        "messages": int(len(df)),
        "submissions": submissions,
        "cancellations": cancellations,
        "executions": executions,
        # The share of submitted orders that were later cancelled.
        "cancel_ratio": round(cancellations / submissions, 3) if submissions else None,
        # How many orders were submitted for every trade.
        "order_to_trade": round(submissions / executions, 2) if executions else None,
        "fast_cancels": fast_cancels,
        # The share of submitted orders that were cancelled within FAST_CANCEL_SECONDS.
        "fast_cancel_share": round(fast_cancels / submissions, 3) if submissions else None,
        "median_order_life_s": round(float(lifetimes.median()), 3) if len(lifetimes) else None,
        "volume_traded": int(executed["size"].sum()),
        "vwap": round(float((executed["price"] * executed["size"]).sum() / executed["size"].sum()), 4) if len(executed) else None,
        "open_mid": round(float(first_mid.iloc[0]), 4) if len(first_mid) else None,
        "close_mid": round(float(first_mid.iloc[-1]), 4) if len(first_mid) else None,
        "avg_spread": round(float(df["spread"].mean()), 4),
        "avg_imbalance": round(float(df["imbalance"].mean()), 3),
    }


# ---------------------------------------------------------------- 5) minute-by-minute activity
def per_minute(df, lifetimes, deleted):
    # I'm counting each type of event in every minute of the trading day.
    is_execution = df["type"].isin([4, 5])
    counts = pd.DataFrame({
        "minute": df["minute"],
        "submissions": (df["type"] == 1).astype(int),
        "cancellations": df["type"].isin([2, 3]).astype(int),
        "executions": is_execution.astype(int),
        "volume": df["size"].where(is_execution, 0),
    }).groupby("minute").sum()

    grouped = df.groupby("minute")
    minutes = counts.join(pd.DataFrame({
        "mid_price": grouped["mid_price"].last(),
        "spread": grouped["spread"].mean(),
        "imbalance": grouped["imbalance"].mean(),
    })).reindex(range(390))

    # I'm counting fast cancels in the minute the order was deleted.
    fast_ids = lifetimes[lifetimes < FAST_CANCEL_SECONDS].index
    fast_times = deleted.loc[deleted.index.intersection(fast_ids)]
    fast_minutes = ((fast_times - MARKET_OPEN) // 60).astype(int).clip(0, 389)
    minutes["fast_cancels"] = fast_minutes.value_counts().reindex(range(390), fill_value=0)

    count_columns = ["submissions", "cancellations", "executions", "volume", "fast_cancels"]
    minutes[count_columns] = minutes[count_columns].fillna(0).astype(int)
    minutes["mid_price"] = minutes["mid_price"].ffill()

    # I'm using a z-score to see how unusual each minute's cancellations are compared with the rest of the day.
    for column in ["cancellations", "fast_cancels"]:
        std = minutes[column].std()
        minutes[f"{column}_z"] = (minutes[column] - minutes[column].mean()) / std if std else 0.0

    minutes["flagged"] = (minutes["cancellations_z"] >= Z_THRESHOLD) | (minutes["fast_cancels_z"] >= Z_THRESHOLD)
    minutes["time"] = [f"{9 + (30 + m) // 60:02d}:{(30 + m) % 60:02d}" for m in minutes.index]
    return minutes


def flag_reasons(row):
    reasons = []
    if row["cancellations_z"] >= Z_THRESHOLD:
        reasons.append(f"cancellations {row['cancellations_z']:.1f}σ above the day's average")
    if row["fast_cancels_z"] >= Z_THRESHOLD:
        reasons.append(f"fast cancels {row['fast_cancels_z']:.1f}σ above the day's average")
    return "; ".join(reasons)


# ---------------------------------------------------------------- 6) run all five stocks
def run():
    if not LOBSTER_DIR.exists():
        raise FileNotFoundError(f"Put the LOBSTER CSV files in {LOBSTER_DIR.relative_to(ROOT)}/ first.")

    stocks, all_minutes, all_flags, dates, levels = {}, [], [], set(), set()

    for ticker in TICKERS:
        files = find_files(ticker)
        if files is None:
            log(f"\n{ticker}: no LOBSTER files found, skipping.")
            continue

        log(f"\nAnalysing {ticker} ({files['date']}, level {files['level']})")
        df = load_stock(files)
        lifetimes, deleted = order_lifetimes(df)
        summary = summarise(df, lifetimes)
        minutes = per_minute(df, lifetimes, deleted)

        flagged = minutes[minutes["flagged"]].copy()
        flagged["reason"] = flagged.apply(flag_reasons, axis=1)

        log("Messages:", summary["messages"])
        log("Cancel ratio:", summary["cancel_ratio"], "| Order-to-trade:", summary["order_to_trade"])
        log("Flagged minutes:", len(flagged))

        dates.add(files["date"])
        levels.add(files["level"])

        minute_records = minutes.reset_index().rename(columns={"index": "minute"}).round(4)
        minute_records.insert(0, "ticker", ticker)
        all_minutes.append(minute_records)

        flag_records = flagged.reset_index().rename(columns={"index": "minute"})[
            ["minute", "time", "submissions", "cancellations", "fast_cancels", "executions",
             "cancellations_z", "fast_cancels_z", "mid_price", "reason"]
        ].round(3)
        flag_records.insert(0, "ticker", ticker)
        all_flags.append(flag_records)

        stocks[ticker] = {
            "date": files["date"],
            "summary": summary,
            "minutes": minute_records.drop(columns=["ticker"]).replace({np.nan: None}).to_dict(orient="records"),
            "flags": flag_records.drop(columns=["ticker"]).replace({np.nan: None}).to_dict(orient="records"),
        }

    if not stocks:
        raise FileNotFoundError(f"No LOBSTER files found in {LOBSTER_DIR.relative_to(ROOT)}/.")

    save(stocks, all_minutes, all_flags)
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dates": sorted(dates),
            "levels": sorted(levels),
            "tickers": list(stocks.keys()),
            "fast_cancel_seconds": FAST_CANCEL_SECONDS,
            "z_threshold": Z_THRESHOLD,
        },
        "stocks": stocks,
    }
    WEB_JSON.parent.mkdir(parents=True, exist_ok=True)
    WEB_JSON.write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
    log(f"\nDashboard data written: {WEB_JSON.relative_to(ROOT)}")
    return payload


def save(stocks, all_minutes, all_flags):
    """Save the results into SQLite, replacing the previous LOBSTER results (the data is historical)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([{"ticker": t, "date": s["date"], **s["summary"]} for t, s in stocks.items()])
    with sqlite3.connect(DB_PATH) as connection:
        summary.to_sql("lobster_summary", connection, if_exists="replace", index=False)
        pd.concat(all_minutes).to_sql("lobster_minutes", connection, if_exists="replace", index=False)
        pd.concat(all_flags).to_sql("lobster_flags", connection, if_exists="replace", index=False)
    log("Results saved:", DB_PATH.relative_to(ROOT))


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        log("LOBSTER analysis failed:", error)
        sys.exit(1)
