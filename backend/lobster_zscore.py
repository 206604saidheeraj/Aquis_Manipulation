"""
Amazon LOBSTER Level 1: rolling Z-score anomaly analysis.

Same steps as notebooks/FullLOBSTER_AMZN_L1_Full.ipynb:
  1. load the cleaned AMZN Level 1 CSV (21 June 2012) and keep 09:30-16:00 (end excluded)
  2. group the events into one-minute intervals (last mid-price, mean spread, removals, executed volume)
  3. percentage return of the minute-end mid-price
  4. rolling Z-score against the previous 10 returns, flag |z| >= 3
  5. one synthetic +1.0 percentage point test at 10:15
  6. eight smaller sensitivity tests (+/-0.10 and +/-0.25 pp at 10:15 and 15:15)

Writes docs/data/lobster_amzn.json for the dashboard.

Run from the repository root:
    python -m backend.lobster_zscore

If data/lobster/AMZN_2012-06-21_L1_cleaned.csv is there, everything is worked out again from the CSV
(and the three result CSVs are saved to data/lobster_results/). If not, the results are read from the
saved outputs of the notebook, so the dashboard still has the numbers and the two charts.
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "lobster" / "AMZN_2012-06-21_L1_cleaned.csv"
NOTEBOOK = ROOT / "notebooks" / "FullLOBSTER_AMZN_L1_Full.ipynb"
RESULTS_DIR = ROOT / "data" / "lobster_results"
WEB_JSON = ROOT / "docs" / "data" / "lobster_amzn.json"

DAY = "2012-06-21"
START, END = f"{DAY} 09:30:00", f"{DAY} 16:00:00"
WINDOW = 10          # previous one-minute returns used as the reference
THRESHOLD = 3        # |z| at or above this is flagged
TEST_TIME = "10:15"  # the single synthetic test
TEST_ADD = 1.0       # percentage points added to that return
SENS_TIMES = ["10:15", "15:15"]
SENS_CHANGES = [0.10, -0.10, 0.25, -0.25]
CHARTS = {"mid_price": "assets/lobster/amzn_mid_price.png", "returns": "assets/lobster/amzn_return_anomalies.png"}


def _num(x, digits=6):
    """Round a number for JSON, turning NaN into None."""
    try:
        if x != x:  # NaN
            return None
        return round(float(x), digits)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- from the CSV
def analyse_csv(csv_path=CSV_PATH):
    import pandas as pd

    df = pd.read_csv(csv_path, parse_dates=["Timestamp"])
    df = df[(df["Timestamp"] >= pd.Timestamp(START)) & (df["Timestamp"] < pd.Timestamp(END))].copy()
    df = df.set_index("Timestamp").sort_index(kind="stable")
    events = len(df)

    df["Order_Removal"] = df["Event_Type_ID"].isin([2, 3])
    df["Executed_Shares"] = df["Size_Shares"].where(df["Event_Type_ID"].isin([4, 5]), 0)
    minute = df.resample("1min").agg(
        Mid_Price=("Mid_Price_USD", "last"),
        Mean_Spread=("Spread_USD", "mean"),
        Order_Removals=("Order_Removal", "sum"),
        Executed_Volume=("Executed_Shares", "sum"),
    )

    minute["Return_Pct"] = minute["Mid_Price"].pct_change(fill_method=None) * 100
    past = minute["Return_Pct"].shift(1).rolling(WINDOW)
    minute["Mean"] = past.mean()
    minute["SD"] = past.std()
    minute["Z_Score"] = (minute["Return_Pct"] - minute["Mean"]) / minute["SD"].where(minute["SD"] > 0)
    minute["Flag"] = minute["Z_Score"].abs() >= THRESHOLD
    evaluable = int(minute["Z_Score"].notna().sum())

    # Single synthetic test, using the unchanged historical baseline.
    t = pd.Timestamp(f"{DAY} {TEST_TIME}:00")
    synthetic_returns = minute["Return_Pct"].copy()
    synthetic_returns.loc[t] += TEST_ADD
    synthetic_z = (synthetic_returns - minute["Mean"]) / minute["SD"].where(minute["SD"] > 0)

    # Eight independent sensitivity tests.
    tests = []
    for time in SENS_TIMES:
        row = minute.loc[pd.Timestamp(f"{DAY} {time}:00")]
        for change in SENS_CHANGES:
            z = (row["Return_Pct"] + change - row["Mean"]) / row["SD"]
            tests.append({
                "time": time, "added_pp": change,
                "original_return_pct": _num(row["Return_Pct"]), "original_z": _num(row["Z_Score"]),
                "synthetic_return_pct": _num(row["Return_Pct"] + change), "synthetic_z": _num(z),
                "detected": bool(abs(z) >= THRESHOLD),
            })

    # Same three result files as the notebook.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    minute.to_csv(RESULTS_DIR / "AMZN_LOBSTER_full_session_analysis.csv")
    pd.DataFrame({
        "Original_Return": minute["Return_Pct"], "Synthetic_Return": synthetic_returns,
        "Synthetic_Z_Score": synthetic_z, "Synthetic_Test_Point": minute.index == t,
    }).to_csv(RESULTS_DIR / "AMZN_LOBSTER_full_session_synthetic_test.csv")
    pd.DataFrame(tests).to_csv(RESULTS_DIR / "AMZN_LOBSTER_full_session_sensitivity_tests.csv", index=False)

    minutes = [{
        "time": ts.strftime("%H:%M"), "mid": _num(r.Mid_Price, 4), "spread": _num(r.Mean_Spread, 4),
        "removals": int(r.Order_Removals), "volume": int(r.Executed_Volume),
        "ret": _num(r.Return_Pct), "z": _num(r.Z_Score, 4), "flag": bool(r.Flag),
    } for ts, r in minute.iterrows()]
    flags = [{"time": m["time"], "return_pct": m["ret"], "z": m["z"], "mid": m["mid"],
              "spread": m["spread"], "removals": m["removals"], "volume": m["volume"]}
             for m in minutes if m["flag"]]

    return {
        "source": "csv", "events": events, "minutes_count": len(minute), "evaluable": evaluable,
        "minutes": minutes, "flags": flags,
        "synthetic": {"time": TEST_TIME, "added_pp": TEST_ADD,
                      "original_z": _num(minute.loc[t, "Z_Score"]), "synthetic_z": _num(synthetic_z.loc[t]),
                      "detected": bool(abs(synthetic_z.loc[t]) >= THRESHOLD)},
        "sensitivity": tests,
    }


# ------------------------------------------------- from the notebook's outputs
def _cell_text(cell):
    out = []
    for o in cell.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain") or ""
        out.append("".join(t) if isinstance(t, list) else t)
    return "\n".join(out)


def analyse_notebook(nb_path=NOTEBOOK):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    text = "\n".join(_cell_text(c) for c in code)

    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        if not m:
            raise ValueError(f"Could not find '{pattern}' in the notebook outputs. Re-run the notebook first.")
        return cast(m.group(1))

    flags = [{"time": m.group(1), "return_pct": float(m.group(2)), "z": float(m.group(3))}
             for m in re.finditer(rf"^{DAY} (\d\d:\d\d):00\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$", text, re.M)]

    # The sensitivity table is printed in two halves by pandas.
    sens_cell = next(_cell_text(c) for c in code if "Detected test cases" in _cell_text(c))
    first = {int(m.group(1)): m.groups()[1:] for m in re.finditer(
        rf"^\s*(\d+)\s+{DAY} (\d\d:\d\d):00\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$", sens_cell, re.M)}
    second = {int(m.group(1)): m.groups()[1:] for m in re.finditer(
        r"^\s*(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(True|False)\s*$", sens_cell, re.M)}
    sensitivity = [{
        "time": first[i][0], "added_pp": float(first[i][1]),
        "original_return_pct": float(first[i][2]), "original_z": float(first[i][3]),
        "synthetic_return_pct": float(second[i][0]), "synthetic_z": float(second[i][1]),
        "detected": second[i][2] == "True",
    } for i in sorted(first) if i in second]

    return {
        "source": "notebook", "events": grab(r"Number of events:\s*(\d+)", int),
        "minutes_count": grab(r"Minute intervals:\s*(\d+)", int),
        "evaluable": grab(r"Evaluable returns:\s*(\d+)", int),
        "minutes": [], "flags": flags,
        "synthetic": {"time": TEST_TIME, "added_pp": TEST_ADD,
                      "original_z": grab(r"Original Z-score:\s*(-?[\d.eE+-]+)"),
                      "synthetic_z": grab(r"Synthetic Z-score:\s*(-?[\d.eE+-]+)"),
                      "detected": grab(r"Anomaly detected:\s*(True|False)", str) == "True"},
        "sensitivity": sensitivity,
    }


# ---------------------------------------------------------------------- output
def to_payload(r):
    flagged = len(r["flags"])
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": r["source"], "ticker": "AMZN", "name": "Amazon", "date": DAY,
            "session": "09:30–16:00", "book_level": 1, "interval": "1 minute",
            "window": WINDOW, "threshold": THRESHOLD,
            "events": r["events"], "minutes": r["minutes_count"], "evaluable": r["evaluable"],
            "flagged": flagged, "flag_rate_pct": round(100 * flagged / r["evaluable"], 2) if r["evaluable"] else None,
            "up_flags": sum(1 for f in r["flags"] if f["return_pct"] > 0),
            "down_flags": sum(1 for f in r["flags"] if f["return_pct"] < 0),
            "charts": CHARTS,
        },
        "minutes": r["minutes"], "flags": r["flags"],
        "synthetic": r["synthetic"], "sensitivity": r["sensitivity"],
    }


def run():
    result = analyse_csv() if CSV_PATH.exists() else analyse_notebook()
    payload = to_payload(result)
    WEB_JSON.parent.mkdir(parents=True, exist_ok=True)
    WEB_JSON.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    m = payload["meta"]
    print(f"AMZN {m['date']} ({m['source']}): {m['events']} events, {m['minutes']} minutes, "
          f"{m['evaluable']} evaluable, {m['flagged']} flagged ({m['flag_rate_pct']}%). Wrote {WEB_JSON.relative_to(ROOT)}")
    return payload


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
