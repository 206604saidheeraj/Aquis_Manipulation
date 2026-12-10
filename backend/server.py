"""
Live backend for the sentiment dashboard.

Serves the front end (docs/) and a small JSON API on the same address:

    GET  /api/health    -> {"ok": true}
    GET  /api/news      -> {"meta": {...}, "articles": [...]}   (read live from SQLite)
    GET  /api/lobster_amzn -> Amazon Level 1 rolling Z-score results
    GET  /api/status    -> whether a refresh is running, last result / error
    POST /api/refresh   -> run the pipeline now (Finnhub -> VADER -> FinBERT -> SQLite)

Run it from the repository root:
    FINNHUB_API_KEY=your_key uvicorn backend.server:app --port 8000
then open http://localhost:8000
"""

import json
import os
import threading
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline

# Optional: set REFRESH_TOKEN so only people with the token can start a refresh
# (each refresh uses Finnhub API quota). Leave it unset for local use.
REFRESH_TOKEN = os.getenv("REFRESH_TOKEN", "").strip()
# Optional: auto-refresh every N minutes while the server runs (0 = off).
AUTO_REFRESH_MINUTES = float(os.getenv("AUTO_REFRESH_MINUTES", "0") or 0)

app = FastAPI(title="Aquis PoC · News Sentiment API")
app.add_middleware(
    CORSMiddleware,
    # Lets a front end hosted elsewhere (e.g. GitHub Pages) call this API.
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_lock = threading.Lock()
status = {"running": False, "started_at": None, "finished_at": None, "last_result": None, "last_error": None}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _do_refresh():
    try:
        result = pipeline.run(source="live-api")
        status.update(last_result=result, last_error=None)
    except Exception as error:
        status.update(last_error=str(error))
    finally:
        status.update(running=False, finished_at=_now())
        _lock.release()


def start_refresh():
    if not _lock.acquire(blocking=False):
        return False
    status.update(running=True, started_at=_now())
    threading.Thread(target=_do_refresh, daemon=True).start()
    return True


@app.get("/api/health")
def health():
    return {"ok": True, "time": _now()}


@app.get("/api/news")
def news():
    df = pipeline.load_store()
    if df.empty and pipeline.WEB_JSON.exists():
        # Nothing collected on this server yet: fall back to the last published snapshot.
        payload = json.loads(pipeline.WEB_JSON.read_text(encoding="utf-8"))
        payload["meta"]["source"] = "snapshot"
    else:
        payload = pipeline.to_payload(df, "live-api")
    payload["meta"]["refresh_available"] = bool(os.getenv("FINNHUB_API_KEY"))
    payload["meta"]["refresh_needs_token"] = bool(REFRESH_TOKEN)
    payload["meta"]["refresh_running"] = status["running"]
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/lobster")
def lobster():
    # LOBSTER data is historical, so the results are worked out once (python -m backend.lobster)
    # and read from the saved JSON file.
    from . import lobster as lobster_analysis

    if not lobster_analysis.WEB_JSON.exists():
        raise HTTPException(404, "No LOBSTER results yet. Run: python -m backend.lobster")
    return JSONResponse(
        json.loads(lobster_analysis.WEB_JSON.read_text(encoding="utf-8")),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/lobster_amzn")
def lobster_amzn():
    # Amazon Level 1 rolling Z-score results (python -m backend.lobster_zscore).
    from . import lobster_zscore

    if not lobster_zscore.WEB_JSON.exists():
        raise HTTPException(404, "No AMZN Z-score results yet. Run: python -m backend.lobster_zscore")
    return JSONResponse(
        json.loads(lobster_zscore.WEB_JSON.read_text(encoding="utf-8")),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/status")
def get_status():
    return status


@app.post("/api/refresh", status_code=202)
def refresh(x_refresh_token: str = Header(default="")):
    if REFRESH_TOKEN and x_refresh_token != REFRESH_TOKEN:
        raise HTTPException(401, "A valid refresh token is required.")
    if not os.getenv("FINNHUB_API_KEY"):
        raise HTTPException(400, "The server has no FINNHUB_API_KEY set.")
    if not start_refresh():
        raise HTTPException(409, "A refresh is already running.")
    return {"started": True, "started_at": status["started_at"]}


def _auto_refresh_loop():
    import time
    while True:
        time.sleep(AUTO_REFRESH_MINUTES * 60)
        start_refresh()


@app.on_event("startup")
def _startup():
    if AUTO_REFRESH_MINUTES > 0 and os.getenv("FINNHUB_API_KEY"):
        threading.Thread(target=_auto_refresh_loop, daemon=True).start()


# The front end, served last so /api/* routes win.
app.mount("/", StaticFiles(directory=pipeline.ROOT / "docs", html=True), name="site")
