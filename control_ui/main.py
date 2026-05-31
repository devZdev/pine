import asyncio
import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Pine Control Center")

REGIME_URL = os.getenv("REGIME_API_URL", "http://regime-api:8000")
RUNNER_URL = os.getenv("PIPELINE_RUNNER_URL", "http://pipeline-runner:8001")
PROJECT_DIR = Path(os.getenv("PROJECT_DIR", "/workspace"))
DATA_DIR = PROJECT_DIR / "data" / "raw"
BACKTEST_DIR = PROJECT_DIR / "backtest" / "results"


@app.on_event("startup")
async def startup():
    pass  # directories are owned by pipeline-runner, not us


# ── Status ─────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    regime: dict = {"online": False, "symbols": [], "loaded": False}
    runner_status: dict = {"online": False, "active_jobs": 0}

    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            h = await client.get(f"{REGIME_URL}/health")
            if h.status_code == 200:
                regime["online"] = True
                regime["loaded"] = h.json().get("loaded", False)
            s = await client.get(f"{REGIME_URL}/symbols")
            if s.status_code == 200:
                raw = s.json()
                regime["symbols"] = raw if isinstance(raw, list) else raw.get("symbols", [])
        except Exception:
            pass
        try:
            r = await client.get(f"{RUNNER_URL}/status")
            if r.status_code == 200:
                runner_status = r.json()
                runner_status["online"] = True
        except Exception:
            pass

    parquet_files = list(DATA_DIR.glob("*.parquet")) if DATA_DIR.exists() else []
    csv_files = list(BACKTEST_DIR.glob("*.csv")) if BACKTEST_DIR.exists() else []

    return {
        "regime_api": regime,
        "pipeline_runner": runner_status,
        "artifacts": {
            "parquet_count": len(parquet_files),
            "parquet_size_mb": sum(f.stat().st_size for f in parquet_files) / 1024 / 1024,
            "csv_count": len(csv_files),
        },
        "active_jobs": runner_status.get("active_jobs", 0),
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


# ── Artifacts ──────────────────────────────────────────────────────────────────

@app.get("/api/artifacts")
async def get_artifacts():
    def file_info(f: Path) -> dict:
        stat = f.stat()
        return {
            "name": f.name,
            "path": str(f.relative_to(PROJECT_DIR)),
            "size_mb": round(stat.st_size / 1024 / 1024, 2),
            "size_kb": round(stat.st_size / 1024, 1),
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }

    parquet = [file_info(f) for f in sorted(DATA_DIR.glob("*.parquet"))] if DATA_DIR.exists() else []
    csv_files = [file_info(f) for f in sorted(BACKTEST_DIR.glob("*.csv"))] if BACKTEST_DIR.exists() else []
    log_files = [file_info(f) for f in sorted(BACKTEST_DIR.glob("*.log"))] if BACKTEST_DIR.exists() else []
    return {"parquet": parquet, "csv": csv_files, "logs": log_files}


# ── Proxy → pipeline-runner ────────────────────────────────────────────────────

class PipelineParams(BaseModel):
    symbols: list = ["BTC", "TSLA"]
    timeframes: list = ["1m", "5m"]
    start: str = "2020-01-01"
    no_hurst: bool = False


class BacktestParams(BaseModel):
    no_wfo: bool = False
    bb_pct: Optional[float] = None
    hurst: Optional[float] = None


@app.post("/api/pipeline/run")
async def run_pipeline(params: PipelineParams):
    try:
        async with httpx.AsyncClient(timeout=10.0) as c:
            r = await c.post(f"{RUNNER_URL}/pipeline/run", json=params.model_dump())
            r.raise_for_status()
            return r.json()
    except Exception as e:
        raise HTTPException(502, f"pipeline-runner unavailable: {e}")


@app.post("/api/backtest/run")
async def run_backtest(params: BacktestParams):
    try:
        async with httpx.AsyncClient(timeout=10.0) as c:
            r = await c.post(f"{RUNNER_URL}/backtest/run", json=params.model_dump())
            r.raise_for_status()
            return r.json()
    except Exception as e:
        raise HTTPException(502, f"pipeline-runner unavailable: {e}")


@app.get("/api/jobs")
async def get_jobs():
    try:
        async with httpx.AsyncClient(timeout=5.0) as c:
            r = await c.get(f"{RUNNER_URL}/jobs")
            return r.json()
    except Exception:
        return []


@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str):
    try:
        async with httpx.AsyncClient(timeout=5.0) as c:
            r = await c.delete(f"{RUNNER_URL}/jobs/{job_id}")
            return r.json()
    except Exception as e:
        raise HTTPException(502, str(e))


@app.get("/api/jobs/{job_id}/logs")
async def proxy_logs(job_id: str, request: Request):
    """Pass the SSE stream from pipeline-runner straight to the browser."""
    async def event_stream():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("GET", f"{RUNNER_URL}/jobs/{job_id}/logs") as resp:
                    async for chunk in resp.aiter_text():
                        if await request.is_disconnected():
                            break
                        yield chunk
        except asyncio.CancelledError:
            pass
        except Exception:
            yield 'data: {"done": true}\n\n'

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Backtest results ───────────────────────────────────────────────────────────

@app.get("/api/backtest/results")
async def get_backtest_results():
    results: dict = {}
    matrix = BACKTEST_DIR / "performance_matrix.csv"
    if matrix.exists():
        with open(matrix, newline="") as f:
            results["performance_matrix"] = list(csv.DictReader(f))
    trade_log = BACKTEST_DIR / "trade_log.csv"
    if trade_log.exists():
        with open(trade_log, newline="") as f:
            results["trade_count"] = sum(1 for _ in f) - 1
    return results


# ── Proxy → regime-api ─────────────────────────────────────────────────────────

@app.get("/api/regime/query")
async def regime_query(symbol: str, lookback: int = 512):
    try:
        async with httpx.AsyncClient(timeout=30.0) as c:
            r = await c.get(f"{REGIME_URL}/regime", params={"symbol": symbol, "lookback": lookback})
            r.raise_for_status()
            return r.json()
    except Exception as e:
        raise HTTPException(502, str(e))


@app.post("/api/regime/refresh")
async def regime_refresh():
    try:
        async with httpx.AsyncClient(timeout=10.0) as c:
            r = await c.post(f"{REGIME_URL}/refresh")
            r.raise_for_status()
            return r.json()
    except Exception as e:
        raise HTTPException(502, str(e))


# ── Static frontend (must be last) ────────────────────────────────────────────

_dist = Path("/app/frontend/dist")
if _dist.exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="ui")
