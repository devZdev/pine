"""
runner_api.py — HTTP service for executing pipeline and backtest jobs.
Runs as the `pipeline-runner` container; control-ui proxies to it.
"""
import asyncio
import json
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from runner import JobRunner

app = FastAPI(title="Pine Pipeline Runner")
runner = JobRunner()

PROJECT_DIR = Path("/app")


@app.on_event("startup")
async def startup():
    asyncio.create_task(runner.cleanup_loop())


# ── Run endpoints ──────────────────────────────────────────────────────────────

class PipelineParams(BaseModel):
    symbols: list = ["BTC", "TSLA"]
    timeframes: list = ["1m", "5m"]
    start: str = "2020-01-01"
    no_hurst: bool = False


class BacktestParams(BaseModel):
    no_wfo: bool = False
    bb_pct: Optional[float] = None
    hurst: Optional[float] = None


@app.post("/pipeline/run")
async def run_pipeline(params: PipelineParams):
    cmd = [
        "python", str(PROJECT_DIR / "main.py"),
        "--symbols", *params.symbols,
        "--timeframes", *params.timeframes,
        "--start", params.start,
    ]
    if params.no_hurst:
        cmd.append("--no-hurst")
    job_id = runner.start_job("pipeline", cmd, cwd=str(PROJECT_DIR))
    return {"job_id": job_id, "status": "started"}


@app.post("/backtest/run")
async def run_backtest(params: BacktestParams):
    cmd = ["python", str(PROJECT_DIR / "main_backtest.py")]
    if params.no_wfo:
        cmd.append("--no-wfo")
    if params.bb_pct is not None:
        cmd.extend(["--bb-pct", str(params.bb_pct)])
    if params.hurst is not None:
        cmd.extend(["--hurst", str(params.hurst)])
    job_id = runner.start_job("backtest", cmd, cwd=str(PROJECT_DIR))
    return {"job_id": job_id, "status": "started"}


# ── Job management ─────────────────────────────────────────────────────────────

@app.get("/status")
async def get_status():
    return {"online": True, "active_jobs": runner.get_active_count()}


@app.get("/jobs")
async def get_jobs():
    return runner.get_all_jobs()


@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str):
    return {"cancelled": runner.cancel_job(job_id)}


@app.get("/jobs/{job_id}/logs")
async def stream_logs(job_id: str, request: Request):
    async def event_stream():
        try:
            async for line in runner.stream_logs(job_id):
                if await request.is_disconnected():
                    break
                yield f"data: {json.dumps({'line': line})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
