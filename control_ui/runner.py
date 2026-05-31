import asyncio
import os
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Optional


class Job:
    def __init__(self, job_id: str, job_type: str, cmd: list[str], cwd: str):
        self.job_id = job_id
        self.job_type = job_type
        self.cmd = cmd
        self.cwd = cwd
        self.status = "running"
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.ended_at: Optional[str] = None
        self.exit_code: Optional[int] = None
        self.log_buffer: deque[str] = deque(maxlen=2000)
        self.log_subscribers: list[asyncio.Queue] = []
        self._process: Optional[asyncio.subprocess.Process] = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "exit_code": self.exit_code,
            "log_lines": len(self.log_buffer),
            "cmd_preview": " ".join(self.cmd[:5]),
        }


class JobRunner:
    def __init__(self):
        self.jobs: dict[str, Job] = {}

    def start_job(self, job_type: str, cmd: list[str], cwd: str = ".") -> str:
        job_id = str(uuid.uuid4())[:8]
        job = Job(job_id, job_type, cmd, cwd)
        self.jobs[job_id] = job
        asyncio.create_task(self._run(job))
        return job_id

    async def _run(self, job: Job) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                *job.cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=job.cwd,
                env={**os.environ},
            )
            job._process = proc

            assert proc.stdout
            async for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip()
                job.log_buffer.append(line)
                for q in list(job.log_subscribers):
                    await q.put(line)

            await proc.wait()
            job.exit_code = proc.returncode
            job.status = "success" if proc.returncode == 0 else "failed"
        except Exception as exc:
            job.log_buffer.append(f"[RUNNER ERROR] {exc}")
            job.status = "failed"
        finally:
            job.ended_at = datetime.now(timezone.utc).isoformat()
            for q in list(job.log_subscribers):
                await q.put(None)  # sentinel: stream is done

    async def stream_logs(self, job_id: str):
        """Yield log lines; first buffered, then live if job is still running."""
        job = self.jobs.get(job_id)
        if not job:
            return

        for line in list(job.log_buffer):
            yield line

        if job.status != "running":
            return

        q: asyncio.Queue = asyncio.Queue()
        job.log_subscribers.append(q)
        try:
            while True:
                line = await q.get()
                if line is None:  # job finished
                    break
                yield line
        finally:
            try:
                job.log_subscribers.remove(q)
            except ValueError:
                pass

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or not job._process:
            return False
        job._process.terminate()
        job.status = "cancelled"
        job.ended_at = datetime.now(timezone.utc).isoformat()
        return True

    def get_all_jobs(self) -> list[dict]:
        return [
            j.to_dict()
            for j in sorted(self.jobs.values(), key=lambda j: j.started_at, reverse=True)
        ]

    def get_active_count(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status == "running")

    async def cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(3600)
            if len(self.jobs) > 100:
                completed = sorted(
                    [j for j in self.jobs.values() if j.status != "running"],
                    key=lambda j: j.started_at,
                )
                for job in completed[:-50]:
                    self.jobs.pop(job.job_id, None)
