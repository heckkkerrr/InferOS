import asyncio
import json
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import Settings
from app.core.lifecycle import State
from app.core.queue_manager import Job, Manager
from app.inference.base import Backend
from app.inference.llama_cpp_backend import LlamaCppBackend
from app.inference.mock_backend import MockInferenceBackend
from app.metrics.gpu_monitor import Monitor
from app.schemas import Generate, GenerationResult, ModelList, RequestSnapshot, Schedule, SchedulerStatus


class ManagedStream(StreamingResponse):
    """Release admission even when sending headers fails before iteration."""

    def __init__(self, *args, manager: Manager, job: Job, **kwargs):
        super().__init__(*args, **kwargs)
        self.manager = manager
        self.job = job

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self.job.done.is_set():
                self.manager.cancel(self.job.record.id)


def create_app(settings: Settings | None = None, backend: Backend | None = None) -> FastAPI:
    config = settings or Settings.environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        adapter = backend or (MockInferenceBackend(config.model) if config.backend == "mock" else
                              LlamaCppBackend(config.llama_url, config.model, config.timeout))
        manager = Manager(adapter, config)
        monitor = Monitor(config.gpu_interval)
        app.state.manager = manager
        app.state.monitor = monitor
        task = asyncio.create_task(monitor.run())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await manager.shutdown()

    def local_origin(request: Request):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Cross-origin mutation is disabled")

    api = FastAPI(title="InferOS", version="0.1.0", lifespan=lifespan, dependencies=[Depends(local_origin)])
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    def manager() -> Manager:
        return api.state.manager

    @api.get("/health")
    async def health():
        info = await manager().backend.health()
        return JSONResponse(info, status_code=200 if info["available"] else 503)

    @api.get("/models", response_model=ModelList)
    async def models():
        info = await manager().backend.health()
        return {"models": [info["model"]] if info["available"] else [], "backend": info["backend"]}

    def admit(spec: Generate) -> Job:
        if spec.model is not None and spec.model != manager().backend.model:
            raise HTTPException(422, "Unknown model")
        job = manager().submit(spec)
        if job.record.state == State.REJECTED:
            raise HTTPException(429, job.record.public(), headers={"Retry-After": "1", "X-Request-ID": job.record.id})
        return job

    async def check_disconnect(request: Request, job: Job) -> None:
        if await request.is_disconnected():
            manager().cancel(job.record.id)
            raise HTTPException(499, "Client disconnected")

    @api.post("/generate", response_model=GenerationResult)
    async def generate(spec: Generate, request: Request):
        job = admit(spec)
        try:
            while not job.done.is_set():
                await check_disconnect(request, job)
                with suppress(TimeoutError):
                    await asyncio.wait_for(job.done.wait(), .1)
        finally:
            if not job.done.is_set():
                manager().cancel(job.record.id)
        rec = job.record
        if rec.state != State.COMPLETED:
            status = {"Execution timeout": 504, "Backend rejected generation input": 422}.get(rec.error, 502)
            if rec.state == State.CANCELLED:
                status = 409
            raise HTTPException(status, rec.public())
        return {"text": "".join(job.pieces), "request": rec.public()}

    @api.post("/generate/stream", response_class=StreamingResponse)
    async def stream(spec: Generate, request: Request):
        job = admit(spec)

        async def events():
            index = 0
            try:
                yield sse("accepted", {"id": job.record.id})
                while True:
                    job.changed.clear()
                    while index < len(job.pieces):
                        yield sse("delta", {"text": job.pieces[index]})
                        index += 1
                    if job.done.is_set():
                        yield sse("terminal", job.record.public())
                        return
                    if await request.is_disconnected():
                        return
                    with suppress(TimeoutError):
                        await asyncio.wait_for(job.changed.wait(), .1)
            finally:
                if not job.done.is_set():
                    manager().cancel(job.record.id)

        return ManagedStream(events(), manager=manager(), job=job, media_type="text/event-stream",
                                 headers={"X-Request-ID": job.record.id, "Cache-Control": "no-store"})

    @api.get("/requests/{request_id}", response_model=RequestSnapshot)
    async def lookup(request_id: str):
        rec = manager().lookup(request_id)
        if rec is None:
            raise HTTPException(404, "Unknown or expired request")
        return rec.public()

    @api.post("/requests/{request_id}/cancel")
    async def cancel(request_id: str):
        await lookup(request_id)
        if not manager().cancel(request_id):
            raise HTTPException(409, "Request already finished")
        return JSONResponse({"id": request_id, "cancellation_requested": True}, status_code=202)

    @api.get("/scheduler/status", response_model=SchedulerStatus)
    async def status():
        return manager().status()

    @api.post("/scheduler/config", response_model=SchedulerStatus)
    async def configure(change: Schedule):
        manager().schedule = change
        return manager().status()

    @api.get("/metrics")
    async def metrics():
        gpu = list(api.state.monitor.history)
        return {**manager().metrics(), "gpu": gpu[-1] if gpu else {"available": False},
                "gpu_history": gpu, "gpu_interval": config.gpu_interval}

    @api.get("/experiment/environment")
    async def environment():
        return await manager().backend.environment()

    @api.get("/benchmarks/results")
    def results():
        entries = []
        for path in sorted(Path("reports").glob("*/summary.json"), reverse=True)[:100]:
            try:
                entries.append(json.loads(path.read_text(encoding="utf8")))
            except (OSError, ValueError):
                continue
        return {"experiments": entries}

    return api


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


app = create_app()
