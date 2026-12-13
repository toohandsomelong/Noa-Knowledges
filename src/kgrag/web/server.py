"""FastAPI web server for Noa-Knowledges."""

from __future__ import annotations

import json
import logging
import queue
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kgrag.web.service import (
    EmptyIndexError,
    PipelineBusyError,
    QAService,
    RebuildKGOptions,
)

logger = logging.getLogger("kgrag.web")

PREFERRED_PORTS = [6969, 6767, 6967, 8000]
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class AskRequest(BaseModel):
    question: str
    top_k_nodes: int | None = Field(default=None, ge=1, le=10)
    top_k_walks_per_node: int | None = Field(default=None, ge=1, le=10)
    max_context_tokens: int | None = Field(default=None, ge=256, le=4096)
    min_node_score: float | None = Field(default=None, ge=0.0, le=1.0)
    use_cache: bool | None = None
    re_cache: bool = False
    index_mode: Literal["verbalized", "raw"] | None = None
    walk_type: Literal["bfs", "random"] | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=16, le=2048)


class ReindexRequest(BaseModel):
    index_mode: Literal["verbalized", "raw"] = "verbalized"
    walk_type: Literal["bfs", "random"] = "bfs"


class PipelineRequest(BaseModel):
    walk_type: Literal["bfs", "random"] = "bfs"


class VerbalizeRequest(BaseModel):
    walk_type: Literal["bfs", "random"] = "bfs"
    provider: Literal["deepseek", "ollama"] = "deepseek"


class RebuildKGRequest(BaseModel):
    export_docs: bool = False
    rebuild_graph: bool = True
    verbalize: bool = False
    build_index: bool = True
    walk_type: Literal["bfs", "random"] = "bfs"
    index_mode: Literal["verbalized", "raw"] = "verbalized"
    provider: Literal["deepseek", "ollama"] = "deepseek"


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def find_available_port() -> int:
    for port in PREFERRED_PORTS:
        if _port_is_free(port):
            return port
    raise RuntimeError(f"no free port in {PREFERRED_PORTS}")


def create_app(service: QAService) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        yield
        logger.info("shutting down qa service")
        service.stop()

    app = FastAPI(title="Noa-Knowledges", lifespan=_lifespan)
    app.state.service = service

    @app.middleware("http")
    async def no_cache_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @app.post("/api/ask")
    async def ask(req: AskRequest) -> JSONResponse:
        try:
            result = service.ask(
                req.question,
                top_k_nodes=req.top_k_nodes,
                top_k_walks_per_node=req.top_k_walks_per_node,
                max_context_tokens=req.max_context_tokens,
                min_node_score=req.min_node_score,
                use_cache=req.use_cache,
                re_cache=req.re_cache,
                index_mode=req.index_mode or "verbalized",
                walk_type=req.walk_type or "bfs",
                temperature=req.temperature,
                seed=req.seed,
                max_output_tokens=req.max_output_tokens,
            )
        except EmptyIndexError as exc:
            return JSONResponse(
                {
                    "error": str(exc),
                    "code": "empty_index",
                    "walk_type": exc.walk_type,
                    "index_mode": exc.index_mode,
                },
                status_code=409,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        return JSONResponse(result)

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest):
        try:
            service.preflight(
                req.question,
                index_mode=req.index_mode or "verbalized",
                walk_type=req.walk_type or "bfs",
            )
        except EmptyIndexError as exc:
            return JSONResponse(
                {
                    "error": str(exc),
                    "code": "empty_index",
                    "walk_type": exc.walk_type,
                    "index_mode": exc.index_mode,
                },
                status_code=409,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)

        def event_stream():
            events: queue.Queue[tuple[str, Any]] = queue.Queue()

            def on_token(chunk: str) -> None:
                events.put(("token", chunk))

            def worker() -> None:
                try:
                    result = service.ask(
                        req.question,
                        top_k_nodes=req.top_k_nodes,
                        top_k_walks_per_node=req.top_k_walks_per_node,
                        max_context_tokens=req.max_context_tokens,
                        min_node_score=req.min_node_score,
                        use_cache=req.use_cache,
                        re_cache=req.re_cache,
                        index_mode=req.index_mode or "verbalized",
                        walk_type=req.walk_type or "bfs",
                        temperature=req.temperature,
                        seed=req.seed,
                        max_output_tokens=req.max_output_tokens,
                        on_token=on_token,
                    )
                    events.put(("done", result))
                except Exception as exc:  # noqa: BLE001 - surfaced to the client
                    logger.exception("stream ask failed")
                    events.put(("error", {"error": str(exc)}))

            threading.Thread(target=worker, daemon=True).start()
            while True:
                kind, payload = events.get()
                if kind == "token":
                    yield _sse("token", payload)
                elif kind == "done":
                    yield _sse("done", payload)
                    break
                else:
                    yield _sse("error", payload)
                    break

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/cache/clear")
    async def clear_cache() -> JSONResponse:
        cleared = service.clear_cache()
        logger.info("answer cache cleared records=%d", cleared)
        return JSONResponse({"ok": True, "cleared": cleared})

    @app.post("/api/reindex")
    def reindex(req: ReindexRequest) -> JSONResponse:
        try:
            result = service.reindex(walk_type=req.walk_type, index_mode=req.index_mode)
        except PipelineBusyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        logger.info(
            "reindex complete walk_type=%s mode=%s nodes=%s walks=%s",
            result.get("walk_type"),
            result.get("index_mode"),
            result.get("nodes"),
            result.get("walks"),
        )
        return JSONResponse({"ok": True, **result})

    def _start_pipeline_job(service: QAService, kind: str, fn) -> JSONResponse:
        try:
            return JSONResponse(service.start_job(kind, fn), status_code=202)
        except PipelineBusyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/rebuild-kg")
    def rebuild_kg(req: RebuildKGRequest) -> JSONResponse:
        if not any(
            [req.export_docs, req.rebuild_graph, req.verbalize, req.build_index]
        ):
            return JSONResponse({"error": "select at least one step"}, status_code=422)
        options = RebuildKGOptions(**req.model_dump())
        return _start_pipeline_job(
            service,
            "rebuild-kg",
            lambda report: service._rebuild_kg_task(report, options),
        )

    @app.post("/api/export-docs")
    def export_docs() -> JSONResponse:
        return _start_pipeline_job(
            service, "export-docs", lambda report: service._export_docs_task(report)
        )

    @app.post("/api/rebuild-graph")
    def rebuild_graph(req: PipelineRequest) -> JSONResponse:
        return _start_pipeline_job(
            service,
            "rebuild-graph",
            lambda report: service._rebuild_graph_task(report, req.walk_type),
        )

    @app.post("/api/verbalize")
    def verbalize(req: VerbalizeRequest) -> JSONResponse:
        return _start_pipeline_job(
            service,
            "verbalize",
            lambda report: service._verbalize_task(report, req.walk_type, req.provider),
        )

    @app.get("/api/artifacts-status")
    def artifacts_status(
        walk_type: str = "bfs", index_mode: str = "verbalized"
    ) -> JSONResponse:
        if walk_type not in {"bfs", "random"} or index_mode not in {
            "verbalized",
            "raw",
        }:
            return JSONResponse(
                {"error": "invalid walk_type or index_mode"}, status_code=422
            )
        return JSONResponse(service.artifacts_status(walk_type, index_mode))

    @app.get("/api/jobs/current")
    def current_job() -> JSONResponse:
        return JSONResponse({"job": service.current_job()})

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> JSONResponse:
        job = service.job_status(job_id)
        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)
        return JSONResponse(job)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def run_server(service: QAService) -> None:
    app = create_app(service)
    port = find_available_port()
    url = f"http://127.0.0.1:{port}"
    logger.info("serving %s", url)
    # webbrowser.open(url)

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    server.run()
