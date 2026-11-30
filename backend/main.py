"""FastAPI orchestrator for the package analyser.

The analysis engine (fetch, features, LightGBM, similarity, file scan, known-
malware lists) lives in the `mcp-tools` MCP server. This process holds one
long-lived MCP session to it and never touches a package itself.

    POST /api/analyze   the verdict for one package: calls the analyze_package
                        tool directly, no LLM (the fast path for plain names)
    POST /api/agent     an open-ended question; the local LLM picks MCP tools,
                        the answer streams as typed SSE events (backend/agent.py)
    POST /api/explain   stream a plain-English explanation of a verdict (SSE)
    POST /api/chat      stream an answer to a follow-up question, grounded in
                        the analyses already shown (SSE; no tools)
    GET  /api/health    readiness of the tool server, the model and the LLM
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent  # noqa: E402
import llm  # noqa: E402
from mcp_client import ToolClient  # noqa: E402

tools = ToolClient()

# Tool error kind -> HTTP status for /api/analyze. Unreadable specs were a 404
# before the split too (fetch.PackageNotFound), and the UI keys off the message.
STATUS = {"invalid": 404, "not_found": 404, "upstream": 502, "unavailable": 503,
          "timeout": 504, "transport": 503}


@asynccontextmanager
async def lifespan(_: FastAPI):
    tools.start()
    yield
    await tools.stop()


app = FastAPI(title="Malicious PyPI Package Detector", version="0.3.0", lifespan=lifespan)

# Only needed when the UI is served from another origin (the Vite dev server).
# In Docker, nginx serves the UI and proxies /api, so every call is same-origin.
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    # /api/analyze payloads from this conversation, oldest first, code stripped.
    analyses: list[dict] = Field(default_factory=list, max_length=20)
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)


class ExplainRequest(BaseModel):
    package: str = Field(..., min_length=1, max_length=200)
    version: str = Field("", max_length=100)
    # The /api/analyze payload being explained, code stripped.
    verdict: dict


class AnalyzeRequest(BaseModel):
    package: str = Field(..., min_length=1, max_length=200,
                         description="e.g. 'requests' or 'requests==2.31.0'")


ANALYSIS_KEYS = ("package", "verdict", "confidence", "malicious_probability",
                 "threshold", "evidence")


@app.get("/api/health")
async def health() -> dict:
    engine: dict = {}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(tools.health_url)
            engine = r.json()
    except (httpx.HTTPError, ValueError):
        pass
    return {
        "model_loaded": bool(engine.get("model_loaded")),
        "llm_available": await llm.is_available(),
        "llm_model": llm.OLLAMA_MODEL,
        "agent_model": agent.AGENT_MODEL,
        "n_features": engine.get("n_features", 0),
        "similarity_ready": bool(engine.get("similarity_ready")),
        "calibration_ready": bool(engine.get("calibration_ready")),
        "tools_connected": tools.connected,
        "tools": [t.name for t in tools.tools],
    }


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest) -> dict:
    schemas = {t.name: t.input_schema for t in tools.tools}
    if "analyze_package" in schemas and agent.check_call(
            "analyze_package", {"spec": req.package}, schemas):
        # Same message as before the split (fetch.parse_spec); the UI reads it.
        raise HTTPException(404, f"could not read a package name from {req.package!r}")
    res = await tools.call("analyze_package", {"spec": req.package},
                           timeout=agent.TOOL_TIMEOUTS["analyze_package"])
    if not res.ok:
        raise HTTPException(STATUS.get(res.kind, 502), res.error)
    return res.data


@app.post("/api/agent")
async def agent_turn(req: ChatRequest) -> StreamingResponse:
    """Answer an open-ended question with MCP tools chosen by the local LLM."""
    _check_analyses(req.analyses)
    history = [t.model_dump() for t in req.history]

    async def events():
        try:
            async for event in agent.run_agent(req.question, req.analyses, history, tools):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # never leave the client hanging on an open stream
            print(f"[agent] turn failed: {type(exc).__name__}: {exc}")
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)[:300]})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/explain")
async def explain(req: ExplainRequest) -> StreamingResponse:
    """Stream the LLM's explanation of an already-computed verdict.

    The client posts back the /api/analyze payload rather than the server
    re-analysing, so the explanation is guaranteed to describe the exact
    verdict the user is looking at. (It is a POST because that payload, with
    per-feature training context and the file scan, outgrows a URL.)
    """
    payload = req.verdict
    for key in ("verdict", "confidence", "malicious_probability", "threshold", "evidence"):
        if key not in payload:
            raise HTTPException(400, f"verdict payload is missing '{key}'")

    metadata = payload.get("metadata", {})
    return _sse(llm.stream_explanation(req.package, req.version, payload, metadata))


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    """Stream an answer to a follow-up question about earlier analyses.

    Like /explain, the client sends back what it was shown, so the answer is
    grounded in exactly those verdicts; the server keeps no conversation state.
    """
    _check_analyses(req.analyses)
    history = [t.model_dump() for t in req.history]
    return _sse(llm.stream_chat(req.question, req.analyses, history))


def _check_analyses(analyses: list[dict]) -> None:
    for a in analyses:
        for key in ANALYSIS_KEYS:
            if key not in a:
                raise HTTPException(400, f"an analysis is missing '{key}'")


def _sse(chunks) -> StreamingResponse:
    """Wrap an async text iterator as a server-sent event stream."""
    async def event_stream():
        try:
            async for chunk in chunks:
                yield f"data: {json.dumps({'text': chunk})}\n\n"
        except Exception as exc:  # never leave the client hanging on an open stream
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
