"""One long-lived MCP session to the `mcp-tools` server.

A supervisor task owns the connection (anyio cancel scopes must be entered and
left by the same task), lists the tools once connected, and reconnects with
backoff whenever the session breaks. Request handlers share the session; a
call that fails at the transport level marks it broken and is retried once on
the fresh session.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from mcp import Client

MCP_URL = os.environ.get("MCP_URL", "http://127.0.0.1:9000/mcp")
CONNECT_WAIT = 15.0   # how long a call waits for a (re)connection


@dataclass
class ToolResult:
    ok: bool
    data: Any            # parsed JSON on success
    error: str = ""      # tool error text, kind tag stripped
    kind: str = ""       # invalid | not_found | upstream | unavailable | timeout | transport


_KIND = re.compile(r"^(?:Error executing tool \w+: )?\[(\w+)\]\s*")


class ToolClient:
    def __init__(self, url: str = MCP_URL) -> None:
        self.url = url
        self.tools: list[Any] = []
        self._client: Client | None = None
        self._ready = asyncio.Event()
        self._broken = asyncio.Event()
        self._stopping = False
        self._task: asyncio.Task | None = None

    @property
    def connected(self) -> bool:
        return self._client is not None

    @property
    def health_url(self) -> str:
        return re.sub(r"/mcp/?$", "", self.url) + "/healthz"

    def start(self) -> None:
        self._task = asyncio.create_task(self._supervise(), name="mcp-supervisor")

    async def stop(self) -> None:
        self._stopping = True
        self._broken.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    async def _supervise(self) -> None:
        backoff = 1.0
        while not self._stopping:
            try:
                async with Client(self.url, read_timeout_seconds=240) as client:
                    listed = await client.list_tools()
                    self.tools = list(listed.tools)
                    self._client = client
                    self._ready.set()
                    backoff = 1.0
                    print(f"[mcp] connected to {self.url}: "
                          f"{', '.join(t.name for t in self.tools)}")
                    await self._broken.wait()
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 -- includes ExceptionGroup
                print(f"[mcp] session to {self.url} failed: {_describe(exc)}")
            finally:
                self._client = None
                self._ready.clear()
                self._broken.clear()
            if self._stopping:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    async def wait_ready(self, timeout: float = CONNECT_WAIT) -> bool:
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def call(self, name: str, args: dict, timeout: float = 200.0) -> ToolResult:
        t0 = time.monotonic()
        print(f"[mcp] -> {name} {json.dumps(args, ensure_ascii=False)[:200]}")
        res = await self._call(name, args, timeout)
        status = "ok" if res.ok else f"error[{res.kind}] {res.error[:120]}"
        print(f"[mcp] <- {name} {status} in {time.monotonic() - t0:.1f}s")
        return res

    async def _call(self, name: str, args: dict, timeout: float) -> ToolResult:
        for attempt in (1, 2):
            if not await self.wait_ready():
                return ToolResult(False, None, "the analysis server is not reachable", "transport")
            client = self._client
            if client is None:
                continue
            try:
                res = await client.call_tool(name, args, read_timeout_seconds=timeout)
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                return ToolResult(False, None, f"{name} timed out after {timeout:.0f}s", "timeout")
            except Exception as exc:  # transport failure: reconnect, retry once
                print(f"[mcp] call {name} failed (attempt {attempt}): {_describe(exc)}")
                if self._client is client:
                    self._broken.set()
                continue
            return _parse(res)
        return ToolResult(False, None, "the analysis server connection failed", "transport")


def _parse(res: Any) -> ToolResult:
    text = "".join(getattr(c, "text", "") for c in res.content or [])
    if res.is_error:
        m = _KIND.match(text)
        kind = m.group(1) if m else "invalid"
        msg = text[m.end():] if m else re.sub(r"^Error executing tool \w+: ", "", text)
        return ToolResult(False, None, msg.strip(), kind)
    data = res.structured_content
    if data is None:
        try:
            data = json.loads(text)
        except ValueError:
            data = text
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    return ToolResult(True, data)


def _describe(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_describe(e) for e in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"
