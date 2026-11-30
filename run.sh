#!/usr/bin/env bash
# Start the stack for local development (no Docker).
#
#   ./run.sh          all three (MCP tools :9000, backend :8000, frontend :5173)
#   ./run.sh mcp      MCP tool server only (analysis engine)
#   ./run.sh backend  backend (orchestrator) only -- needs the MCP server
#   ./run.sh frontend frontend only
#
# Every service listens on 127.0.0.1 only. Ollama is expected on
# 127.0.0.1:11434 (`ollama serve`), as before.
set -euo pipefail
cd "$(dirname "$0")"

PY=./venv/bin/python
export MCP_URL="${MCP_URL:-http://127.0.0.1:9000/mcp}"

start_mcp() {
  echo "==> MCP tool server on http://127.0.0.1:9000/mcp"
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" \
    "$PY" -m uvicorn server:app --app-dir mcp_server --host 127.0.0.1 --port 9000 "$@"
}

start_backend() {
  echo "==> backend on http://127.0.0.1:8000 (tools: $MCP_URL)"
  "$PY" -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000 "$@"
}

start_frontend() {
  echo "==> frontend on http://localhost:5173"
  (cd frontend && npm run dev)
}

wait_for_mcp() {
  for _ in $(seq 1 120); do
    "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/healthz', timeout=2)" \
      2>/dev/null && return 0
    sleep 1
  done
  echo "MCP server did not become healthy" >&2
  return 1
}

case "${1:-all}" in
  mcp)      start_mcp ;;
  backend)  start_backend ;;
  frontend) start_frontend ;;
  all|both)
    pids=()
    trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT INT TERM
    start_mcp & pids+=($!)
    wait_for_mcp
    start_backend & pids+=($!)
    start_frontend
    ;;
  *) echo "usage: $0 [all|mcp|backend|frontend]" >&2; exit 1 ;;
esac
