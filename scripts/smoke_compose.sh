#!/usr/bin/env bash
# End-to-end smoke test of the Docker stack.
#
#   scripts/smoke_compose.sh            build, start, check, leave running
#   SMOKE_DOWN=1 scripts/smoke_compose.sh   ... and stop the stack afterwards
#
# Checks:
#   1. every service becomes healthy
#   2. /api/analyze on a benign package returns a verdict (fast path, no LLM)
#   3. an /api/agent question that needs compare_versions streams tool events
#      and a final answer
#   4. the backend has no internet egress (cannot reach pypi.org)
#      -- and, as a control, mcp-tools can
#   5. the MCP port is not reachable from the host
set -uo pipefail
cd "$(dirname "$0")/.."

UI="http://127.0.0.1:${APP_PORT:-8080}"
PY=python3
fail=0
pass() { printf '  \033[32mPASS\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m %s\n' "$*"; fail=1; }
step() { printf '\n== %s\n' "$*"; }

step "1. build and start"
docker compose up -d --build >/dev/null 2>&1 || { bad "docker compose up failed"; exit 1; }
for svc in mcp-tools backend frontend ollama; do
  ok=""
  for _ in $(seq 1 180); do
    state=$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q "$svc")" 2>/dev/null)
    [ "$state" = healthy ] && { ok=1; break; }
    sleep 2
  done
  [ -n "$ok" ] && pass "$svc healthy" || bad "$svc not healthy (state: ${state:-missing})"
done
curl -fsS "$UI/api/health" | $PY -c 'import json,sys; h=json.load(sys.stdin); print("  health:", {k: h[k] for k in ("model_loaded","similarity_ready","calibration_ready","llm_available","tools_connected")})'

step "2. /api/analyze (fast path, no LLM)"
start=$(date +%s%N)
out=$(curl -fsS -X POST "$UI/api/analyze" -H 'Content-Type: application/json' -d '{"package":"requests==2.31.0"}')
secs=$(awk -v a="$start" -v b="$(date +%s%N)" 'BEGIN{printf "%.1f", (b-a)/1e9}')
echo "$out" | $PY -c "$(cat <<'PYEOF'
import json, sys
a = json.load(sys.stdin)
assert a["verdict"] in ("benign", "malicious"), a
assert all(h["code"] == "" for f in (a.get("file_scan") or {}).get("files", []) for h in f["hits"])
print("  {} {}: verdict={} tier={} p={}".format(a["package"], a["version"], a["verdict"],
      a["assessment"]["tier"], a["malicious_probability"]))
PYEOF
)" && pass "verdict returned in ${secs}s" || bad "no verdict: ${out:0:300}"

step "3. /api/agent question that needs compare_versions"
start=$(date +%s%N)
curl -sS -N --max-time 240 -X POST "$UI/api/agent" -H 'Content-Type: application/json' \
  -d '{"question":"did flask 3.0.0 get worse than flask 2.3.3?"}' > /tmp/smoke_agent.sse
secs=$(awk -v a="$start" -v b="$(date +%s%N)" 'BEGIN{printf "%.1f", (b-a)/1e9}')
$PY - /tmp/smoke_agent.sse "$secs" <<'PYEOF'
import json, sys
events, done = [], False
for line in open(sys.argv[1]):
    if not line.startswith("data: "):
        continue
    d = line[6:].strip()
    if d == "[DONE]":
        done = True
        continue
    events.append(json.loads(d))
calls = [e for e in events if e["type"] == "tool_call"]
results = [e for e in events if e["type"] == "tool_result"]
text = "".join(e["text"] for e in events if e["type"] == "text")
errors = [e["error"] for e in events if e["type"] == "error"]
for e in calls:
    print(f"  tool_call   {e['name']} {json.dumps(e['args'])}")
for e in results:
    print(f"  tool_result {e['name']} ok={e['ok']} {e.get('summary') or e.get('error')}")
print(f"  answer ({float(sys.argv[2]):.1f}s): {text[:400]}")
if errors:
    print("  errors:", errors)
ok = done and any(c["name"] == "compare_versions" for c in calls) and results and text.strip()
sys.exit(0 if ok else 1)
PYEOF
[ $? -eq 0 ] && pass "agent called compare_versions and streamed an answer" || bad "agent stream incomplete (see above)"

step "4. egress"
if docker compose exec -T backend python -c "import urllib.request; urllib.request.urlopen('https://pypi.org/simple/', timeout=8)" >/dev/null 2>&1; then
  bad "backend reached pypi.org"
else
  pass "backend cannot reach pypi.org"
fi
if docker compose exec -T mcp-tools python -c "import urllib.request; urllib.request.urlopen('https://pypi.org/simple/requests/', timeout=8)" >/dev/null 2>&1; then
  pass "mcp-tools can reach pypi.org (control)"
else
  bad "mcp-tools cannot reach pypi.org"
fi

step "5. MCP port from the host"
if curl -s -m 3 -o /dev/null "http://127.0.0.1:9000/healthz"; then
  bad "127.0.0.1:9000 answers on the host"
else
  pass "nothing listens on host 127.0.0.1:9000"
fi
bindings=$(docker inspect -f '{{json .HostConfig.PortBindings}}' "$(docker compose ps -q mcp-tools)")
[ "$bindings" = "{}" ] || [ "$bindings" = "null" ] && pass "mcp-tools publishes no port (PortBindings: $bindings)" \
  || bad "mcp-tools has published ports: $bindings"
# On Linux the host can route to any bridge-network container IP; the
# transport's Host allowlist is the lock on that path.
ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}' "$(docker compose ps -q mcp-tools)" | awk '{print $1}')
code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' -X POST "http://$ip:9000/mcp" \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
case "$code" in
  000) pass "container IP $ip:9000 not reachable from the host" ;;
  421|403) pass "container IP $ip:9000 reachable at TCP level but MCP refuses the request (HTTP $code, Host allowlist)" ;;
  *) bad "container IP $ip:9000 answered MCP with HTTP $code" ;;
esac

[ "${SMOKE_DOWN:-0}" = 1 ] && docker compose down >/dev/null 2>&1
echo
[ $fail -eq 0 ] && echo "SMOKE TEST PASSED" || echo "SMOKE TEST FAILED"
exit $fail
