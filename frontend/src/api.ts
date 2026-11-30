import type { AgentEvent, AnalysisResult, ChatTurn, Health } from './types'

export async function getHealth(): Promise<Health> {
  const r = await fetch('/api/health')
  if (!r.ok) throw new Error(`health check failed (${r.status})`)
  return r.json()
}

export async function analyze(pkg: string): Promise<AnalysisResult> {
  const r = await fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ package: pkg }),
  })
  if (!r.ok) {
    const body = await r.json().catch(() => ({ detail: r.statusText }))
    throw new Error(body.detail ?? `request failed (${r.status})`)
  }
  return r.json()
}

/**
 * Stream the LLM explanation of an already-computed verdict.
 *
 * The full verdict is sent back to the server rather than re-analysed, so the
 * prose is guaranteed to describe the exact result on screen. `onChunk` fires
 * per token; the returned promise resolves when the stream closes.
 */
export function streamExplanation(
  result: AnalysisResult,
  onChunk: (text: string) => void,
): Promise<void> {
  return postStream(
    '/api/explain',
    { package: result.package, version: result.version, verdict: withoutCode(result) },
    onChunk,
  )
}

/** Stream the answer to a follow-up question about earlier analyses. */
export function askQuestion(
  question: string,
  analyses: AnalysisResult[],
  history: ChatTurn[],
  onChunk: (text: string) => void,
): Promise<void> {
  return postStream(
    '/api/chat',
    { question, analyses: analyses.map(withoutCode), history },
    onChunk,
  )
}

/**
 * Ask the agent: the local model answers, calling analysis tools as it goes.
 * Each typed event (tool_call, tool_result, text, error) is handed to `onEvent`
 * as it arrives; the promise resolves on [DONE].
 */
export function askAgent(
  question: string,
  analyses: AnalysisResult[],
  history: ChatTurn[],
  onEvent: (event: AgentEvent) => void,
): Promise<void> {
  return readEvents(
    '/api/agent',
    { question, analyses: analyses.map(withoutCode), history },
    (payload) => onEvent(payload as AgentEvent),
  )
}

/** POST a JSON body and stream the `{text}` / `{error}` frames of /explain and /chat. */
function postStream(url: string, body: unknown, onChunk: (text: string) => void) {
  return readEvents(url, body, (payload) => {
    const p = payload as { text?: string; error?: string }
    if (p.error) throw new Error(p.error)
    if (p.text) onChunk(p.text)
  })
}

/** Thrown when the server refused the request before any event was streamed. */
export class HttpError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

/**
 * POST a JSON body and read the server-sent events off the response.
 *
 * EventSource only does GET, and the payloads are too large for a URL, so the
 * SSE frames are parsed by hand.
 */
async function readEvents(url: string, body: unknown, onPayload: (payload: unknown) => void) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!r.ok || !r.body) {
    const err = await r.json().catch(() => ({ detail: r.statusText }))
    const detail = typeof err.detail === 'string' ? err.detail : `request failed (${r.status})`
    throw new HttpError(detail, r.status)
  }

  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) return
    buffer += value
    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''
    for (const frame of frames) {
      const data = frame.replace(/^data: /, '')
      if (data === '[DONE]') return
      let payload: unknown
      try {
        payload = JSON.parse(data)
      } catch {
        continue // keep-alive or partial frame
      }
      onPayload(payload)
    }
  }
}

/**
 * The explainer is only ever given summaries, never package source: code
 * snippets and scanned source lines are blanked before anything is sent back.
 */
function withoutCode(result: AnalysisResult): AnalysisResult {
  return {
    ...result,
    similarity: result.similarity && {
      ...result.similarity,
      matches: result.similarity.matches.map((m) => ({ ...m, query_code: '', known_code: '' })),
    },
    file_scan: result.file_scan && {
      ...result.file_scan,
      // Keep where and what (line, call, category); drop the source line itself.
      files: result.file_scan.files.map((f) => ({ ...f, hits: f.hits.map((h) => ({ ...h, code: '' })) })),
    },
  }
}
