import { useEffect, useRef, useState } from 'react'
import { analyze, askAgent, askQuestion, getHealth, HttpError, streamExplanation } from './api'
import { AgentReply } from './components/AgentReply'
import { Explanation } from './components/Explanation'
import { ArrowUp, Box, Brain, Compose, Message as MessageIcon, Shield, Sparkle } from './components/Icons'
import { VerdictCard } from './components/VerdictCard'
import { route } from './route'
import type { AgentEvent, AnalysisResult, ChatTurn, Health, Message, ToolStepState } from './types'

const EXAMPLES = ['requests', 'flask', 'python-dateutil', 'urllib3==2.2.0']

export function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [pending, setPending] = useState<'analyze' | 'question' | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const endRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    let alive = true
    const poll = () => getHealth().then((h) => alive && setHealth(h)).catch(() => alive && setHealth(null))
    poll()
    const t = setInterval(poll, 30_000)
    return () => {
      alive = false
      clearInterval(t)
    }
  }, [])

  const busy = pending !== null
  const current = analysesIn(messages).at(-1) ?? null

  async function submit(raw: string) {
    const text = raw.trim()
    if (!text || busy) return

    setInput('')
    if (inputRef.current) inputRef.current.style.height = 'auto'
    setMessages((m) => [...m, { kind: 'user', id: crypto.randomUUID(), text }])

    const r = route(text)
    try {
      if (r.kind === 'analyze') {
        try {
          await runAnalysis(r.spec)
        } catch (err) {
          // A lone word that isn't on PyPI, typed after a result, was a reply.
          const notFound = err instanceof Error && err.message.endsWith('is not on PyPI')
          if (!(notFound && current && /^[A-Za-z][\w-]*[?.!]?$/.test(text))) throw err
          await runQuestion(text)
        }
      } else {
        await runQuestion(r.text)
      }
    } catch (err) {
      pushError(err)
    } finally {
      setPending(null)
      inputRef.current?.focus()
    }
  }

  function pushError(err: unknown) {
    setMessages((m) => [
      ...m,
      { kind: 'error', id: crypto.randomUUID(), text: err instanceof Error ? err.message : String(err) },
    ])
  }

  /** Append streamed text to one message. */
  function appendTo(id: string, chunk: string) {
    setMessages((m) =>
      m.map((msg) => {
        if (msg.id !== id) return msg
        if (msg.kind === 'result') return { ...msg, explanation: msg.explanation + chunk }
        if (msg.kind === 'answer' || msg.kind === 'agent') return { ...msg, text: msg.text + chunk }
        return msg
      }),
    )
  }

  function finish(id: string) {
    setMessages((m) =>
      m.map((msg) =>
        msg.id === id && (msg.kind === 'result' || msg.kind === 'answer' || msg.kind === 'agent')
          ? { ...msg, streaming: false }
          : msg,
      ),
    )
  }

  async function runAnalysis(spec: string) {
    setPending('analyze')
    const result = await analyze(spec)
    const id = crypto.randomUUID()
    setMessages((m) => [...m, { kind: 'result', id, result, explanation: '', streaming: true }])

    // The verdict is already on screen; the explanation fills in behind it.
    try {
      await streamExplanation(result, (chunk) => appendTo(id, chunk))
    } finally {
      finish(id)
    }
  }

  /** The conversation so far, as the server sees it: analyses plus turns. */
  function context(): { analyses: AnalysisResult[]; history: ChatTurn[] } {
    const history: ChatTurn[] = []
    // `messages` still holds the conversation as it was before this question.
    for (const msg of messages) {
      if (msg.kind === 'user') history.push({ role: 'user', content: msg.text })
      else if (msg.kind === 'result' && msg.explanation) history.push({ role: 'assistant', content: msg.explanation })
      else if ((msg.kind === 'answer' || msg.kind === 'agent') && msg.text) {
        history.push({ role: 'assistant', content: msg.text })
      }
    }
    return { analyses: analysesIn(messages), history }
  }

  /** Apply one /api/agent event to the agent message `id`. */
  function onAgentEvent(id: string, e: AgentEvent) {
    if (e.type === 'text') return appendTo(id, e.text)
    setMessages((m) =>
      m.map((msg) => {
        if (msg.id !== id || msg.kind !== 'agent') return msg
        if (e.type === 'error') return { ...msg, errors: [...msg.errors, e.error] }
        if (e.type === 'tool_call') {
          const step: ToolStepState = { id: crypto.randomUUID(), name: e.name, args: e.args, status: 'running' }
          return { ...msg, steps: [...msg.steps, step] }
        }
        // tool_result: completes the newest running step of that tool.
        const steps = [...msg.steps]
        const i = steps.map((s) => s.status === 'running' && s.name === e.name).lastIndexOf(true)
        if (i < 0) return msg
        steps[i] = e.ok
          ? { ...steps[i], status: 'ok', summary: e.summary, analysis: e.analysis, data: e.data }
          : { ...steps[i], status: 'error', error: e.error }
        return { ...msg, steps }
      }),
    )
  }

  async function runQuestion(question: string) {
    setPending('question')
    const { analyses, history } = context()

    const id = crypto.randomUUID()
    setMessages((m) => [...m, { kind: 'agent', id, text: '', streaming: true, steps: [], errors: [] }])
    try {
      await askAgent(question, analyses, history, (e) => onAgentEvent(id, e))
    } catch (err) {
      // An older backend without /api/agent: answer from the analyses on screen.
      if (!(err instanceof HttpError) || (err.status !== 404 && err.status !== 405)) throw err
      setMessages((m) => m.filter((msg) => msg.id !== id))
      const about = analyses.at(-1)
      const fid = crypto.randomUUID()
      setMessages((m) => [
        ...m,
        { kind: 'answer', id: fid, text: '', streaming: true, about: about ? `${about.package} ${about.version}` : undefined },
      ])
      try {
        await askQuestion(question, analyses, history, (chunk) => appendTo(fid, chunk))
      } finally {
        finish(fid)
      }
    } finally {
      finish(id)
      // A step whose result never arrived (stream cut) should not spin forever.
      setMessages((m) =>
        m.map((msg) =>
          msg.id === id && msg.kind === 'agent'
            ? { ...msg, steps: msg.steps.map((s) => (s.status === 'running' ? { ...s, status: 'error', error: 'no result' } : s)) }
            : msg,
        ),
      )
    }
  }

  const composer = (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault()
        submit(input)
      }}
    >
      <textarea
        ref={inputRef}
        value={input}
        rows={1}
        onChange={(e) => {
          setInput(e.target.value)
          // Grow with the text, up to the CSS max-height.
          e.target.style.height = 'auto'
          e.target.style.height = `${e.target.scrollHeight}px`
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            submit(input)
          }
        }}
        placeholder={
          current
            ? `Ask about ${current.package}, or name another package`
            : 'Package name, e.g. requests or requests==2.31.0'
        }
        aria-label="Package name or question"
        disabled={busy}
        autoFocus
      />
      <button className="send" type="submit" disabled={busy || !input.trim()} aria-label="Send">
        <ArrowUp />
      </button>
    </form>
  )

  const navbar = (
    <header className="navbar">
      <div className="brand">
        <span className="brand-mark"><Shield size={15} /></span>
        Package Inspector
      </div>
      <div className="navbar-spacer" />
      <div className="status" aria-live="polite">
        <span><i className={`dot ${health?.model_loaded ? 'ok' : 'off'}`} />Classifier</span>
        <span><i className={`dot ${health?.similarity_ready ? 'ok' : 'off'}`} />Similarity</span>
        <span>
          <i className={`dot ${health?.llm_available ? 'ok' : 'off'}`} />
          {health?.llm_model ?? 'LLM'}
        </span>
      </div>
      {messages.length > 0 && (
        <button className="nav-button" onClick={() => setMessages([])} disabled={busy}>
          <Compose size={14} /> New
        </button>
      )}
    </header>
  )

  if (messages.length === 0) {
    return (
      <div className="app">
        {navbar}
        <main className="welcome">
          <div className="hero-mark"><Shield size={32} /></div>
          <h1>Is this package safe?</h1>
          <p className="lede">
            Name any PyPI package. A classifier trained on thousands of real malware samples
            scores it, and a local model explains why.
          </p>
          {composer}
          <div className="examples">
            {EXAMPLES.map((e) => (
              <button className="chip" key={e} onClick={() => submit(e)} disabled={busy}>
                {e}
              </button>
            ))}
          </div>
          <div className="tiles">
            <div className="tile">
              <div className="tile-icon"><Box /></div>
              <b>Never installed</b>
              <p>Downloaded and parsed as text. No package code ever runs.</p>
            </div>
            <div className="tile">
              <div className="tile-icon"><Brain /></div>
              <b>Measured, not guessed</b>
              <p>Every signal is compared with the malware and benign packages it learned from.</p>
            </div>
            <div className="tile">
              <div className="tile-icon"><MessageIcon /></div>
              <b>Ask anything</b>
              <p>Compare two packages, check a package's dependencies, or ask whether a release got worse.</p>
            </div>
          </div>
        </main>
      </div>
    )
  }

  return (
    <div className="app">
      {navbar}

      <div className="messages">
        <div className="thread">
          {messages.map((msg) => {
            if (msg.kind === 'user') {
              return <div className="msg-user" key={msg.id}>{msg.text}</div>
            }
            if (msg.kind === 'error') {
              return <div className="msg-error" key={msg.id}>{msg.text}</div>
            }
            if (msg.kind === 'agent') {
              return (
                <div className="msg-assistant" key={msg.id}>
                  <AgentReply text={msg.text} streaming={msg.streaming} steps={msg.steps} errors={msg.errors} />
                </div>
              )
            }
            if (msg.kind === 'answer') {
              return (
                <div className="msg-assistant" key={msg.id}>
                  <div className="reply">
                    <div className="reply-label">
                      <Sparkle /> Answer
                      {msg.about && <span className="about">· about {msg.about}</span>}
                    </div>
                    <Explanation text={msg.text} streaming={msg.streaming} />
                  </div>
                </div>
              )
            }
            return (
              <div className="msg-assistant" key={msg.id}>
                <VerdictCard result={msg.result} />
                <div className="reply">
                  <div className="reply-label"><Sparkle /> Explanation</div>
                  <Explanation text={msg.explanation} streaming={msg.streaming} />
                </div>
              </div>
            )
          })}

          {pending === 'question' && planning(messages.at(-1)) && (
            <div className="thinking">
              <span className="spinner" />
              Working out which checks to run…
            </div>
          )}

          {pending === 'analyze' && !messages.some((m) => m.kind === 'result' && m.streaming) && (
            <div className="thinking">
              <span className="spinner" />
              Downloading and analysing…
            </div>
          )}

          <div ref={endRef} />
        </div>
      </div>

      <div className="dock">
        {current && (
          <div className="context-chip">
            Questions default to <code>{current.package} {current.version}</code>
          </div>
        )}
        {composer}
        <p className="disclaimer">
          Verdicts come from the classifier. The local model explains them and can word things badly.
        </p>
      </div>
    </div>
  )
}

/** An agent turn that has neither called a tool nor written anything yet. */
function planning(msg: Message | undefined): boolean {
  return msg?.kind === 'agent' && msg.steps.length === 0 && !msg.text
}

/** Every analysis shown in the conversation, oldest first: fast-path cards and
 * the ones the agent produced. */
function analysesIn(messages: Message[]): AnalysisResult[] {
  const out: AnalysisResult[] = []
  for (const msg of messages) {
    if (msg.kind === 'result') out.push(msg.result)
    else if (msg.kind === 'agent') {
      for (const s of msg.steps) if (s.analysis) out.push(s.analysis)
    }
  }
  return out
}
