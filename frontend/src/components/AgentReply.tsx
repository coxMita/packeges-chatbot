import { useState } from 'react'
import type { AnalysisResult, ToolStepState } from '../types'
import { Explanation } from './Explanation'
import { Chevron, Sparkle } from './Icons'
import { ToolStep } from './ToolStep'
import { VerdictCard } from './VerdictCard'

interface Props {
  text: string
  streaming: boolean
  steps: ToolStepState[]
  errors: string[]
}

const TIER_LABEL = { malicious: 'Malicious', suspicious: 'Suspicious', clean: 'No threat found' } as const

/**
 * An agent answer: the live tool steps, a verdict card per analysed package
 * (collapsed when there are several), then the model's prose.
 */
export function AgentReply({ text, streaming, steps, errors }: Props) {
  const analyses = steps.filter((s) => s.analysis).map((s) => s.analysis as AnalysisResult)
  const running = steps.some((s) => s.status === 'running')

  return (
    <>
      {steps.length > 0 && (
        <div className="tool-steps" aria-live="polite" aria-label="Tools the assistant used">
          {steps.map((s) => <ToolStep key={s.id} step={s} />)}
        </div>
      )}

      {analyses.length === 1 && <VerdictCard result={analyses[0]} />}
      {analyses.length > 1 && (
        <div className="card-stack">
          {analyses.map((a, i) => <CollapsedCard key={`${a.package}@${a.version}-${i}`} result={a} />)}
        </div>
      )}

      {(text || (streaming && !running)) && (
        <div className="reply">
          <div className="reply-label"><Sparkle /> Answer</div>
          <Explanation text={text} streaming={streaming} />
        </div>
      )}

      {errors.map((e, i) => <div className="msg-error" key={i}>{e}</div>)}
    </>
  )
}

function CollapsedCard({ result }: { result: AnalysisResult }) {
  const [open, setOpen] = useState(false)
  const tier = result.assessment?.tier ?? (result.verdict === 'malicious' ? 'malicious' : 'clean')
  return (
    <div className="card-fold">
      <button className="card-fold-head" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <i className={`tool-dot ${tier}`} aria-hidden />
        <span className="card-fold-name">
          {result.package} <span className="pkg-version">{result.version}</span>
        </span>
        <span className={`card-fold-tier tone-${tier}`}>{TIER_LABEL[tier]}</span>
        <Chevron open={open} />
      </button>
      {open && <VerdictCard result={result} />}
    </div>
  )
}
