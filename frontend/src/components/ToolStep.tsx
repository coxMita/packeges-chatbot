import type { ReactNode } from 'react'
import type { ToolStepState } from '../types'

/**
 * One line per tool the agent called: a spinner while it runs, then what it
 * found. The verdict in a finished line comes from the tool, never the model.
 */
export function ToolStep({ step }: { step: ToolStepState }) {
  const running = step.status === 'running'
  const tone = toneOf(step)
  return (
    <div className={`tool-step ${step.status}`}>
      {running ? <span className="spinner small" aria-hidden /> : <i className={`tool-dot ${tone}`} aria-hidden />}
      <span className="tool-label">
        {running ? <>{doing(step)}…</> : done(step)}
      </span>
      {!running && step.status === 'ok' && step.summary && (
        <span className={`tool-summary tone-${tone}`}>{shortSummary(step)}</span>
      )}
      {step.status === 'error' && <span className="tool-summary tone-malicious">{step.error}</span>}
    </div>
  )
}

const s = (v: unknown) => <code>{String(v ?? '')}</code>

/** "Analysing `flaskk`" -- the running label, built from the call's arguments. */
function doing(step: ToolStepState): ReactNode {
  const a = step.args
  switch (step.name) {
    case 'analyze_package': return <>Analysing {s(a.spec)}</>
    case 'compare_versions': return <>Comparing {s(a.name)} {String(a.version_a)} and {String(a.version_b)}</>
    case 'scan_dependencies': return <>Checking the dependencies of {s(a.spec)}</>
    case 'package_metadata': return <>Looking up {s(a.name)} on PyPI</>
    case 'check_known_malicious': return <>Checking the malware lists for {s(a.name)}</>
    case 'typosquat_check': return <>Checking {s(a.name)} against popular names</>
    case 'explain_feature': return <>Looking up {s(a.feature)}</>
    default: return <>Running {step.name}</>
  }
}

function done(step: ToolStepState): ReactNode {
  const a = step.args
  const d = (step.data ?? {}) as Record<string, unknown>
  switch (step.name) {
    case 'analyze_package': return <>Analysed {s(step.analysis ? step.analysis.package : a.spec)}</>
    case 'compare_versions': return <>Compared {s(a.name)}</>
    case 'scan_dependencies': return <>Checked {typeof d.n_scanned === 'number' ? d.n_scanned : ''} dependencies of {s(a.spec)}</>
    case 'package_metadata': return <>Looked up {s(a.name)}</>
    case 'check_known_malicious': return <>Malware lists for {s(a.name)}</>
    case 'typosquat_check': return <>Typosquat check for {s(a.name)}</>
    case 'explain_feature': return <>Feature {s(a.feature)}</>
    default: return <>{step.name}</>
  }
}

/** The part of the server's one-line summary worth repeating after the label. */
function shortSummary(step: ToolStepState): string {
  const text = step.summary ?? ''
  if (step.name === 'analyze_package' && step.analysis) {
    return step.analysis.assessment?.tier ?? step.analysis.verdict
  }
  if (step.name === 'scan_dependencies') return text.split(' · ').slice(1).join(' · ') || text
  if (step.name === 'explain_feature') return text.split(' · ').slice(1).join(' · ') || text
  return text
}

function toneOf(step: ToolStepState): string {
  if (step.status === 'error') return 'malicious'
  if (step.analysis) {
    const tier = step.analysis.assessment?.tier ?? (step.analysis.verdict === 'malicious' ? 'malicious' : 'clean')
    return tier
  }
  const d = (step.data ?? {}) as Record<string, any>
  if (step.name === 'scan_dependencies' && d.counts) {
    return d.counts.malicious ? 'malicious' : d.counts.suspicious ? 'suspicious' : 'clean'
  }
  if (step.name === 'compare_versions' && d.b) return d.b.tier
  if (step.name === 'check_known_malicious') return d.known_malicious ? 'malicious' : 'neutral'
  if (step.name === 'typosquat_check') {
    const dist = d.pkg_typosquat_distance
    return typeof dist === 'number' && dist >= 1 && dist <= 2 ? 'suspicious' : 'neutral'
  }
  return 'neutral'
}
