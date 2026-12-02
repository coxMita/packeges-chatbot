/**
 * How common the observed value was among the packages the model trained on:
 * the share of malicious and of benign training packages at or beyond it.
 */
export interface TrainingContext {
  /** 'le': share with a value <= this one; 'ge': >= this one. */
  tail: 'le' | 'ge'
  malicious_share: number
  benign_share: number
  /** malicious_share / benign_share, capped at 999. */
  ratio: number
  n_malicious: number
  n_benign: number
}

export interface Evidence {
  feature: string
  value: number
  contribution: number
  direction: 'malicious' | 'benign'
  description: string
  training?: TrainingContext | null
}

export interface Metadata {
  summary: string
  author: string
  home_page: string
  n_releases: number
  sdist_bytes: number
  upload_time: string
}

export interface Neighbour {
  package: string
  version: string
  label: 'malicious' | 'benign'
  pool: string
  similarity: number
}

export interface CodeMatch {
  similarity: number
  query_file: string
  query_code: string
  known_package: string
  known_version: string
  known_label: 'malicious' | 'benign'
  known_file: string
  known_code: string
}

/** Nearest known training packages by code embedding -- a second opinion. */
export interface Similarity {
  malicious_percent: number
  k: number
  n_malicious: number
  neighbours: Neighbour[]
  matches: CodeMatch[]
  n_files_compared: number
}

/** Both methods combined, calibrated on held-out data (backend/assess.py). */
export interface Assessment {
  tier: 'malicious' | 'suspicious' | 'clean'
  classifier_flags: boolean
  similarity_flags: boolean | null
  /** Percent, re-weighted to a random-PyPI prior (prior_low). */
  chance_low: number
  /** Percent, re-weighted to an already-suspected prior (prior_high). */
  chance_high: number
  prior_low: number
  prior_high: number
  basis: string
  novel_malware_caught: string
  has_capability?: boolean
  /** True when a red flag (rule_flags) raised the tier above the models'. */
  raised_by_rule?: boolean
}

export interface ScanHit {
  line: number
  category: string
  label: string
  call: string
  code: string
}

export interface ScannedFile {
  path: string
  loc: number
  score: number
  runs_at_install: boolean
  is_test: boolean
  categories: { id: string; label: string }[]
  hits: ScanHit[]
}

/** Where in the package the suspicious operations sit (ml/file_scan.py). */
export interface FileScan {
  n_files_scanned: number
  n_files_flagged: number
  files: ScannedFile[]
}

/** A concrete malicious capability found in the code (ml/behaviour.py). */
export interface Capability {
  feature: string
  count: number
  description: string
}

export interface AnalysisResult {
  package: string
  version: string
  metadata: Metadata
  verdict: 'malicious' | 'benign'
  /** Percentage, 0-100. Distance from the decision boundary, not the raw probability. */
  confidence: number
  malicious_probability: number
  threshold: number
  model_agreement: string | null
  embed_probability: number | null
  evidence: Evidence[]
  capabilities?: Capability[]
  similarity: Similarity | null
  assessment: Assessment | null
  file_scan?: FileScan | null
  /** Hard rules outside the classifier (ml/rules.py); they only raise the tier. */
  rule_flags?: RuleFlag[]
}

export interface RuleFlag {
  rule: 'dependency' | 'credential' | 'shadowing' | 'typosquat'
  /** 'suspicious' raises a clean verdict to suspicious; 'info' is shown only. */
  severity: 'suspicious' | 'info'
  message: string
  evidence: string
}

export interface Health {
  model_loaded: boolean
  llm_available: boolean
  llm_model: string
  agent_model?: string
  tools_connected?: boolean
  n_features: number
  similarity_ready: boolean
  calibration_ready: boolean
}

export type Message =
  | { kind: 'user'; id: string; text: string }
  | { kind: 'error'; id: string; text: string }
  | { kind: 'result'; id: string; result: AnalysisResult; explanation: string; streaming: boolean }
  | { kind: 'answer'; id: string; text: string; streaming: boolean; about?: string }
  | { kind: 'agent'; id: string; text: string; streaming: boolean; steps: ToolStepState[]; errors: string[] }

/** One MCP tool call the agent made, as the UI tracks it. */
export interface ToolStepState {
  id: string
  name: string
  args: Record<string, unknown>
  status: 'running' | 'ok' | 'error'
  summary?: string
  error?: string
  /** Present for analyze_package: the same payload /api/analyze returns. */
  analysis?: AnalysisResult
  data?: unknown
}

/** Typed server-sent events from /api/agent. */
export type AgentEvent =
  | { type: 'tool_call'; name: string; args: Record<string, unknown> }
  | { type: 'tool_result'; name: string; ok: true; summary?: string; analysis?: AnalysisResult; data?: unknown }
  | { type: 'tool_result'; name: string; ok: false; error: string }
  | { type: 'text'; text: string }
  | { type: 'error'; error: string }

/** One prior turn of the conversation, as the follow-up chat sees it. */
export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
}
