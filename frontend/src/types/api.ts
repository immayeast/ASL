export interface Candidate {
  label: string
  score: number
  english?: string | null
}

export interface RecognitionResult {
  attempt_id: string
  method: string
  candidate_signs: Candidate[]
  quality: Record<string, unknown>
  model_version: string
  calibrated: boolean
  is_demo: boolean
  novelty?: number | null
  segment?: number[] | null
  mirrored: boolean
  sampling: string
  notes: string[]
}

export interface AcceptedOutcome {
  type: 'accepted'
  label: string
  english: string
  score: number
  calibrated: boolean
  attempt_ids: string[]
  confirmed_by_signer: boolean
  is_demo: boolean
  scope: 'isolated_sign'
  alternatives: Candidate[]
  explanation: string
}

export interface ClarificationOutcome {
  type: 'clarification'
  question: string
  options: Candidate[]
  allow_rerecord: boolean
  reason: string
  is_demo: boolean
}

export interface AbstainedOutcome {
  type: 'abstained'
  code: string
  reason: string
  suggestion?: string | null
  best_guess?: Candidate | null
  is_demo: boolean
}

export interface FailedOutcome {
  type: 'failed'
  code: string
  message: string
}

export type Outcome = AcceptedOutcome | ClarificationOutcome | AbstainedOutcome | FailedOutcome

export type SessionStatus = 'created' | 'media_ready' | 'queued' | 'running' | 'awaiting_clarification' | 'completed' | 'failed'

export interface Session {
  id: string
  created_at: string
  updated_at: string
  status: SessionStatus
  mode: string | null
  input: { kind: 'image' | 'video'; mime: string; size_bytes: number; duration_s: number; frame_count: number; retained?: boolean } | null
  outcome: Outcome | null
  model_version: string | null
  planner: string | null
  is_demo: boolean
  retain_media: boolean
  feedback: { verdict: string; corrected_label?: string | null } | null
  budget: { iterations_used: number; max_iterations: number; recognition_runs_used: number; max_recognition_runs: number } | null
  current_action: string | null
  phase: string | null
  attempts: RecognitionResult[]
  metrics: Record<string, number> | null
  demo_scenario: string | null
}

export interface TraceEvent {
  seq: number
  ts: string
  phase: string
  kind: 'phase' | 'observation' | 'decision' | 'tool_call' | 'tool_result' | 'policy' | 'state_change' | 'final' | 'error'
  title: string
  action?: string | null
  args?: Record<string, unknown> | null
  result?: Record<string, unknown> | null
  justification?: string | null
  state_changes?: Record<string, { from: unknown; to: unknown }> | null
  duration_ms?: number | null
  iteration?: number | null
  planner?: string | null
}

export interface SessionSummary {
  id: string
  created_at: string
  status: SessionStatus
  mode: string | null
  outcome_type: string | null
  label: string | null
  english: string | null
  model_version: string | null
  is_demo: boolean
  feedback_verdict: string | null
  corrected_label: string | null
}

export interface VocabSign {
  label: string
  english: string
  static: boolean
  hint: string
}

export interface RecognizerStatus {
  available: boolean
  reason: string
  model_version: string | null
  [k: string]: unknown
}

export interface SystemInfo {
  vocabulary: VocabSign[]
  vocabulary_version: string
  recognizers: Record<string, RecognizerStatus>
  planner: { planner: string; provider: string | null; model: string | null; data_sent: string }
  demo_mode: boolean
  demo_scenarios: Record<string, string>
  limits: { max_upload_mb: number; max_video_seconds: number; agent_max_iterations: number; agent_max_recognition_runs: number }
  privacy: { raw_media_retained_by_default: boolean; vision_runs_locally: boolean }
  hosted?: boolean
}

export interface ModeUsage {
  sessions: number
  completion_rate: number | null
  clarification_rate: number | null
  abstention_rate: number | null
  avg_tool_calls: number | null
  avg_recognition_runs: number | null
  avg_latency_ms: number | null
  feedback_on_accepted: number
  accepted_accuracy: number | null
}

export interface OfflineEvaluation {
  id: number
  created_at: string
  dataset: string
  synthetic: boolean
  report: {
    disclaimer: string
    planner: string
    model_version: string
    split?: string
    results: {
      systems: Record<string, Record<string, number | null>>
      paired: Record<string, number | null>
      fault_injection?: Record<string, number | null> | null
    }
  }
}

export interface EvaluationSummary {
  live_usage: { agent: ModeUsage; baseline: ModeUsage }
  live_usage_note: string
  offline_evaluations: OfflineEvaluation[]
}

// ---------------------------------------------------------------- live translation (WebSocket /api/live)
export interface LiveCandidate {
  label: string
  english: string
  score: number
}

export type LiveSignStatus = 'accepted' | 'uncertain' | 'unrecognized' | 'no_recognizer'

export interface LiveSign {
  type: 'sign'
  segment_id: number
  utterance_id: number
  status: LiveSignStatus
  reason: string
  label: string | null
  english: string | null
  score: number | null
  calibrated?: boolean
  mirrored?: boolean
  candidates: LiveCandidate[]
  start_ms: number
  end_ms: number
  latency_ms?: number
}

export interface LiveSentence {
  type: 'sentence'
  utterance_id: number
  text: string
  words: { segment_id: number; label: string; english: string; source: 'recognized' | 'chosen_from_context' }[]
  composer: string
  fallback_reason: string | null
}

export type LiveMessage =
  | { type: 'ready'; session_id: string; method: string | null; model_version: string | null; model_input?: string | null; signs: string[]; composer: string; notes: string[] }
  // points: each hand's 21 [x, y, depth]; pose: upper body [x, y] (MediaPipe pose 0-24); face: outline, brows, eyes, lips
  | { type: 'tracking'; t: number; hands: number; state: 'idle' | 'signing'; activity: number; points?: number[][][]; pose?: number[][]; face?: number[][] }
  | { type: 'sign_started'; segment_id: number; start_ms: number }
  | { type: 'partial'; segment_id: number; candidates: LiveCandidate[]; confident?: boolean }
  | { type: 'sign_discarded'; segment_id: number; reason: string }
  | LiveSign
  | { type: 'utterance_end'; utterance_id: number; signs: number; composing: boolean; end_reason?: string | null }
  | LiveSentence
  | { type: 'error'; code: string; message: string; fatal?: boolean }

// ---------------------------------------------------------------- conversation (WebSocket /api/conversation)
export type ReplyMode = 'asl' | 'words'

export type SignPlanItem =
  | { kind: 'sign'; label: string; english: string; hint: string | null; has_reference: boolean }
  | { kind: 'fingerspell'; word: string; letters: string[] }

/** One word of what the agent understood. Uncertain words carry the recognizer's other readings so the signer can
 * tap to fix them; label null means the agent left that sign out. */
export interface UnderstoodWord {
  segment_id: number
  label: string | null
  english: string | null
  source: 'recognized' | 'confirmed' | 'best_guess' | 'chosen_from_context' | 'left_out'
  status?: 'accepted' | 'uncertain'
  alternatives?: { label: string; english: string }[]
}

export interface AgentReply {
  type: 'agent_reply'
  utterance_id: number
  /** the language model that wrote this reply (null for offline replies) */
  agent_model?: string | null
  /** missed: nothing in the utterance was readable; a hint under the captions, not a turn of the conversation */
  kind: 'greeting' | 'reply' | 'clarify' | 'missed'
  text: string
  gloss: string[]
  signs: SignPlanItem[]
  agent: string
  understood: string | null
  words: UnderstoodWord[]
  options: { label: string; english: string }[]
  steps: { tool: string; summary: string; error?: boolean }[]
  confidence: 'clear' | 'partial' | 'unclear' | 'typed' | 'confirmed' | null
  /** other ways to read what was signed; tapping one sends {type: 'reading', utterance_id, index} */
  readings?: string[]
  /** short things the signer might say next; tapping one sends it as a message */
  suggestions?: string[]
  /** what the signer's eyebrows did: raised marks a yes/no question, lowered a wh-question */
  face?: { eyebrows: 'raised' | 'lowered'; question: 'yes/no' | 'wh' } | null
  fallback_reason: string | null
  latency_ms: number | null
}

export type ConversationMessage =
  | AgentReply
  | { type: 'agent_thinking'; utterance_id: number; input: 'signs' | 'text' | 'choice' | 'correction' | 'opening' }
  | { type: 'settings'; reply_mode: ReplyMode; learn?: boolean }
  | LearnedMessage
  | SpellingMessage

/** Fingerspelling: on while letters are being read (text is the reading so far), then off with the result. */
export interface SpellingMessage {
  type: 'spelling'
  on: boolean
  text: string
  confidence?: number
  target: { utterance_id: number; segment_id: number } | null
  practice?: string | null // practice: the word being spelled (saved to fit the reader to this signer, not sent on)
  practice_saved?: number | null // when off: how many practice spellings of that word are saved now
}

/** Acknowledges a correction: what the word was read as, what the signer said it was, and whether its landmarks
 * were saved as a training clip. */
export interface LearnedMessage {
  type: 'learned'
  utterance_id: number
  segment_id: number
  before: string | null
  after: string | null
  saved_clip: boolean
  learning: { corrections: number; confirmed: number; saved_clips: number } | null
}

/** A reference recording of one sign: 2D landmarks per frame, from the signer's point of view. */
export interface SignReference {
  label: string
  fps: number
  source?: string
  frames: { hands: { left?: number[][] | null; right?: number[][] | null }; pose: number[][] | null }[]
}
