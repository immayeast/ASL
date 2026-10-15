import { useId, useState } from 'react'
import { useSpeech } from '../hooks/useSpeech'
import type { Session, VocabSign } from '../types/api'
import { Badge, Button, DemoBanner, Panel } from './ui'
import { pct, prettyLabel } from '../lib/format'

const ACTION_TEXT: Record<string, string> = {
  check_input_quality: 'Checking input quality',
  inspect_frames: 'Re-examining frames for hands',
  inspect_segment: 'Locating the signing segment',
  run_recognition: 'Running recognition',
  compare_candidates: 'Comparing candidates',
  request_clarification: 'Preparing a question',
  finalize_interpretation: 'Finalizing',
  abstain: 'Deciding to abstain',
}

const ABSTAIN_TITLE: Record<string, string> = {
  no_hands_detected: 'No hands were detected',
  no_recognizer_for_input: 'No recognizer is available for this input',
  possibly_unsupported_sign: 'This may be a sign outside the supported vocabulary',
  low_confidence: 'Not confident enough to interpret',
  ambiguous: 'Too ambiguous to interpret',
  budget_exhausted: 'Not enough evidence within the step budget',
  signer_rejected_candidates: 'None of the candidates were right',
  rerecord_requested: 'Ready for a new recording',
  no_evidence: 'No usable recognition result',
}

export function InterpretationPanel({
  session,
  busy,
  error,
  vocabulary,
  onClarify,
  onFeedback,
  onDelete,
}: {
  session: Session | null
  busy: boolean
  error: string | null
  vocabulary: VocabSign[]
  onClarify: (choice: 'select' | 'none_of_these' | 'rerecord', label?: string) => void
  onFeedback: (verdict: 'correct' | 'incorrect' | 'unsure', corrected: string | null, allowEval: boolean) => void
  onDelete: () => void
}) {
  const speech = useSpeech()
  const [copied, setCopied] = useState(false)
  const o = session?.outcome
  const isDemo = !!session?.is_demo

  let body: React.ReactNode
  if (error) {
    body = (
      <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">
        {error}
      </p>
    )
  } else if (!session) {
    body = <p className="text-sm text-muted">Upload or record one sign, then choose Interpret. The result will appear here as text.</p>
  } else if (busy || !o) {
    body = (
      <div className="flex items-center gap-3 text-sm">
        <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-accent" aria-hidden="true" />
        <span>{session.current_action ? ACTION_TEXT[session.current_action] ?? session.current_action : 'Working'}…</span>
      </div>
    )
  } else if (o.type === 'accepted') {
    const text = o.english
    body = (
      <div className="fade-in space-y-4">
        <div className="flex flex-wrap gap-2">
          <Badge tone={o.confirmed_by_signer ? 'good' : o.calibrated ? 'good' : 'warn'}>
            {o.confirmed_by_signer ? 'Confirmed by signer' : o.calibrated ? 'Confident' : 'Accepted (uncalibrated score)'}
          </Badge>
          <Badge>Isolated sign</Badge>
          {session.mode === 'baseline' && <Badge tone="warn">Baseline: not verified</Badge>}
        </div>
        <p className="text-4xl font-semibold tracking-tight" aria-live="polite">
          “{text}”
        </p>
        <p className="text-sm text-muted">
          Recognized sign <strong className="text-ink">{prettyLabel(o.label)}</strong> ·{' '}
          {o.calibrated ? `calibrated probability ${pct(o.score)}` : `model score ${o.score.toFixed(2)} (not a probability)`}
        </p>
        <div className="flex flex-wrap gap-2">
          {speech.supported && (
            <Button onClick={() => (speech.speaking ? speech.cancel() : speech.speak(text))} aria-pressed={speech.speaking}>
              {speech.speaking ? 'Stop audio' : 'Play audio'}
            </Button>
          )}
          <Button
            onClick={async () => {
              await navigator.clipboard?.writeText(text)
              setCopied(true)
              window.setTimeout(() => setCopied(false), 1500)
            }}
          >
            {copied ? 'Copied' : 'Copy text'}
          </Button>
        </div>
        <p className="text-sm text-muted">{o.explanation}</p>
        {o.alternatives.length > 0 && (
          <div>
            <p className="text-xs font-medium uppercase tracking-wide text-muted">Other candidates</p>
            <ul className="mt-1 flex flex-wrap gap-2 text-sm">
              {o.alternatives.map((c) => (
                <li key={c.label} className="rounded-md bg-stone-100 px-2 py-1">
                  {prettyLabel(c.label)} <span className="text-muted">{c.score.toFixed(2)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    )
  } else if (o.type === 'clarification') {
    body = (
      <div className="fade-in space-y-3">
        <Badge tone="warn">Needs your confirmation</Badge>
        <p className="text-xl font-semibold" aria-live="polite">
          {o.question}
        </p>
        <p className="text-sm text-muted">The evidence was not strong enough to choose on its own. Signer, please pick the sign you made.</p>
        <div className="flex flex-wrap gap-2">
          {o.options.map((c) => (
            <Button key={c.label} variant="primary" onClick={() => onClarify('select', c.label)}>
              {c.english ?? prettyLabel(c.label)} <span className="text-xs opacity-70">({c.score.toFixed(2)})</span>
            </Button>
          ))}
          <Button onClick={() => onClarify('none_of_these')}>None of these</Button>
          <Button variant="ghost" onClick={() => onClarify('rerecord')}>
            I'll record again
          </Button>
        </div>
      </div>
    )
  } else if (o.type === 'abstained') {
    body = (
      <div className="fade-in space-y-3">
        <Badge tone="bad">No interpretation</Badge>
        <p className="text-xl font-semibold" aria-live="polite">
          {ABSTAIN_TITLE[o.code] ?? 'No interpretation'}
        </p>
        <p className="text-sm text-muted">{o.reason}</p>
        {o.suggestion && <p className="text-sm">{o.suggestion}</p>}
        {o.best_guess && (
          <p className="text-sm text-muted">
            Closest candidate, not confirmed: {prettyLabel(o.best_guess.label)} ({o.best_guess.score.toFixed(2)}). Do not rely on it.
          </p>
        )}
      </div>
    )
  } else {
    body = (
      <p role="alert" className="text-sm text-red-800">
        Processing failed: {o.message}
      </p>
    )
  }

  const done = session && !busy && o && (session.status === 'completed' || session.status === 'created')
  return (
    <Panel
      title="2 · Interpretation"
      id="interp-heading"
      aside={session && !busy ? (
        <Button variant="ghost" onClick={onDelete} aria-label="Delete this session and its data">
          Delete
        </Button>
      ) : null}
    >
      <div className="space-y-4">
        {isDemo && <DemoBanner />}
        <div role="status" aria-live="polite" aria-atomic="false">
          {body}
        </div>
        {done && o?.type !== 'failed' && session.status === 'completed' && !session.feedback && (
          <FeedbackForm vocabulary={vocabulary} onSubmit={onFeedback} predicted={o?.type === 'accepted' ? o.label : null} />
        )}
        {session?.feedback && (
          <p className="text-sm text-emerald-800" role="status">
            Thanks. Your feedback was saved for evaluation{session.feedback.corrected_label ? ` (correction: ${prettyLabel(session.feedback.corrected_label)})` : ''}. It is never used to retrain automatically.
          </p>
        )}
      </div>
    </Panel>
  )
}

function FeedbackForm({
  vocabulary,
  predicted,
  onSubmit,
}: {
  vocabulary: VocabSign[]
  predicted: string | null
  onSubmit: (v: 'correct' | 'incorrect' | 'unsure', corrected: string | null, allowEval: boolean) => void
}) {
  const [correcting, setCorrecting] = useState(false)
  const [label, setLabel] = useState('')
  const [allow, setAllow] = useState(true)
  const ids = { sel: useId(), allow: useId() }
  return (
    <div className="rounded-xl border border-line bg-stone-50 p-4">
      <p className="text-sm font-medium">{predicted ? 'Was this right?' : 'What did you sign?'}</p>
      <div className="mt-2 flex flex-wrap gap-2">
        {predicted && (
          <Button onClick={() => onSubmit('correct', null, allow)} variant="secondary">
            Correct
          </Button>
        )}
        <Button onClick={() => setCorrecting(true)} variant="secondary">
          {predicted ? 'Incorrect' : 'Tell us the sign'}
        </Button>
        <Button onClick={() => onSubmit('unsure', null, allow)} variant="ghost">
          Not sure
        </Button>
      </div>
      {correcting && (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <label htmlFor={ids.sel} className="text-sm">
            The sign was
          </label>
          <select id={ids.sel} value={label} onChange={(e) => setLabel(e.target.value)} className="rounded-lg border border-line bg-white px-2 py-1.5 text-sm">
            <option value="">Not in the vocabulary</option>
            {vocabulary.map((v) => (
              <option key={v.label} value={v.label}>
                {v.english}
              </option>
            ))}
          </select>
          <Button variant="primary" onClick={() => onSubmit('incorrect', label || null, allow)}>
            Save correction
          </Button>
        </div>
      )}
      <div className="mt-3 flex items-center gap-2">
        <input id={ids.allow} type="checkbox" checked={allow} onChange={(e) => setAllow(e.target.checked)} className="h-4 w-4" />
        <label htmlFor={ids.allow} className="text-xs text-muted">
          Use this anonymized feedback in evaluation metrics
        </label>
      </div>
    </div>
  )
}
