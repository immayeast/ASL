import { useCallback, useEffect, useRef, useState } from 'react'
import { Badge, Button } from '../components/ui'
import { useLiveTranslation, type LiveState, type SpeechMode, type Stamped } from '../hooks/useLiveTranslation'
import { useSpeech } from '../hooks/useSpeech'
import { pct } from '../lib/format'
import type { LiveSign } from '../types/api'

const HAND_LINKS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]
const WORD_MS = 4500 // how long a floating word stays on screen
const SENTENCE_MS = 9000 // how long a sentence stays as the subtitle

/** Draws the hand landmarks the server found, so the signer can see they are being tracked.
 * Points are normalized to the camera frame, which the <video> shows with object-cover. */
function HandOverlay({ points, signing, video }: { points: number[][][]; signing: boolean; video: HTMLVideoElement | null }) {
  const ref = useRef<HTMLCanvasElement | null>(null)
  useEffect(() => {
    const c = ref.current
    const ctx = c?.getContext?.('2d')
    if (!c || !ctx) return
    const w = (c.width = c.clientWidth)
    const h = (c.height = c.clientHeight)
    ctx.clearRect(0, 0, w, h)
    const vw = video?.videoWidth || w
    const vh = video?.videoHeight || h
    const scale = Math.max(w / vw, h / vh)
    const [dw, dh] = [vw * scale, vh * scale]
    const [ox, oy] = [(w - dw) / 2, (h - dh) / 2]
    ctx.strokeStyle = signing ? 'rgba(45,212,191,0.9)' : 'rgba(255,255,255,0.45)'
    ctx.fillStyle = ctx.strokeStyle
    ctx.lineWidth = 2
    for (const hand of points) {
      const p = hand.map(([x, y]) => [ox + x * dw, oy + y * dh])
      for (const [a, b] of HAND_LINKS) {
        if (!p[a] || !p[b]) continue
        ctx.beginPath()
        ctx.moveTo(p[a][0], p[a][1])
        ctx.lineTo(p[b][0], p[b][1])
        ctx.stroke()
      }
      for (const [x, y] of p) ctx.fillRect(x - 2, y - 2, 4, 4)
    }
  }, [points, signing, video])
  return <canvas ref={ref} aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full" style={{ transform: 'scaleX(-1)' }} />
}

/** A clock that ticks while ``active``, for fading captions and the call timer. */
function useNow(active: boolean, everyMs = 500) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const id = window.setInterval(() => setNow(Date.now()), everyMs)
    return () => window.clearInterval(id)
  }, [active, everyMs])
  return now
}

/** Signs float up over the video as they are recognized, then fade away. */
function FloatingWords({ signs, now }: { signs: Stamped<LiveSign>[]; now: number }) {
  const visible = signs.filter((s) => now - s.at < WORD_MS).slice(-5)
  return (
    <ol aria-label="Live captions" aria-live="polite" className="pointer-events-none flex flex-wrap items-end justify-center gap-3 px-6">
      {visible.map((s, i) => {
        const tilt = ((s.segment_id * 37) % 7) - 3 // a little variety so words don't stack in a straight line
        const base = 'float-word rounded-2xl px-5 py-2.5 text-2xl font-semibold shadow-lg backdrop-blur-md sm:text-4xl'
        const style = { animationDuration: `${WORD_MS}ms`, rotate: `${tilt * 0.6}deg`, marginBottom: `${(i % 2) * 18}px` }
        if (s.status === 'accepted')
          return (
            <li key={s.segment_id} className={`${base} bg-white/85 text-ink`} style={style} title={pct(s.score)}>
              {s.english}
            </li>
          )
        if (s.status === 'uncertain')
          return (
            <li key={s.segment_id} className={`${base} bg-amber-100/80 text-amber-950`} style={style}
              title={`Not sure. Candidates: ${s.candidates.map((c) => `${c.english} ${pct(c.score)}`).join(', ')}`}>
              {s.english}? <span className="sr-only">(uncertain)</span>
            </li>
          )
        return (
          <li key={s.segment_id} className={`${base} bg-black/40 text-white/70`} style={style} title={s.reason}>
            <span aria-hidden="true">?</span>
            <span className="sr-only">Sign not recognized</span>
          </li>
        )
      })}
    </ol>
  )
}

function elapsed(startedAt: number | null, now: number) {
  const s = startedAt === null ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

function Transcript({ state, onClear }: { state: LiveState; onClear: () => void }) {
  const byUtterance = new Map(state.sentences.map((s) => [s.utterance_id, s]))
  const utterances = [...new Set(state.signs.map((s) => s.utterance_id))].filter((u) => u !== state.utterance || byUtterance.has(u))
  if (utterances.length === 0) return <p className="text-sm opacity-70">Sentences will appear here when you pause.</p>
  return (
    <div className="space-y-3">
      <ol aria-label="Translated sentences" className="space-y-3">
        {[...utterances].reverse().map((u) => {
          const sentence = byUtterance.get(u)
          const glosses = state.signs.filter((s) => s.utterance_id === u && (s.status === 'accepted' || s.status === 'uncertain'))
          return (
            <li key={u} className="space-y-1">
              <p className="text-lg font-semibold">
                {sentence ? sentence.text || <span className="text-sm font-normal opacity-70">No confident signs in this sentence.</span> : '…'}
              </p>
              <p className="flex flex-wrap items-center gap-2 text-xs opacity-80">
                <span>Signs: {glosses.map((g) => (g.status === 'accepted' ? g.english : `${g.english}?`)).join(' · ') || 'none'}</span>
                {sentence && (
                  <Badge tone={sentence.composer === 'rule' ? 'neutral' : 'good'}>
                    {sentence.composer === 'rule' ? 'word by word' : `phrased by ${sentence.composer.replace('llm:', '')}`}
                  </Badge>
                )}
                {sentence?.words.some((w) => w.source === 'chosen_from_context') && <Badge tone="warn">a guess was picked from context</Badge>}
              </p>
            </li>
          )
        })}
      </ol>
      <Button variant="ghost" onClick={onClear} className="!text-current opacity-80 hover:!bg-white/10">
        Clear transcript
      </Button>
    </div>
  )
}

const SPEECH_LABEL: Record<SpeechMode, string> = { signs: 'each sign', sentences: 'sentences', off: 'off' }

function RoundButton({ label, onClick, tone = 'glass', children, disabled, pressed }: {
  label: string; onClick: () => void; tone?: 'glass' | 'end'; children: React.ReactNode; disabled?: boolean; pressed?: boolean
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={pressed}
      title={label}
      onClick={onClick}
      disabled={disabled}
      className={`grid h-14 w-14 place-items-center rounded-full text-xl text-white shadow-lg transition-colors disabled:opacity-40 ${
        tone === 'end' ? 'bg-red-600 hover:bg-red-500' : `backdrop-blur-md ${pressed ? 'bg-white/40' : 'bg-white/20 hover:bg-white/30'}`
      }`}
    >
      {children}
    </button>
  )
}

export function LivePage() {
  const speech = useSpeech()
  const [speechMode, setSpeechMode] = useState<SpeechMode>('signs')
  const [showTranscript, setShowTranscript] = useState(false)
  const { state, start, stop, endSentence, clear, attachVideo } = useLiveTranslation({ speechMode, speak: speech.enqueue })
  const [video, setVideo] = useState<HTMLVideoElement | null>(null)
  const videoRef = useCallback(
    (el: HTMLVideoElement | null) => {
      attachVideo(el)
      setVideo(el)
    },
    [attachVideo],
  )
  const on = state.status === 'live' || state.status === 'starting'
  const now = useNow(on)
  const latest = state.sentences[state.sentences.length - 1]
  const subtitle = latest?.text && now - latest.at < SENTENCE_MS ? latest : null
  const top = state.partial?.candidates[0]

  useEffect(() => {
    if (!on) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && stop()
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
    }
  }, [on, stop])

  const cycleSpeech = () => setSpeechMode((m) => (m === 'signs' ? 'sentences' : m === 'sentences' ? 'off' : 'signs'))

  return (
    <div className="space-y-6">
      {/* Lobby: shown before and after a call */}
      <div className="mx-auto max-w-2xl space-y-5 rounded-3xl border border-line bg-white p-6 text-center shadow-[0_1px_2px_rgba(0,0,0,0.03)] sm:p-10">
        <div aria-hidden="true" className="mx-auto grid h-16 w-16 place-items-center rounded-full bg-accent-soft text-3xl">🤟</div>
        <div className="space-y-2">
          <h2 className="text-2xl font-semibold tracking-tight">Live translation</h2>
          <p className="text-sm text-muted">
            Sign to the camera like a video call. Each sign floats up on screen (and is spoken) as soon as you finish it; when you pause, the signs
            become a sentence. Leave a short pause between signs. Only the supported vocabulary is recognized, and this is not a substitute for a
            qualified interpreter.
          </p>
        </div>
        {state.error && !on && (
          <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">
            {state.error}
          </p>
        )}
        <div className="flex flex-wrap items-center justify-center gap-3">
          <Button variant="primary" onClick={start} className="!rounded-full !px-6 !py-3 !text-base">
            Start live translation
          </Button>
          <label className="flex items-center gap-2 text-sm text-muted">
            Speak
            <select
              aria-label="Speak"
              value={speechMode}
              onChange={(e) => setSpeechMode(e.target.value as SpeechMode)}
              disabled={!speech.supported}
              className="rounded-lg border border-line bg-white px-2 py-1.5 text-ink"
            >
              <option value="signs">each sign</option>
              <option value="sentences">sentences</option>
              <option value="off">off</option>
            </select>
          </label>
        </div>
        <p className="text-xs text-muted">Frames are processed in memory on the ASL Bridge server and never stored. The microphone is never used.</p>
      </div>
      {!on && state.signs.length > 0 && (
        <section aria-labelledby="last-call" className="mx-auto max-w-2xl rounded-3xl border border-line bg-white p-6">
          <h2 id="last-call" className="mb-3 text-sm font-semibold uppercase tracking-wide text-muted">Last call</h2>
          <Transcript state={state} onClear={clear} />
        </section>
      )}

      {/* Call: full-screen camera with floating captions */}
      {on && (
        <div role="dialog" aria-modal="true" aria-label="Live translation call" className="fixed inset-0 z-50 overflow-hidden bg-black text-white">
          <video ref={videoRef} muted playsInline aria-label="Live camera preview" className="absolute inset-0 h-full w-full object-cover" style={{ transform: 'scaleX(-1)' }} />
          <HandOverlay points={state.points} signing={state.signing} video={video} />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-black/60 to-transparent" />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 h-72 bg-gradient-to-t from-black/70 to-transparent" />

          <div className="absolute inset-x-0 top-0 flex items-start justify-between gap-3 p-4 sm:p-6">
            <div className="flex items-center gap-2 rounded-full bg-black/40 px-3 py-1.5 text-sm font-medium backdrop-blur-md">
              <span className={`h-2.5 w-2.5 rounded-full ${state.signing ? 'animate-pulse bg-teal-400' : state.hands ? 'bg-white' : 'bg-stone-500'}`} aria-hidden="true" />
              {state.status === 'starting' ? 'Connecting…' : state.signing ? 'Signing…' : state.hands ? 'Watching your hands' : 'No hands in view'}
            </div>
            <div className="text-right">
              <p className="text-lg font-semibold drop-shadow">ASL Bridge</p>
              <p className="text-sm tabular-nums opacity-80" aria-label="Call length">{elapsed(state.startedAt, now)}</p>
            </div>
          </div>

          {state.notes.length > 0 && (
            <ul className="absolute left-1/2 top-20 w-[min(90%,36rem)] -translate-x-1/2 space-y-1 rounded-2xl bg-amber-50/90 px-4 py-2 text-center text-xs text-amber-950 backdrop-blur-md">
              {state.notes.slice(0, 1).map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          )}
          {state.error && (
            <p role="alert" className="absolute left-1/2 top-36 w-[min(90%,32rem)] -translate-x-1/2 rounded-2xl bg-red-600/90 px-4 py-2 text-center text-sm">
              {state.error}
            </p>
          )}

          <div className="absolute inset-x-0 bottom-28 flex flex-col items-center gap-4 sm:bottom-32">
            {state.signing && top && (
              <p className="rounded-full bg-black/40 px-4 py-1 text-base italic backdrop-blur-md">
                maybe “{top.english}” <span className="opacity-70">{pct(top.score)}</span>
              </p>
            )}
            <FloatingWords signs={state.signs} now={now} />
            {(subtitle || state.composing.length > 0) && (
              <p aria-live="polite" className="max-w-[min(92%,48rem)] rounded-2xl bg-black/55 px-6 py-3 text-center text-2xl font-medium leading-snug backdrop-blur-md sm:text-3xl">
                {subtitle ? subtitle.text : <span className="text-lg opacity-70">Putting the sentence together…</span>}
              </p>
            )}
          </div>

          <div className="absolute inset-x-0 bottom-0 flex items-center justify-center gap-4 p-6 sm:gap-6">
            <RoundButton label="End sentence" onClick={endSentence} disabled={state.status !== 'live'}>↵</RoundButton>
            <RoundButton label={`Speak: ${SPEECH_LABEL[speechMode]}`} onClick={cycleSpeech} disabled={!speech.supported} pressed={speechMode !== 'off'}>
              {speechMode === 'off' ? '🔇' : speechMode === 'signs' ? '🔊' : '💬'}
            </RoundButton>
            <RoundButton label="Transcript" onClick={() => setShowTranscript((v) => !v)} pressed={showTranscript}>☰</RoundButton>
            <RoundButton label="End call" onClick={stop} tone="end">
              <svg aria-hidden="true" viewBox="0 0 24 24" className="h-7 w-7 rotate-[135deg] fill-current">
                <path d="M6.6 10.8a15.1 15.1 0 0 0 6.6 6.6l2.2-2.2a1 1 0 0 1 1-.25 11.4 11.4 0 0 0 3.6.57 1 1 0 0 1 1 1V20a1 1 0 0 1-1 1A17 17 0 0 1 3 4a1 1 0 0 1 1-1h3.5a1 1 0 0 1 1 1c0 1.25.2 2.45.57 3.57a1 1 0 0 1-.25 1z" />
              </svg>
            </RoundButton>
          </div>

          {showTranscript && (
            <aside aria-label="Transcript" className="absolute bottom-28 right-4 top-24 w-[min(90%,22rem)] overflow-y-auto rounded-2xl bg-black/75 p-4 sm:right-6">
              <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide opacity-80">Transcript</h2>
              <Transcript state={state} onClear={clear} />
            </aside>
          )}
        </div>
      )}
    </div>
  )
}
