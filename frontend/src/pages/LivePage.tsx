import { useCallback, useEffect, useRef, useState } from 'react'
import { Badge, Button, Panel } from '../components/ui'
import { useLiveTranslation, type SpeechMode } from '../hooks/useLiveTranslation'
import { useSpeech } from '../hooks/useSpeech'
import { pct } from '../lib/format'
import type { LiveSign } from '../types/api'

const HAND_LINKS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]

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
    ctx.strokeStyle = signing ? '#2dd4bf' : 'rgba(255,255,255,0.7)'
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

function Word({ sign }: { sign: LiveSign }) {
  const alt = sign.candidates.map((c) => `${c.english} ${pct(c.score)}`).join(', ')
  if (sign.status === 'accepted')
    return (
      <li className="fade-in rounded-lg bg-ink px-2.5 py-1 text-white" title={`${pct(sign.score)}${sign.mirrored ? ', mirrored' : ''}`}>
        {sign.english}
      </li>
    )
  if (sign.status === 'uncertain')
    return (
      <li className="fade-in rounded-lg bg-amber-50 px-2.5 py-1 text-amber-900 ring-1 ring-amber-200" title={`Not sure. Candidates: ${alt}`}>
        {sign.english}? <span className="sr-only">(uncertain)</span>
      </li>
    )
  return (
    <li className="fade-in rounded-lg bg-stone-100 px-2.5 py-1 text-stone-500" title={sign.reason}>
      <span aria-hidden="true">?</span>
      <span className="sr-only">Sign not recognized</span>
    </li>
  )
}

export function LivePage() {
  const speech = useSpeech()
  const [speechMode, setSpeechMode] = useState<SpeechMode>('signs')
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
  const current = state.signs.filter((s) => s.utterance_id === state.utterance)
  const top = state.partial?.candidates[0]
  const byUtterance = new Map(state.sentences.map((s) => [s.utterance_id, s]))
  const utterances = [...new Set(state.signs.map((s) => s.utterance_id))].filter((u) => u !== state.utterance || byUtterance.has(u))

  return (
    <div className="space-y-6">
      <div role="note" className="rounded-xl border border-line bg-white p-4 text-sm text-muted">
        <strong className="text-ink">Live translation.</strong> Sign naturally with a short pause between signs. Each sign is captioned (and spoken)
        as soon as you finish it; when you pause longer, the signs are turned into a sentence. Only the supported vocabulary is recognized, one sign at
        a time. This is not a substitute for a qualified interpreter.
      </div>
      {state.notes.length > 0 && (
        <ul className="space-y-1 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          {state.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
      <div className="grid gap-6 lg:grid-cols-2">
        <Panel title="Camera" id="live-camera">
          <div className="space-y-3">
            <div className="relative aspect-video overflow-hidden rounded-xl bg-stone-900">
              <video ref={videoRef} muted playsInline aria-label="Live camera preview" className={`h-full w-full object-cover ${on ? '' : 'hidden'}`} style={{ transform: 'scaleX(-1)' }} />
              {on && <HandOverlay points={state.points} signing={state.signing} video={video} />}
              {!on && (
                <div className="flex h-full items-center justify-center p-6 text-center text-sm text-stone-300">
                  The camera is off. It turns on only when you start live translation.
                </div>
              )}
              {state.status === 'live' && (
                <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-black/60 px-3 py-1 text-xs font-medium text-white">
                  <span className={`h-2 w-2 rounded-full ${state.signing ? 'bg-teal-400' : state.hands ? 'bg-white' : 'bg-stone-500'}`} aria-hidden="true" />
                  {state.signing ? 'Signing…' : state.hands ? 'Watching your hands' : 'No hands in view'}
                </div>
              )}
              {state.signing && top && (
                <div className="absolute bottom-3 left-3 rounded-lg bg-black/60 px-3 py-1 text-sm text-white">
                  maybe “{top.english}” <span className="text-stone-300">{pct(top.score)}</span>
                </div>
              )}
            </div>
            {state.error && (
              <p role="alert" className="text-sm text-red-700">
                {state.error}
              </p>
            )}
            <div className="flex flex-wrap items-center gap-2">
              {!on ? (
                <Button variant="primary" onClick={start}>
                  Start live translation
                </Button>
              ) : (
                <>
                  <Button variant="primary" onClick={stop}>
                    Stop
                  </Button>
                  <Button onClick={endSentence} disabled={state.status !== 'live'}>
                    End sentence
                  </Button>
                </>
              )}
              <label className="ml-auto flex items-center gap-2 text-sm text-muted">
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
        </Panel>

        <Panel
          title="Live captions"
          id="live-captions"
          aside={
            (state.signs.length > 0 || state.sentences.length > 0) && (
              <Button variant="ghost" onClick={clear}>
                Clear
              </Button>
            )
          }
        >
          <div className="space-y-5">
            <div aria-live="polite">
              <h3 className="sr-only">Now</h3>
              {current.length === 0 && !state.signing ? (
                <p className="text-sm text-muted">{on ? 'Waiting for the first sign…' : 'Start live translation to see captions here as you sign.'}</p>
              ) : (
                <ol aria-label="Signs in this sentence" className="flex flex-wrap gap-2 text-lg font-medium">
                  {current.map((s) => (
                    <Word key={s.segment_id} sign={s} />
                  ))}
                  {state.signing && (
                    <li className="rounded-lg px-2.5 py-1 text-muted" aria-label="signing">
                      …
                    </li>
                  )}
                </ol>
              )}
            </div>
            {state.composing.length > 0 && <p className="text-sm text-muted">Refining the sentence…</p>}
            {utterances.length > 0 && (
              <ol aria-label="Translated sentences" className="space-y-3 border-t border-line pt-4">
                {[...utterances].reverse().map((u) => {
                  const sentence = byUtterance.get(u)
                  const glosses = state.signs.filter((s) => s.utterance_id === u && s.status !== 'unrecognized' && s.status !== 'no_recognizer')
                  return (
                    <li key={u} className="fade-in space-y-1">
                      <p className="text-xl font-semibold tracking-tight">
                        {sentence ? sentence.text || <span className="text-base font-normal text-muted">No confident signs in this sentence.</span> : '…'}
                      </p>
                      <p className="flex flex-wrap items-center gap-2 text-xs text-muted">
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
            )}
          </div>
        </Panel>
      </div>
    </div>
  )
}
