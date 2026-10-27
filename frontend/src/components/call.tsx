import { useEffect, useRef, type ReactNode } from 'react'
import { FULL_VIEW, inFrame, type Stamped, type View } from '../hooks/useLiveTranslation'
import { pct } from '../lib/format'
import type { LiveSign } from '../types/api'

/** Pieces shared by the video-call views (live captions and conversation). */
const HAND_LINKS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]
const WORD_MS = 4500 // how long a floating word stays on screen

// MediaPipe pose: shoulders, arms (to the wrists' index points) and the torso's sides
const POSE_LINKS = [[11, 12], [11, 13], [13, 15], [15, 19], [12, 14], [14, 16], [16, 20], [11, 23], [12, 24], [23, 24], [7, 2], [2, 5], [5, 8]]
// how the face points the server sends join up (backend/app/services/live.py OVERLAY_FACE): [start, length, closed]
const OVERLAY_FACE_PARTS: [number, number, boolean][] = [[0, 36, true], [36, 5, false], [41, 5, false], [46, 6, true], [52, 6, true], [58, 12, true]]
const HAND_COLORS = ['45,212,191', '167,139,250'] // teal, violet

export interface Tracked {
  points: number[][][]
  pose?: number[][] | null
  face?: number[][] | null
}

/** Draws everything MediaPipe found in the frame, so the signer can see what the recognizer reads: both hands
 * (dots grow as a fingertip comes toward the camera, from MediaPipe's depth), the arms and shoulders, and the
 * eyebrows, eyes and mouth. Points are normalized to the camera frame, which the <video> shows with object-cover. */
export function HandOverlay({ points, pose, face, signing, video, view }: Tracked & { signing: boolean; video: HTMLVideoElement | null; view?: View | null }) {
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
    // with a view, points are fractions of the box around the signer that was sent
    const r = view ?? FULL_VIEW
    const at = (q: number[]) => {
      const [x, y] = inFrame(r, q)
      return [ox + x * dw, oy + y * dh]
    }
    if (r.w < 1 || r.h < 1) {  // softly dim what the recognizer does not see, so the signer sees the frame around them
      const [bx, by, bw, bh] = [ox + r.x * dw, oy + r.y * dh, r.w * dw, r.h * dh]
      const box = () => (typeof ctx.roundRect === 'function' ? ctx.roundRect(bx, by, bw, bh, 24) : ctx.rect(bx, by, bw, bh))
      ctx.beginPath()
      ctx.rect(0, 0, w, h)
      box()
      ctx.fillStyle = 'rgba(0,0,0,0.35)'
      ctx.fill('evenodd')
      ctx.beginPath()
      box()
      ctx.strokeStyle = 'rgba(255,255,255,0.18)'
      ctx.lineWidth = 2
      ctx.stroke()
    }
    const line = (a?: number[], b?: number[]) => {
      if (!a || !b) return
      ctx.beginPath()
      ctx.moveTo(a[0], a[1])
      ctx.lineTo(b[0], b[1])
      ctx.stroke()
    }
    ctx.lineCap = 'round'
    if (pose) {
      const p = pose.map(at)
      ctx.strokeStyle = 'rgba(255,255,255,0.35)'
      ctx.lineWidth = 3
      for (const [a, b] of POSE_LINKS) line(p[a], p[b])
    }
    if (face) {
      const p = face.map(at)
      ctx.lineWidth = 1.5
      OVERLAY_FACE_PARTS.forEach(([start, n, closed], i) => {
        ctx.strokeStyle = i === 0 ? 'rgba(255,255,255,0.25)' : i <= 2 ? 'rgba(251,191,36,0.9)' : 'rgba(255,255,255,0.6)'
        for (let k = 0; k < n - (closed ? 0 : 1); k++) line(p[start + k], p[start + ((k + 1) % n)])
      })
    }
    points.forEach((hand, i) => {
      const color = HAND_COLORS[i % 2]
      const p = hand.map(at)
      ctx.strokeStyle = `rgba(${color},${signing ? 0.95 : 0.6})`
      ctx.fillStyle = ctx.strokeStyle
      ctx.lineWidth = 2.5
      for (const [a, b] of HAND_LINKS) line(p[a], p[b])
      hand.forEach((q, k) => {
        const r = Math.min(7, Math.max(1.5, 3 - (q[2] ?? 0) * 40)) // nearer the camera than the wrist: bigger
        ctx.beginPath()
        ctx.arc(p[k][0], p[k][1], r, 0, 2 * Math.PI)
        ctx.fill()
      })
    })
  }, [points, pose, face, signing, video, view])
  return <canvas ref={ref} aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full" style={{ transform: 'scaleX(-1)' }} />
}

/** What is reading the signs right now: which parts MediaPipe is tracking, the sign model, and the agent. */
const PROVIDER_LABEL: Record<string, string> = { openrouter: 'OpenRouter', workshop: 'NYU workshop', anthropic: 'Anthropic' }

export function TrackingStatus({ hands, pose, face, model, agent, agentModel }: {
  hands: number; pose: boolean; face: boolean; model: { version: string | null; input: string | null; signs: number } | null
  agent?: string | null; agentModel?: string | null
}) {
  const chip = (on: boolean, label: string) => (
    <span className={`flex items-center gap-1.5 ${on ? 'text-white' : 'text-white/40'}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${on ? 'bg-teal-400' : 'bg-white/30'}`} aria-hidden="true" />
      {label}
    </span>
  )
  const llm = agent && agent !== 'rule' ? agent.replace('llm:', '') : null
  return (
    <div aria-label="Recognition status" className="flex flex-col gap-0.5 rounded-xl bg-black/20 px-2.5 py-1.5 text-[11px] opacity-50 transition-opacity hover:opacity-100 focus-within:opacity-100">
      <div className="flex items-center gap-3">
        <span className="font-semibold uppercase tracking-wide text-white/60">MediaPipe</span>
        {chip(hands > 0, hands === 2 ? '2 hands' : hands === 1 ? '1 hand' : 'hands')}
        {chip(pose, 'body')}
        {chip(face, 'face')}
      </div>
      {model?.version && (
        <div className="text-white/70">
          Signs: <span className="text-white">{model.signs} known</span>
          {model.input ? ` · ${model.input}` : ''}
        </div>
      )}
      {llm && (
        <div className="text-white/70">
          Agent: <span className="text-white">{PROVIDER_LABEL[llm] ?? llm}</span>
          {agentModel ? ` · ${agentModel}` : ''}
        </div>
      )}
    </div>
  )
}

/** Guesses while a sign is still being signed. A confident early guess shows as the word itself. */
export function LiveGuesses({ candidates, confident = false }: { candidates: { english: string; score: number }[]; confident?: boolean }) {
  const top = candidates.slice(0, 3)
  if (!top.length) return null
  if (confident)
    return (
      <p aria-label="Reading the sign" className="rounded-2xl bg-teal-400/90 px-5 py-2 text-2xl font-semibold text-black shadow-lg">
        {top[0].english} ✓
      </p>
    )
  return (
    <ol aria-label="Reading the sign" className="flex items-end gap-2 rounded-2xl bg-black/40 px-3 py-2 backdrop-blur-md">
      {top.map((c, i) => (
        <li key={c.english} className={`flex min-w-[5rem] flex-col gap-1 ${i === 0 ? 'text-base font-semibold' : 'text-sm opacity-75'}`}>
          <span className="flex justify-between gap-2">
            <span>{c.english}</span>
            <span className="tabular-nums opacity-70">{pct(c.score)}</span>
          </span>
          <span className="h-1 rounded-full bg-white/20">
            <span className="block h-1 rounded-full bg-teal-400" style={{ width: `${Math.round(Math.min(1, c.score) * 100)}%` }} />
          </span>
        </li>
      ))}
    </ol>
  )
}


/** Signs float up over the video as they are recognized, then fade away. */
export function FloatingWords({ signs, now }: { signs: Stamped<LiveSign>[]; now: number }) {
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


export function RoundButton({ label, onClick, tone = 'glass', children, disabled, pressed }: {
  label: string; onClick: () => void; tone?: 'glass' | 'end'; children: ReactNode; disabled?: boolean; pressed?: boolean
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={pressed}
      title={label}
      onClick={onClick}
      disabled={disabled}
      className={`grid h-11 w-11 shrink-0 place-items-center rounded-full text-lg text-white sm:h-14 sm:w-14 sm:text-xl shadow-lg transition-colors disabled:opacity-40 ${
        tone === 'end' ? 'bg-red-600 hover:bg-red-500' : `backdrop-blur-md ${pressed ? 'bg-white/40' : 'bg-white/20 hover:bg-white/30'}`
      }`}
    >
      {children}
    </button>
  )
}
