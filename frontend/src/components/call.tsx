import { useEffect, useRef, type ReactNode } from 'react'
import type { Stamped } from '../hooks/useLiveTranslation'
import { pct } from '../lib/format'
import type { LiveSign } from '../types/api'

/** Pieces shared by the video-call views (live captions and conversation). */
const HAND_LINKS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]
const WORD_MS = 4500 // how long a floating word stays on screen

/** Draws the hand landmarks the server found, so the signer can see they are being tracked.
 * Points are normalized to the camera frame, which the <video> shows with object-cover. */
export function HandOverlay({ points, signing, video }: { points: number[][][]; signing: boolean; video: HTMLVideoElement | null }) {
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
