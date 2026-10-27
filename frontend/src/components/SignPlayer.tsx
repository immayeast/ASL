import { useCallback, useEffect, useRef, useState } from 'react'
import type { SignPlanItem, SignReference } from '../types/api'
import { apiUrl } from '../lib/apiBase'

/** Plays the agent's reply in ASL, one item at a time:
 * - a sign with a reference recording is animated from its hand and arm landmarks,
 * - a sign without one shows its gloss and how it is produced,
 * - a word outside the vocabulary is fingerspelled letter by letter. */

const HAND_LINKS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
]
// pose points in a reference: nose, left/right shoulder, left/right elbow, left/right wrist
const ARM_LINKS = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6]]
const CARD_MS = 1500
const LETTER_MS = 520
const SLOW = 0.6 // the slower speed: everything takes 1 / 0.6 as long
const SPEED_KEY = 'asl-sign-speed'

function savedSpeed() {
  try {
    return window.localStorage.getItem(SPEED_KEY) === 'slow' ? SLOW : 1
  } catch {
    return 1
  }
}

const refCache = new Map<string, Promise<SignReference | null>>()
function loadReference(label: string) {
  if (!refCache.has(label))
    refCache.set(
      label,
      fetch(apiUrl(`/api/signs/${encodeURIComponent(label)}/reference`))
        .then((r) => (r.ok ? (r.json() as Promise<SignReference>) : null))
        .catch(() => null),
    )
  return refCache.get(label)!
}

function itemMs(item: SignPlanItem, speed: number) {
  return (item.kind === 'fingerspell' ? item.letters.length * LETTER_MS + 300 : CARD_MS) / speed
}

/** Draws one reference sign; calls onDone when the recording has played once. */
function ReferenceAnimation({ reference, speed, onDone }: { reference: SignReference; speed: number; onDone: () => void }) {
  const ref = useRef<HTMLCanvasElement | null>(null)
  useEffect(() => {
    const c = ref.current
    const ctx = c?.getContext?.('2d')
    const frames = reference.frames
    if (!c || !ctx || frames.length === 0) {
      const id = window.setTimeout(onDone, CARD_MS / speed)
      return () => window.clearTimeout(id)
    }
    // fit every point of the whole recording into the canvas, so the signer does not drift out of view
    const all = frames.flatMap((f) => [...(f.hands.left ?? []), ...(f.hands.right ?? []), ...(f.pose ?? [])])
    const xs = all.map((p) => p[0])
    const ys = all.map((p) => p[1])
    const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    let raf = 0
    let t0 = -1
    const total = (frames.length / (reference.fps || 15)) * 1000 / speed
    const draw = (now: number) => {
      if (t0 < 0) t0 = now
      const w = (c.width = c.clientWidth * devicePixelRatio)
      const h = (c.height = c.clientHeight * devicePixelRatio)
      const scale = Math.min(w / (maxX - minX || 1), h / (maxY - minY || 1)) * 0.82
      const ox = (w - (maxX - minX) * scale) / 2
      const oy = (h - (maxY - minY) * scale) / 2
      const P = (p: number[]) => [ox + (p[0] - minX) * scale, oy + (p[1] - minY) * scale]
      const f = frames[Math.min(frames.length - 1, Math.max(0, Math.floor(((now - t0) / total) * frames.length)))]
      ctx.clearRect(0, 0, w, h)
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'
      if (f.pose) {
        const pose = f.pose.map(P)
        const shoulder = Math.hypot(pose[1][0] - pose[2][0], pose[1][1] - pose[2][1])
        ctx.fillStyle = 'rgba(255,255,255,0.14)'
        ctx.beginPath()
        ctx.arc(pose[0][0], pose[0][1], shoulder * 0.33, 0, Math.PI * 2)
        ctx.fill()
        ctx.strokeStyle = 'rgba(255,255,255,0.35)'
        ctx.lineWidth = Math.max(6, shoulder * 0.12)
        for (const [a, b] of ARM_LINKS) {
          ctx.beginPath()
          ctx.moveTo(pose[a][0], pose[a][1])
          ctx.lineTo(pose[b][0], pose[b][1])
          ctx.stroke()
        }
      }
      ctx.strokeStyle = 'rgba(94,234,212,0.95)'
      ctx.fillStyle = 'rgba(204,251,241,1)'
      ctx.lineWidth = 3 * devicePixelRatio
      for (const hand of [f.hands.left, f.hands.right]) {
        if (!hand) continue
        const p = hand.map(P)
        for (const [a, b] of HAND_LINKS) {
          ctx.beginPath()
          ctx.moveTo(p[a][0], p[a][1])
          ctx.lineTo(p[b][0], p[b][1])
          ctx.stroke()
        }
        for (const [x, y] of p) {
          ctx.beginPath()
          ctx.arc(x, y, 2.5 * devicePixelRatio, 0, Math.PI * 2)
          ctx.fill()
        }
      }
      if (now - t0 < total + 250) raf = requestAnimationFrame(draw)
      else onDone()
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [reference, speed, onDone])
  return <canvas ref={ref} aria-hidden="true" className="h-full w-full" />
}

function Fingerspell({ item, since, speed }: { item: Extract<SignPlanItem, { kind: 'fingerspell' }>; since: number; speed: number }) {
  const [now, setNow] = useState(since)
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 100)
    return () => window.clearInterval(id)
  }, [])
  const i = Math.min(item.letters.length - 1, Math.floor(((now - since) * speed) / LETTER_MS))
  return (
    <div className="flex h-full flex-col items-center justify-center gap-2">
      <span key={i} className="fade-in text-5xl font-semibold tabular-nums sm:text-8xl">{item.letters[i]}</span>
      <span className="text-[10px] uppercase tracking-[0.2em] opacity-70 sm:text-xs">
        fingerspelling{' '}
        {item.letters.map((l, j) => (
          <span key={j} className={j === i ? 'text-teal-300' : ''}>{l}</span>
        ))}
      </span>
    </div>
  )
}

/** Remount (change its key) to play a new reply from the start. */
export function SignPlayer({ items, onFinished }: { items: SignPlanItem[]; onFinished?: () => void }) {
  const [index, setIndex] = useState(0)
  const [since, setSince] = useState(() => Date.now())
  const [reference, setReference] = useState<SignReference | null>(null)
  const [speed, setSpeed] = useState(savedSpeed)
  const toggleSpeed = () => {
    const next = speed === 1 ? SLOW : 1
    setSpeed(next)
    try {
      window.localStorage.setItem(SPEED_KEY, next === 1 ? 'normal' : 'slow')
    } catch {
      /* the speed is only remembered where storage works */
    }
  }
  const item = items[index] as SignPlanItem | undefined
  const finishedRef = useRef(onFinished)
  useEffect(() => {
    finishedRef.current = onFinished
  }, [onFinished])

  const advance = useCallback(() => {
    setReference(null)
    setSince(Date.now())
    setIndex((i) => i + 1)
  }, [])

  useEffect(() => {
    if (!item) {
      if (items.length) finishedRef.current?.()
      return
    }
    let cancelled = false
    if (item.kind === 'sign' && item.has_reference) {
      loadReference(item.label).then((r) => {
        if (cancelled) return
        if (r) setReference(r)
        else window.setTimeout(() => !cancelled && advance(), CARD_MS / speed)
      })
      return () => {
        cancelled = true
      }
    }
    const id = window.setTimeout(advance, itemMs(item, speed))
    return () => window.clearTimeout(id)
  }, [item, items.length, advance, speed])

  if (items.length === 0) return null
  const done = !item
  return (
    <div className="flex h-full w-full flex-col">
      <div className="relative min-h-0 flex-1" aria-hidden={done}>
        {item?.kind === 'sign' && reference && <ReferenceAnimation key={index} reference={reference} speed={speed} onDone={advance} />}
        {item?.kind === 'sign' && !reference && (
          <div key={index} className="fade-in flex h-full flex-col items-center justify-center gap-2 px-4 text-center">
            <span className="text-xl font-semibold tracking-wide sm:text-4xl">{item.label.replace(/_/g, '-')}</span>
            {item.hint && <span className="line-clamp-3 hidden max-w-xs text-xs sm:block leading-snug opacity-75">{item.hint}</span>}
          </div>
        )}
        {item?.kind === 'fingerspell' && <Fingerspell key={index} item={item} since={since} speed={speed} />}
        <button type="button" onClick={toggleSpeed} aria-pressed={speed !== 1}
          className="absolute right-2 top-2 z-10 rounded-full bg-white/10 px-2.5 py-1 text-xs text-white/80 hover:bg-white/25">
          {speed === 1 ? 'Slower' : 'Slow: on'}
        </button>
        {done && (
          <div className="flex h-full items-center justify-center">
            <button type="button" onClick={() => { setIndex(0); setSince(Date.now()) }} className="rounded-full bg-white/15 px-4 py-2 text-sm hover:bg-white/25">
              ↺ Replay signs
            </button>
          </div>
        )}
      </div>
      <ol aria-label="Reply in ASL" className="hidden flex-wrap justify-center gap-1.5 px-3 pb-3 text-[11px] sm:flex font-medium uppercase tracking-wide">
        {items.map((it, j) => (
          <li key={j} aria-current={j === index ? 'step' : undefined}
            className={`rounded-full px-2 py-0.5 ${j === index ? 'bg-teal-400 text-black' : 'bg-white/10 text-white/75'}`}>
            {it.kind === 'sign' ? it.label.replace(/_/g, '-') : `fs-${it.word}`}
          </li>
        ))}
      </ol>
    </div>
  )
}
