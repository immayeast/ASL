import { useCallback, useEffect, useReducer, useRef } from 'react'
import type { LiveCandidate, LiveMessage, LiveSentence, LiveSign } from '../types/api'

/** Live translation: streams webcam frames to /api/live while the person signs and collects
 * the captions, tentative guesses and refined sentences the server sends back. */

export type LiveStatus = 'off' | 'starting' | 'live' | 'error'
export type SpeechMode = 'signs' | 'sentences' | 'off'

/** Messages are stamped with the time they arrived so the call view can float and fade them. */
export type Stamped<T> = T & { at: number }

export interface LiveState {
  status: LiveStatus
  error: string | null
  notes: string[]
  method: string | null
  composer: string | null
  hands: number
  signing: boolean
  points: number[][][]
  pose: number[][] | null // MediaPipe's upper body, when found
  face: number[][] | null // face outline, brows, eyes and lips, when found
  view: View | null // the part of the camera frame the points above are fractions of (null: the whole frame)
  model: { version: string | null; input: string | null; signs: number } | null
  partial: { segment_id: number; candidates: LiveCandidate[]; confident: boolean } | null
  signs: Stamped<LiveSign>[]
  sentences: Stamped<LiveSentence>[]
  startedAt: number | null
  composing: number[] // utterance ids waiting for their sentence
  utterance: number // current utterance id
}

export const initialLiveState: LiveState = {
  status: 'off', error: null, notes: [], method: null, composer: null, hands: 0, signing: false, points: [], pose: null, face: null, view: null, model: null, partial: null,
  signs: [], sentences: [], composing: [], utterance: 1, startedAt: null,
}

type Action =
  | { type: 'starting' }
  | { type: 'stopped' }
  | { type: 'failed'; message: string }
  | { type: 'clear' }
  | { type: 'message'; msg: LiveMessage; at: number; view?: View | null }

export function liveReducer(s: LiveState, a: Action): LiveState {
  switch (a.type) {
    case 'starting':
      return { ...s, status: 'starting', error: null }
    case 'stopped':
      return { ...s, status: s.status === 'error' ? 'error' : 'off', hands: 0, signing: false, points: [], pose: null, face: null, partial: null }
    case 'failed':
      return { ...s, status: 'error', error: a.message, signing: false, partial: null }
    case 'clear':
      return { ...s, signs: [], sentences: [], composing: [], partial: null }
  }
  const m = a.msg
  switch (m.type) {
    case 'ready':
      return { ...s, status: 'live', notes: m.notes, method: m.method, composer: m.composer, startedAt: a.at,
        model: { version: m.model_version, input: m.model_input ?? null, signs: m.signs.length } }
    case 'tracking':
      return { ...s, hands: m.hands, signing: m.state === 'signing', points: m.points ?? s.points,
        pose: m.points ? m.pose ?? null : s.pose, face: m.points ? m.face ?? null : s.face,
        view: m.points && a.view !== undefined ? a.view : s.view }
    case 'sign_started':
      return { ...s, signing: true, partial: null }
    case 'partial':
      return { ...s, partial: { segment_id: m.segment_id, candidates: m.candidates, confident: !!m.confident } }
    case 'sign_discarded':
      return { ...s, partial: null }
    case 'sign':
      return { ...s, partial: null, signs: [...s.signs, { ...m, at: a.at }].slice(-200), utterance: m.utterance_id }
    case 'utterance_end':
      return { ...s, utterance: m.utterance_id + 1, composing: m.composing ? [...s.composing, m.utterance_id] : s.composing }
    case 'sentence':
      return { ...s, sentences: [...s.sentences, { ...m, at: a.at }].slice(-50), composing: s.composing.filter((u) => u !== m.utterance_id) }
    case 'error':
      return m.fatal ? { ...s, status: 'error', error: m.message } : { ...s, error: m.message }
  }
  return s
}

export interface LiveOptions {
  fps?: number
  width?: number
  speechMode: SpeechMode
  speak: (text: string) => void
  createSocket?: (url: string) => WebSocket
  /** WebSocket path: /api/live (captions) or /api/conversation (talk with the agent). */
  path?: string
  /** Send only a box of the camera this tall (height / width) that follows the signer (see followView), at up to
   * MAX_SEND_SIDE pixels, instead of the whole frame scaled to `width`. */
  crop?: number
  /** Called with every message, for callers that handle message types beyond live captions. */
  onAnyMessage?: (msg: { type: string }, at: number) => void
}

const MAX_IN_FLIGHT = 2
const MAX_SEND_SIDE = 640 // the server reads frames up to 640 pixels on their longer side

/** A box in the camera frame, as fractions of its width (x, w) and height (y, h). */
export interface View { x: number; y: number; w: number; h: number }

export const FULL_VIEW: View = { x: 0, y: 0, w: 1, h: 1 }

/** Where a box starts before the signer is found: a centred, full-height strip of the given height / width. The
 * models learned from tall phone videos (fingerspelling: height about 1.7 x width), so a wide webcam is cut to that
 * shape, which also gives the hands more pixels: the hand finder shrinks the whole picture it gets to 192 pixels. */
export function cropRect(vw: number, vh: number, aspect?: number): View {
  if (!aspect || !vw || !vh) return FULL_VIEW
  const w = Math.min(1, vh / aspect / vw)
  return { x: (1 - w) / 2, y: 0, w, h: 1 }
}

/** A point given as a fraction of `view`, as a fraction of the whole frame. */
export function inFrame(view: View, q: number[]): [number, number] {
  return [view.x + q[0] * view.w, view.y + q[1] * view.h]
}

const FOLLOW_EASE = 0.15 // how far the box moves toward the signer on each frame (about half a second to settle)
const FOLLOW_DEADBAND = 0.01 // smaller moves than this (fraction of the frame) are ignored, so the box sits still
const BODY_WIDTHS = 3.2 // box width in shoulder widths: room for both elbows and hands out to the side
const HEAD_ROOM = 0.22 // fraction of the box above the nose
const MIN_HEIGHT = 0.4 // never zoom in further than this fraction of the frame's height: too few pixels

/** The box that frames the signer like the phone videos the models learned from: head near the top, shoulders
 * centred, about three shoulder widths across and down to the hips, eased from `prev` so it glides instead of
 * jumping. `pose` is MediaPipe's body as fractions of the whole frame (nose 0, shoulders 11 and 12). From the whole
 * frame (still looking for the signer) it snaps straight to the signer. */
export function followView(prev: View, pose: number[][], vw: number, vh: number, aspect: number): View {
  const [nose, ls, rs] = [pose[0], pose[11], pose[12]]
  if (!nose || !ls || !rs || !vw || !vh) return prev
  const shoulder = Math.hypot((ls[0] - rs[0]) * vw, (ls[1] - rs[1]) * vh)
  if (!(shoulder > 0)) return prev
  // in pixels: as tall as the body needs, within the frame and the shape the models expect
  const H = Math.min(vh, vw * aspect, Math.max(MIN_HEIGHT * vh, BODY_WIDTHS * shoulder * aspect))
  const W = H / aspect
  const cx = ((ls[0] + rs[0]) / 2) * vw
  const top = nose[1] * vh - HEAD_ROOM * H
  const x = Math.min(Math.max(cx - W / 2, 0), vw - W) / vw
  const y = Math.min(Math.max(top, 0), vh - H) / vh
  const target: View = { x, y, w: W / vw, h: H / vh }
  if (prev.w === 1 && prev.h === 1) return target
  const k = Object.keys(target) as (keyof View)[]
  if (k.every((key) => Math.abs(target[key] - prev[key]) < FOLLOW_DEADBAND)) return prev
  const next = { ...prev }
  for (const key of k) next[key] = prev[key] + (target[key] - prev[key]) * FOLLOW_EASE
  return next
}

const LOST_AFTER = 15 // frames without a body before the box opens to the whole frame to look for the signer

function liveUrl(path: string) {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}${path}`
}

export function useLiveTranslation({ fps = 12, width = 480, crop, speechMode, speak, createSocket, path = '/api/live', onAnyMessage }: LiveOptions) {
  const [state, dispatch] = useReducer(liveReducer, initialLiveState)
  const videoEl = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const socketRef = useRef<WebSocket | null>(null)
  const timerRef = useRef<number | null>(null)
  const inFlight = useRef(0)
  const viewRef = useRef<View | null>(null) // the box frames are cut from, with `crop`
  const sentViews = useRef(new Map<number, View>()) // which box each frame in flight was cut from, by timestamp
  const lost = useRef(0)
  const cropRef = useRef(crop)
  useEffect(() => {
    cropRef.current = crop
  }, [crop])
  const speechRef = useRef({ speechMode, speak, onAnyMessage })
  useEffect(() => {
    speechRef.current = { speechMode, speak, onAnyMessage }
  }, [speechMode, speak, onAnyMessage])

  const teardown = useCallback(() => {
    if (timerRef.current !== null) window.clearInterval(timerRef.current)
    timerRef.current = null
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoEl.current) videoEl.current.srcObject = null
    const ws = socketRef.current
    socketRef.current = null
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'stop' }))
      // the server sends any last caption and sentence, then closes; keep listening until it does
      window.setTimeout(() => ws.readyState !== WebSocket.CLOSED && ws.close(), 15_000)
    } else ws?.close()
    inFlight.current = 0
    viewRef.current = null
    sentViews.current.clear()
  }, [])

  const stop = useCallback(() => {
    teardown()
    dispatch({ type: 'stopped' })
  }, [teardown])

  const sendFrame = useCallback(
    (canvas: HTMLCanvasElement) => {
      const ws = socketRef.current
      const video = videoEl.current
      if (!ws || ws.readyState !== WebSocket.OPEN || !video || video.readyState < 2 || inFlight.current >= MAX_IN_FLIGHT) return
      const vw = video.videoWidth || width
      const vh = video.videoHeight || width * 0.75
      const t = performance.now()
      if (crop) {
        const r = (viewRef.current ??= cropRect(vw, vh, crop))
        const scale = Math.min(1, MAX_SEND_SIDE / Math.max(r.w * vw, r.h * vh))
        canvas.width = Math.round(r.w * vw * scale)
        canvas.height = Math.round(r.h * vh * scale)
        canvas.getContext('2d')?.drawImage(video, r.x * vw, r.y * vh, r.w * vw, r.h * vh, 0, 0, canvas.width, canvas.height)
        sentViews.current.set(t, r)
        if (sentViews.current.size > 20) sentViews.current.delete(sentViews.current.keys().next().value!)
      } else {
        const scale = width / vw
        canvas.width = width
        canvas.height = Math.round(vh * scale)
        canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
      }
      inFlight.current += 1
      canvas.toBlob(
        async (blob) => {
          if (!blob || socketRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
            inFlight.current = Math.max(0, inFlight.current - 1)
            return
          }
          const header = new ArrayBuffer(8)
          new DataView(header).setFloat64(0, t, true)
          ws.send(new Blob([header, blob]))
        },
        'image/jpeg',
        0.7,
      )
    },
    [width, crop],
  )

  /** Move the box toward the signer, but only while their hands are down: a box that moves mid-sign would look to
   * the models like the hands moving. */
  const follow = useCallback((msg: Extract<LiveMessage, { type: 'tracking' }>, sent: View | null) => {
    const video = videoEl.current
    const aspect = cropRef.current
    if (!video || !aspect || !sent || !viewRef.current) return
    if (!msg.pose) {
      if (msg.hands === 0 && ++lost.current >= LOST_AFTER) viewRef.current = FULL_VIEW
      return
    }
    lost.current = 0
    if (msg.hands > 0 || msg.state === 'signing') return
    const pose = msg.pose.map((q) => inFrame(sent, q))
    viewRef.current = followView(viewRef.current, pose, video.videoWidth, video.videoHeight, aspect)
  }, [])

  const onMessage = useCallback((msg: LiveMessage) => {
    if (msg.type === 'tracking' || msg.type === 'error') inFlight.current = Math.max(0, inFlight.current - 1)
    const at = Date.now()
    let view: View | null | undefined
    if (msg.type === 'tracking' && cropRef.current) {
      view = sentViews.current.get(msg.t) ?? null
      sentViews.current.delete(msg.t)
      follow(msg, view)
    }
    dispatch({ type: 'message', msg, at, view })
    const { speechMode: mode, speak: say, onAnyMessage: onAny } = speechRef.current
    onAny?.(msg, at)
    if (mode === 'signs' && msg.type === 'sign' && msg.status === 'accepted' && msg.english) say(msg.english)
    if (mode === 'sentences' && msg.type === 'sentence' && msg.text) say(msg.text)
  }, [follow])

  const start = useCallback(async () => {
    dispatch({ type: 'starting' })
    if (!navigator.mediaDevices?.getUserMedia) {
      dispatch({ type: 'failed', message: 'This browser does not support camera access.' })
      return
    }
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
    } catch (e) {
      const name = (e as DOMException)?.name
      dispatch({
        type: 'failed',
        message: name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow camera access in your browser settings to translate live.'
          : 'The camera could not be started. Check that no other app is using it.',
      })
      return
    }
    streamRef.current = stream
    if (videoEl.current) {
      videoEl.current.srcObject = stream
      await videoEl.current.play().catch(() => undefined)
    }
    const ws = (createSocket ?? ((u: string) => new WebSocket(u)))(liveUrl(path))
    ws.binaryType = 'arraybuffer'
    socketRef.current = ws
    ws.onmessage = (ev) => {
      try {
        onMessage(JSON.parse(ev.data as string) as LiveMessage)
      } catch {
        /* ignore malformed messages */
      }
    }
    ws.onerror = () => {
      if (socketRef.current === ws) dispatch({ type: 'failed', message: 'Lost the connection to the ASL Conversation Agent server.' })
    }
    ws.onclose = (ev) => {
      if (socketRef.current !== ws) return // closed after the user stopped
      teardown()
      if (ev.code === 1013) dispatch({ type: 'failed', message: 'Too many live streams are open. Close another tab and try again.' })
      else if (ev.code !== 1000) dispatch({ type: 'failed', message: 'The live connection closed. Start again to continue.' })
      else dispatch({ type: 'stopped' })
    }
    const canvas = document.createElement('canvas')
    timerRef.current = window.setInterval(() => sendFrame(canvas), Math.round(1000 / fps))
  }, [createSocket, fps, onMessage, path, sendFrame, teardown])

  const endSentence = useCallback(() => {
    const ws = socketRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'flush' }))
  }, [])

  const clear = useCallback(() => dispatch({ type: 'clear' }), [])

  /** Send a JSON message on the open socket; returns false when there is no live connection. */
  const send = useCallback((msg: Record<string, unknown>) => {
    const ws = socketRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return false
    ws.send(JSON.stringify(msg))
    return true
  }, [])

  useEffect(() => teardown, [teardown])

  const attachVideo = useCallback((el: HTMLVideoElement | null) => {
    videoEl.current = el
    if (el && streamRef.current && el.srcObject !== streamRef.current) {
      el.srcObject = streamRef.current
      el.play().catch(() => undefined)
    }
  }, [])

  return { state, start, stop, endSentence, clear, attachVideo, send }
}
