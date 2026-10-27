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
  model: { version: string | null; input: string | null; signs: number } | null
  partial: { segment_id: number; candidates: LiveCandidate[]; confident: boolean } | null
  signs: Stamped<LiveSign>[]
  sentences: Stamped<LiveSentence>[]
  startedAt: number | null
  composing: number[] // utterance ids waiting for their sentence
  utterance: number // current utterance id
}

export const initialLiveState: LiveState = {
  status: 'off', error: null, notes: [], method: null, composer: null, hands: 0, signing: false, points: [], pose: null, face: null, model: null, partial: null,
  signs: [], sentences: [], composing: [], utterance: 1, startedAt: null,
}

type Action =
  | { type: 'starting' }
  | { type: 'stopped' }
  | { type: 'failed'; message: string }
  | { type: 'clear' }
  | { type: 'message'; msg: LiveMessage; at: number }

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
        pose: m.points ? m.pose ?? null : s.pose, face: m.points ? m.face ?? null : s.face }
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
  /** Send only a centred crop of the camera this tall (height / width), at up to MAX_SEND_HEIGHT pixels high,
   * instead of the whole frame scaled to `width`. See cropRect. */
  crop?: number
  /** Called with every message, for callers that handle message types beyond live captions. */
  onAnyMessage?: (msg: { type: string }, at: number) => void
}

const MAX_IN_FLIGHT = 2
const MAX_SEND_HEIGHT = 640 // the server reads frames up to 640 pixels on their longer side

/** The part of a vw x vh camera frame that is sent with `crop`: a centred, full-height strip of the given height /
 * width, as fractions of the frame's width ({x: left edge, w: width}). The models learned from tall phone videos
 * (fingerspelling: height about 1.7 x width), so a wide webcam is cropped to that shape, which also gives the
 * hands more pixels: the hand finder shrinks the whole picture it gets to 192 pixels. */
export function cropRect(vw: number, vh: number, aspect?: number): { x: number; w: number } {
  if (!aspect || !vw || !vh) return { x: 0, w: 1 }
  const w = Math.min(1, vh / aspect / vw)
  return { x: (1 - w) / 2, w }
}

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
      if (crop) {
        const r = cropRect(vw, vh, crop)
        const scale = Math.min(1, MAX_SEND_HEIGHT / vh)
        canvas.width = Math.round(r.w * vw * scale)
        canvas.height = Math.round(vh * scale)
        canvas.getContext('2d')?.drawImage(video, r.x * vw, 0, r.w * vw, vh, 0, 0, canvas.width, canvas.height)
      } else {
        const scale = width / vw
        canvas.width = width
        canvas.height = Math.round(vh * scale)
        canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
      }
      const t = performance.now()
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

  const onMessage = useCallback((msg: LiveMessage) => {
    if (msg.type === 'tracking' || msg.type === 'error') inFlight.current = Math.max(0, inFlight.current - 1)
    const at = Date.now()
    dispatch({ type: 'message', msg, at })
    const { speechMode: mode, speak: say, onAnyMessage: onAny } = speechRef.current
    onAny?.(msg, at)
    if (mode === 'signs' && msg.type === 'sign' && msg.status === 'accepted' && msg.english) say(msg.english)
    if (mode === 'sentences' && msg.type === 'sentence' && msg.text) say(msg.text)
  }, [])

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
