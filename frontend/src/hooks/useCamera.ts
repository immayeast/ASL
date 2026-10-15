import { useCallback, useEffect, useRef, useState } from 'react'

export type CameraState = 'off' | 'requesting' | 'ready' | 'countdown' | 'recording' | 'error'

const MIME_CANDIDATES = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4']

/** Webcam preview + MediaRecorder capture. The camera is only requested on user action
 * and is released as soon as a clip is recorded or the component unmounts. */
export function useCamera(maxSeconds = 4) {
  const videoEl = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const timers = useRef<number[]>([])
  const [state, setState] = useState<CameraState>('off')
  const [error, setError] = useState<string | null>(null)
  const [countdown, setCountdown] = useState(0)
  const [elapsed, setElapsed] = useState(0)

  const clearTimers = () => {
    timers.current.forEach((t) => window.clearTimeout(t))
    timers.current = []
  }

  const stop = useCallback(() => {
    clearTimers()
    if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop()
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoEl.current) videoEl.current.srcObject = null
    setState('off')
  }, [])

  const start = useCallback(async () => {
    setError(null)
    if (!navigator.mediaDevices?.getUserMedia) {
      setState('error')
      setError('This browser does not support camera access. Upload a video instead.')
      return
    }
    setState('requesting')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
      streamRef.current = stream
      if (videoEl.current) {
        videoEl.current.srcObject = stream
        await videoEl.current.play().catch(() => undefined)
      }
      setState('ready')
    } catch (e) {
      setState('error')
      const name = (e as DOMException)?.name
      setError(
        name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow camera access in your browser settings, or upload a video instead.'
          : 'The camera could not be started. Check that no other app is using it.',
      )
    }
  }, [])

  const record = useCallback(
    (onDone: (blob: Blob, mime: string) => void) => {
      const stream = streamRef.current
      if (!stream) return
      const mime = MIME_CANDIDATES.find((m) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m)) ?? ''
      const chunks: BlobPart[] = []
      setState('countdown')
      setCountdown(3)
      for (let i = 1; i <= 3; i++) timers.current.push(window.setTimeout(() => setCountdown(3 - i), i * 1000))
      timers.current.push(
        window.setTimeout(() => {
          const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined)
          recorderRef.current = rec
          rec.ondataavailable = (ev) => ev.data.size && chunks.push(ev.data)
          rec.onstop = () => {
            const type = (rec.mimeType || mime || 'video/webm').split(';')[0]
            onDone(new Blob(chunks, { type }), type)
            streamRef.current?.getTracks().forEach((t) => t.stop())
            streamRef.current = null
            setState('off')
          }
          rec.start(200)
          setState('recording')
          setElapsed(0)
          for (let s = 1; s <= maxSeconds; s++) timers.current.push(window.setTimeout(() => setElapsed(s), s * 1000))
          timers.current.push(window.setTimeout(() => rec.state !== 'inactive' && rec.stop(), maxSeconds * 1000))
        }, 3000),
      )
    },
    [maxSeconds],
  )

  const finish = useCallback(() => {
    clearTimers()
    if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop()
  }, [])

  useEffect(() => stop, [stop])

  /** Callback ref for the preview <video>; attaches the live stream if one is open. */
  const attachVideo = useCallback((el: HTMLVideoElement | null) => {
    videoEl.current = el
    if (el && streamRef.current && el.srcObject !== streamRef.current) {
      el.srcObject = streamRef.current
      el.play().catch(() => undefined)
    }
  }, [])

  return { attachVideo, state, error, countdown, elapsed, start, record, finish, stop, maxSeconds }
}
