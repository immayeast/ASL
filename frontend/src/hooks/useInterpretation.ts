import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../services/api'
import type { Session, TraceEvent } from '../types/api'

const ACTIVE = new Set(['queued', 'running'])
const POLL_MS = 500

/** Drives one interpretation: create session -> upload -> interpret -> poll session + trace. */
export function useInterpretation() {
  const [session, setSession] = useState<Session | null>(null)
  const [trace, setTrace] = useState<TraceEvent[]>([])
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [pollToken, setPollToken] = useState(0) // bump to (re)start polling
  const lastSeq = useRef(0)
  const sessionId = useRef<string | null>(null)

  const fetchTrace = useCallback(async (id: string) => {
    const ev = await api.trace(id, lastSeq.current)
    if (ev.length && sessionId.current === id) {
      lastSeq.current = ev[ev.length - 1].seq
      setTrace((t) => [...t, ...ev])
    }
  }, [])

  useEffect(() => {
    const id = sessionId.current
    if (!pollToken || !id) return
    let cancelled = false
    let timer: number | undefined
    const tick = async () => {
      try {
        const s = await api.session(id)
        await fetchTrace(id)
        if (cancelled) return
        setSession(s)
        if (ACTIVE.has(s.status)) timer = window.setTimeout(tick, POLL_MS)
        else setBusy(false)
      } catch (e) {
        if (cancelled) return
        setError((e as Error).message)
        setBusy(false)
      }
    }
    timer = window.setTimeout(tick, 150)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [pollToken, fetchTrace])

  const reset = useCallback(() => {
    sessionId.current = null
    lastSeq.current = 0
    setPollToken(0)
    setSession(null)
    setTrace([])
    setError(null)
    setBusy(false)
  }, [])

  const submit = useCallback(
    async (opts: { file: Blob; filename: string; retainMedia: boolean; mode: 'agent' | 'baseline'; demoScenario?: string | null; reuseSession?: boolean }) => {
      setError(null)
      setBusy(true)
      try {
        let id = opts.reuseSession ? sessionId.current : null
        if (!id) {
          const s = await api.createSession(opts.retainMedia, opts.demoScenario)
          id = s.id
          sessionId.current = id
          lastSeq.current = 0
          setTrace([])
        }
        await api.uploadMedia(id, opts.file, opts.filename)
        setSession(await api.interpret(id, opts.mode))
        setPollToken((t) => t + 1)
      } catch (e) {
        setBusy(false)
        setError(e instanceof ApiError ? e.message : 'Something went wrong while submitting.')
      }
    },
    [],
  )

  const clarify = useCallback(
    async (choice: 'select' | 'none_of_these' | 'rerecord', label?: string) => {
      const id = sessionId.current
      if (!id) return
      try {
        setSession(await api.clarify(id, choice, label))
        await fetchTrace(id)
      } catch (e) {
        setError((e as Error).message)
      }
    },
    [fetchTrace],
  )

  const sendFeedback = useCallback(
    async (verdict: 'correct' | 'incorrect' | 'unsure', corrected: string | null, allowEval: boolean) => {
      const id = sessionId.current
      if (!id) return
      try {
        setSession(await api.feedback(id, verdict, corrected, allowEval))
        await fetchTrace(id)
      } catch (e) {
        setError((e as Error).message)
      }
    },
    [fetchTrace],
  )

  const deleteSession = useCallback(async () => {
    if (!sessionId.current) return
    await api.deleteSession(sessionId.current)
    reset()
  }, [reset])

  return { session, trace, error, busy, submit, clarify, sendFeedback, deleteSession, reset }
}
