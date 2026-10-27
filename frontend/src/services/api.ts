import { apiUrl } from '../lib/apiBase'
import type { EvaluationSummary, Session, SessionSummary, SystemInfo, TraceEvent } from '../types/api'

export class ApiError extends Error {
  code: string
  status: number
  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(apiUrl(path), init)
  } catch {
    throw new ApiError(0, 'network', 'Cannot reach the ASL Conversation Agent server. Is the backend running?')
  }
  if (res.status === 204) return undefined as T
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const err = body?.error ?? {}
    const detail = Array.isArray(body?.detail) ? body.detail.map((d: { msg: string }) => d.msg).join('; ') : undefined
    throw new ApiError(res.status, err.code ?? 'error', err.message ?? detail ?? `Request failed (${res.status})`)
  }
  return body as T
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  forgetConversations: () => request<void>('/api/conversation/memory', { method: 'DELETE' }),
  spelledWords: () => request<{ words: string[] }>('/api/spelling/words'),
  setSpelledWords: (words: string[]) =>
    request<{ words: string[] }>('/api/spelling/words', { ...json({ words }), method: 'PUT' }),
  system: () => request<SystemInfo>('/api/system'),
  createSession: (retain_media: boolean, demo_scenario?: string | null) =>
    request<Session>('/api/sessions', json({ retain_media, demo_scenario: demo_scenario || null })),
  uploadMedia: (id: string, file: Blob, filename: string) => {
    const fd = new FormData()
    fd.append('file', file, filename)
    return request<Session>(`/api/sessions/${id}/media`, { method: 'POST', body: fd })
  },
  interpret: (id: string, mode: 'agent' | 'baseline') => request<Session>(`/api/sessions/${id}/interpret`, json({ mode })),
  session: (id: string) => request<Session>(`/api/sessions/${id}`),
  trace: (id: string, after = 0) => request<TraceEvent[]>(`/api/sessions/${id}/trace?after=${after}`),
  clarify: (id: string, choice: 'select' | 'none_of_these' | 'rerecord', label?: string) =>
    request<Session>(`/api/sessions/${id}/clarification`, json({ choice, label })),
  feedback: (id: string, verdict: 'correct' | 'incorrect' | 'unsure', corrected_label: string | null, allow_evaluation_use: boolean) =>
    request<Session>(`/api/sessions/${id}/feedback`, json({ verdict, corrected_label, allow_evaluation_use })),
  sessions: () => request<SessionSummary[]>('/api/sessions'),
  deleteSession: (id: string) => request<void>(`/api/sessions/${id}`, { method: 'DELETE' }),
  deleteAll: () => request<{ deleted_sessions: number }>('/api/sessions', { method: 'DELETE' }),
  evaluation: () => request<EvaluationSummary>('/api/evaluation/summary'),
  trainingCounts: () => request<{ counts: { label: string; kind: string; n: number; signers: number }[] }>('/api/training/samples'),
  addSample: (file: Blob, filename: string, label: string, signer: string, consent: boolean) => {
    const fd = new FormData()
    fd.append('file', file, filename)
    fd.append('label', label)
    fd.append('signer', signer)
    fd.append('consent', String(consent))
    return request<{ id: number; label: string; kind: string; detected_frames: number }>('/api/training/samples', { method: 'POST', body: fd })
  },
  deleteSamples: (label?: string) =>
    request<{ deleted: number }>(`/api/training/samples${label ? `?label=${encodeURIComponent(label)}` : ''}`, { method: 'DELETE' }),
  train: () => request<{ model_version: string; report: Record<string, unknown> }>('/api/training/train', { method: 'POST' }),
}
