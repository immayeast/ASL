import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { InterpretPage } from '../pages/InterpretPage'
import type { Session, SystemInfo, TraceEvent } from '../types/api'

const system: SystemInfo = {
  vocabulary: [
    { label: 'HELLO', english: 'Hello', static: false, hint: '' },
    { label: 'THANK_YOU', english: 'Thank you', static: false, hint: '' },
  ],
  vocabulary_version: 'v',
  recognizers: { landmark_classifier: { available: true, reason: 'ok', model_version: 'lmc-1' } },
  planner: { planner: 'rule', provider: null, model: null, data_sent: 'none' },
  demo_mode: false,
  demo_scenarios: {},
  limits: { max_upload_mb: 30, max_video_seconds: 8, agent_max_iterations: 5, agent_max_recognition_runs: 4 },
  privacy: { raw_media_retained_by_default: false, vision_runs_locally: true },
}

const base: Session = {
  id: 's1', created_at: '', updated_at: '', status: 'running', mode: 'agent', input: null, outcome: null, model_version: 'lmc-1',
  planner: 'rule', is_demo: false, retain_media: false, feedback: null, budget: { iterations_used: 1, max_iterations: 5, recognition_runs_used: 1, max_recognition_runs: 4 },
  current_action: 'run_recognition', phase: 'INITIAL_RECOGNITION', attempts: [], metrics: null, demo_scenario: null,
}

const done: Session = {
  ...base,
  status: 'completed',
  current_action: null,
  outcome: {
    type: 'accepted', label: 'THANK_YOU', english: 'Thank you', score: 0.91, calibrated: true, attempt_ids: ['r1'], confirmed_by_signer: false,
    is_demo: false, scope: 'isolated_sign', alternatives: [{ label: 'GOOD', score: 0.05 }], explanation: 'Accepted from a single recognition attempt.',
  },
}

const trace: TraceEvent[] = [
  { seq: 1, ts: '', phase: 'INITIAL_RECOGNITION', kind: 'tool_result', title: 'landmark_classifier: THANK_YOU 0.91', action: 'run_recognition' },
  { seq: 2, ts: '', phase: 'AGENT_EVALUATION', kind: 'decision', title: 'Decided: finalize_interpretation', action: 'finalize_interpretation', iteration: 1, justification: 'evidence meets the acceptance policy' },
]

function mockFetch() {
  let polls = 0
  const calls: { url: string; init?: RequestInit }[] = []
  const fn = vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init })
    const ok = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
    if (url === '/api/sessions' && init?.method === 'POST') return ok({ ...base, status: 'created' }, 201)
    if (url.endsWith('/media')) return ok({ ...base, status: 'media_ready' })
    if (url.endsWith('/interpret')) return ok({ ...base, status: 'queued' }, 202)
    if (url.includes('/trace')) {
      const after = Number(new URL(url, 'http://x').searchParams.get('after') ?? 0)
      return ok(trace.filter((e) => e.seq > after && (polls >= 2 || e.seq === 1)))
    }
    if (url.endsWith('/feedback')) return ok({ ...done, feedback: { verdict: 'correct' } })
    if (url === '/api/sessions/s1') {
      polls += 1
      return ok(polls >= 2 ? done : base)
    }
    return ok({}, 404)
  })
  vi.stubGlobal('fetch', fn)
  return calls
}

describe('interpret flow', () => {
  beforeEach(() => {
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => 'blob:x', revokeObjectURL: () => undefined }))
    vi.stubGlobal('speechSynthesis', { speak: vi.fn(), cancel: vi.fn() })
    vi.stubGlobal('SpeechSynthesisUtterance', class { onend?: () => void; constructor(public text: string) {} })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('uploads a video, shows the agent trace and the English result, then records feedback', async () => {
    const calls = mockFetch()
    const user = userEvent.setup()
    render(<InterpretPage system={system} />)

    const interpret = screen.getByRole('button', { name: 'Interpret' })
    expect(interpret).toBeDisabled()
    const file = new File([new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112])], 'sign.mp4', { type: 'video/mp4' })
    await user.upload(screen.getByLabelText(/image or short video/i), file)
    expect(screen.getByLabelText('Selected video preview')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Interpret' }))

    expect(await screen.findByText('“Thank you”', {}, { timeout: 4000 })).toBeInTheDocument()
    expect(screen.getByText(/calibrated probability 91%/)).toBeInTheDocument()
    const activity = screen.getByRole('list', { name: 'Agent execution trace' })
    expect(within(activity).getByText('Decided: finalize_interpretation')).toBeInTheDocument()
    expect(within(activity).getByText(/Why: evidence meets/)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Play audio' }))
    expect((globalThis as unknown as { speechSynthesis: { speak: ReturnType<typeof vi.fn> } }).speechSynthesis.speak).toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Correct' }))
    await waitFor(() => expect(screen.getByText(/feedback was saved/i)).toBeInTheDocument())
    const fb = calls.find((c) => c.url.endsWith('/feedback'))
    expect(JSON.parse(String(fb?.init?.body))).toMatchObject({ verdict: 'correct' })
    const create = calls.find((c) => c.url === '/api/sessions')
    expect(JSON.parse(String(create?.init?.body))).toMatchObject({ retain_media: false })
  })

  it('rejects unsupported files before upload', async () => {
    mockFetch()
    const user = userEvent.setup({ applyAccept: false })
    render(<InterpretPage system={system} />)
    await user.upload(screen.getByLabelText(/image or short video/i), new File(['x'], 'notes.pdf', { type: 'application/pdf' }))
    expect(screen.getByRole('alert')).toHaveTextContent('not a supported type')
    expect(screen.getByRole('button', { name: 'Interpret' })).toBeDisabled()
  })
})
