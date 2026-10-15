import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { initialLiveState, liveReducer } from '../hooks/useLiveTranslation'
import { LivePage } from '../pages/LivePage'
import type { LiveMessage, LiveSign } from '../types/api'

class FakeSocket {
  static last: FakeSocket | null = null
  static OPEN = 1
  static CLOSED = 3
  readyState = 1
  binaryType = 'blob'
  sent: unknown[] = []
  url: string
  onmessage: ((ev: { data: string }) => void) | null = null
  onclose: ((ev: { code: number }) => void) | null = null
  onerror: (() => void) | null = null
  constructor(url: string) {
    this.url = url
    FakeSocket.last = this
  }
  send(d: unknown) {
    this.sent.push(d)
  }
  close() {
    this.readyState = 3
  }
  push(msg: LiveMessage) {
    act(() => this.onmessage?.({ data: JSON.stringify(msg) }))
  }
}

const sign = (id: number, english: string, status: LiveSign['status'] = 'accepted', utterance = 1): LiveSign => ({
  type: 'sign', segment_id: id, utterance_id: utterance, status, reason: '', label: english.toUpperCase(), english, score: 0.9,
  candidates: [{ label: english.toUpperCase(), english, score: 0.9 }], start_ms: id * 1000, end_ms: id * 1000 + 600,
})

describe('live reducer', () => {
  it('moves signs into a sentence when the utterance ends', () => {
    let s = liveReducer(initialLiveState, { type: 'message', at: 0, msg: { type: 'ready', session_id: 'x', method: 'landmark_classifier', model_version: 'v', signs: [], composer: 'rule', notes: [] } })
    s = liveReducer(s, { type: 'message', at: 0, msg: sign(1, 'Hello') })
    s = liveReducer(s, { type: 'message', at: 0, msg: { type: 'utterance_end', utterance_id: 1, signs: 1, composing: true } })
    expect(s.status).toBe('live')
    expect(s.utterance).toBe(2)
    expect(s.composing).toEqual([1])
    s = liveReducer(s, { type: 'message', at: 0, msg: { type: 'sentence', utterance_id: 1, text: 'Hello.', words: [], composer: 'rule', fallback_reason: null } })
    expect(s.composing).toEqual([])
    expect(s.sentences[0].text).toBe('Hello.')
  })
})

describe('live page', () => {
  const speak = vi.fn()
  beforeEach(() => {
    FakeSocket.last = null
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal('speechSynthesis', { speak, cancel: vi.fn(), pending: false, speaking: false })
    vi.stubGlobal('SpeechSynthesisUtterance', class { onend?: () => void; constructor(public text: string) {} })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })) },
    })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(() => Promise.resolve())
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    speak.mockReset()
  })

  it('shows captions as signs arrive, speaks accepted signs, then shows the sentence', async () => {
    const user = userEvent.setup()
    render(<LivePage />)
    await user.click(screen.getByRole('button', { name: 'Start live translation' }))
    const ws = FakeSocket.last!
    expect(ws.url).toMatch(/\/api\/live$/)
    ws.push({ type: 'ready', session_id: 's', method: 'landmark_classifier', model_version: 'v', signs: [], composer: 'llm:openrouter', notes: ['Pause briefly between signs.'] })
    expect(screen.getByText('Pause briefly between signs.')).toBeInTheDocument()

    ws.push({ type: 'tracking', t: 1, hands: 1, state: 'signing', activity: 3 })
    ws.push({ type: 'partial', segment_id: 1, candidates: [{ label: 'HELLO', english: 'Hello', score: 0.62 }] })
    expect(screen.getByText(/maybe “Hello”/)).toBeInTheDocument()

    ws.push(sign(1, 'Hello'))
    ws.push(sign(2, 'Water', 'uncertain'))
    const words = screen.getByRole('list', { name: 'Live captions' })
    expect(within(words).getByText('Hello')).toBeInTheDocument()
    expect(within(words).getByText(/Water\?/)).toBeInTheDocument()
    expect(speak).toHaveBeenCalledTimes(1) // only the accepted sign is spoken

    ws.push({ type: 'utterance_end', utterance_id: 1, signs: 2, composing: true })
    expect(screen.getByText('Putting the sentence together…')).toBeInTheDocument()
    ws.push({ type: 'sentence', utterance_id: 1, text: 'Hello, water please.', composer: 'llm:openrouter', fallback_reason: null,
      words: [{ segment_id: 1, label: 'HELLO', english: 'Hello', source: 'recognized' }, { segment_id: 2, label: 'WATER', english: 'Water', source: 'chosen_from_context' }] })
    expect(screen.getByRole('dialog', { name: 'Live translation call' })).toHaveTextContent('Hello, water please.') // subtitle
    await user.click(screen.getByRole('button', { name: 'Transcript' }))
    const sentences = screen.getByRole('list', { name: 'Translated sentences' })
    expect(within(sentences).getByText('Hello, water please.')).toBeInTheDocument()
    expect(within(sentences).getByText('phrased by openrouter')).toBeInTheDocument()
    expect(within(sentences).getByText('a guess was picked from context')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'End sentence' }))
    expect(ws.sent).toContain(JSON.stringify({ type: 'flush' }))
    await user.click(screen.getByRole('button', { name: 'End call' }))
    expect(ws.sent).toContain(JSON.stringify({ type: 'stop' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getByRole('heading', { name: 'Last call' })).toBeInTheDocument()
  })

  it('explains a denied camera', async () => {
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => Promise.reject(new DOMException('no', 'NotAllowedError'))) },
    })
    const user = userEvent.setup()
    render(<LivePage />)
    await user.click(screen.getByRole('button', { name: 'Start live translation' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/permission was denied/)
    expect(FakeSocket.last).toBeNull()
  })
})
