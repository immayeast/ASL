import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ConversationPage } from '../pages/ConversationPage'
import type { AgentReply } from '../types/api'

class FakeSocket {
  static last: FakeSocket | null = null
  static OPEN = 1
  static CLOSED = 3
  readyState = 1
  binaryType = 'blob'
  sent: string[] = []
  url: string
  onmessage: ((ev: { data: string }) => void) | null = null
  onclose: ((ev: { code: number }) => void) | null = null
  onerror: (() => void) | null = null
  constructor(url: string) {
    this.url = url
    FakeSocket.last = this
  }
  send(d: string) {
    this.sent.push(d)
  }
  close() {
    this.readyState = 3
  }
  push(msg: object) {
    act(() => this.onmessage?.({ data: JSON.stringify(msg) }))
  }
  sentOfType(type: string) {
    return this.sent.filter((s) => typeof s === 'string' && s.includes(`"type":"${type}"`)).map((s) => JSON.parse(s))
  }
}

const reply = (over: Partial<AgentReply>): AgentReply => ({
  type: 'agent_reply', utterance_id: 1, kind: 'reply', text: '', gloss: [], signs: [], agent: 'llm:openrouter', understood: null, words: [],
  options: [], steps: [], confidence: 'clear', fallback_reason: null, latency_ms: 10, ...over,
})

describe('conversation page', () => {
  const speak = vi.fn()
  beforeEach(() => {
    FakeSocket.last = null
    vi.useFakeTimers({ shouldAdvanceTime: true })
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal('speechSynthesis', { speak, cancel: vi.fn(), pending: false, speaking: false })
    vi.stubGlobal('SpeechSynthesisUtterance', class { onend?: () => void; onerror?: () => void; constructor(public text: string) {} })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })) },
    })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(() => Promise.resolve())
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    speak.mockReset()
  })

  it('talks with the agent: signed turn, spoken reply, ASL reply, clarification and typing', async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    render(<ConversationPage />)
    await user.click(screen.getByRole('button', { name: 'Start conversation' }))
    const ws = FakeSocket.last!
    expect(ws.url).toMatch(/\/api\/conversation$/)
    ws.push({ type: 'ready', session_id: 's', method: 'landmark_classifier', model_version: 'v', signs: [], composer: 'rule', notes: [], agent: 'llm:openrouter', mode: 'conversation', reply_mode: 'words' })
    expect(ws.sentOfType('settings')).toEqual([{ type: 'settings', reply_mode: 'words' }])
    const call = screen.getByRole('dialog', { name: 'Conversation call' })

    ws.push({ type: 'agent_thinking', utterance_id: 1, input: 'signs' })
    expect(within(call).getByText(/ASL Bridge is thinking/)).toBeInTheDocument()
    ws.push(reply({ text: 'Hi Sam! Want some water?', understood: 'Hello, water.', words: [{ segment_id: 1, label: 'HELLO', english: 'Hello', source: 'recognized' }],
      steps: [{ tool: 'remember', summary: 'name is Sam' }, { tool: 'reply', summary: 'Hi Sam' }] }))
    expect(within(call).getByText('Hi Sam! Want some water?')).toBeInTheDocument()
    expect(within(call).getByText('Hello, water.')).toBeInTheDocument()
    expect(speak).toHaveBeenCalledTimes(1)

    // ASL replies play as signs in the agent's tile
    await user.click(within(call).getByRole('radio', { name: 'ASL' }))
    expect(ws.sentOfType('settings').at(-1)).toEqual({ type: 'settings', reply_mode: 'asl' })
    ws.push(reply({ utterance_id: 2, text: 'Hello Sam', signs: [
      { kind: 'sign', label: 'HELLO', english: 'Hello', hint: 'Flat hand from the forehead.', has_reference: false },
      { kind: 'fingerspell', word: 'SAM', letters: ['S', 'A', 'M'] }] }))
    const tile = within(call).getByRole('region', { name: 'ASL Bridge' })
    const steps = within(tile).getByRole('list', { name: 'Reply in ASL' })
    expect(within(steps).getAllByRole('listitem').map((li) => li.textContent)).toEqual(['HELLO', 'fs-SAM'])
    expect(within(tile).getByText('Flat hand from the forehead.')).toBeInTheDocument()
    await act(async () => vi.advanceTimersByTime(1600))
    expect(within(tile).getByText(/fingerspelling/)).toBeInTheDocument()

    // the agent is unsure and asks; tapping an option answers it
    ws.push(reply({ utterance_id: 3, kind: 'clarify', text: 'Did you mean water or eat?', options: [{ label: 'WATER', english: 'Water' }, { label: 'EAT', english: 'Eat' }] }))
    const answers = within(call).getByRole('group', { name: 'Answer the question' })
    await user.click(within(answers).getByRole('button', { name: 'Eat' }))
    expect(ws.sentOfType('choose')).toEqual([{ type: 'choose', label: 'EAT' }])

    // typing instead of signing
    await user.click(within(call).getByRole('button', { name: 'Type instead' }))
    await user.type(within(call).getByLabelText('Type a message'), 'my name is Sam{Enter}')
    expect(ws.sentOfType('text')).toEqual([{ type: 'text', text: 'my name is Sam' }])

    await user.click(within(call).getByRole('button', { name: 'Conversation' }))
    const chat = within(call).getByRole('list', { name: 'Conversation' })
    expect(within(chat).getByText('Eat')).toBeInTheDocument()
    expect(within(chat).getByText('my name is Sam')).toBeInTheDocument()
    expect(within(chat).getByText('remembered')).toBeInTheDocument()

    await user.click(within(call).getByRole('button', { name: 'End call' }))
    expect(ws.sentOfType('stop')).toHaveLength(1)
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getByRole('heading', { name: 'Last conversation' })).toBeInTheDocument()
  })
})
