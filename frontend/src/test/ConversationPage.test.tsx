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

  it('talks with the agent: signed turn, spoken reply, ASL reply, fixing a word and typing', async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    render(<ConversationPage />)
    // captions and signs come first: speaking aloud is off until turned on
    const aloud = screen.getByRole('checkbox', { name: /speak replies aloud/ })
    expect(aloud).not.toBeChecked()
    await user.click(aloud)
    await user.click(screen.getByRole('button', { name: 'Start conversation' }))
    const ws = FakeSocket.last!
    expect(ws.url).toMatch(/\/api\/conversation$/)
    ws.push({ type: 'ready', session_id: 's', method: 'sign_transformer', model_version: 'v', model_input: 'body-v2', signs: ['HELLO', 'WATER'], composer: 'rule', notes: [],
      agent: 'llm:openrouter', agent_model: 'anthropic/claude-opus-5.5', mode: 'conversation', reply_mode: 'words' })
    expect(ws.sentOfType('settings')).toEqual([{ type: 'settings', reply_mode: 'words', learn: true }])
    const call = screen.getByRole('dialog', { name: 'Conversation call' })

    // what reads the signs: MediaPipe's tracking (hands, body, face), the sign model and the agent
    ws.push({ type: 'tracking', t: 1, hands: 2, state: 'signing', activity: 1, points: [[[0.5, 0.5, 0]], [[0.4, 0.5, -0.02]]], pose: [[0.5, 0.3]], face: null })
    const status = within(call).getByLabelText('Recognition status')
    expect(within(status).getByText('2 hands')).toBeInTheDocument()
    expect(within(status).getByText('2 known')).toBeInTheDocument()
    expect(status).toHaveTextContent('OpenRouter · anthropic/claude-opus-5.5')
    ws.push({ type: 'partial', segment_id: 1, candidates: [{ label: 'HELLO', english: 'Hello', score: 0.7 }, { label: 'WATER', english: 'Water', score: 0.2 }] })
    expect(within(within(call).getByRole('list', { name: 'Reading the sign' })).getAllByRole('listitem')).toHaveLength(2)
    ws.push({ type: 'partial', segment_id: 1, confident: true, candidates: [{ label: 'HELLO', english: 'Hello', score: 0.93 }] })
    expect(within(call).getByLabelText('Reading the sign')).toHaveTextContent('Hello ✓')

    ws.push({ type: 'agent_thinking', utterance_id: 1, input: 'signs' })
    expect(within(call).getByText('The agent is thinking')).toBeInTheDocument()
    ws.push(reply({ text: 'Hi Sam! Want some water?', understood: 'Hello, water.', words: [{ segment_id: 1, label: 'HELLO', english: 'Hello', source: 'recognized' }],
      steps: [{ tool: 'remember', summary: 'name is Sam' }, { tool: 'reply', summary: 'Hi Sam' }] }))
    expect(within(call).getByText('Hi Sam! Want some water?')).toBeInTheDocument()
    expect(within(call).getByRole('button', { name: 'Fix “Hello”' })).toBeInTheDocument()
    expect(speak).toHaveBeenCalledTimes(1)

    // ASL replies play as signs in the agent's tile
    await user.click(within(call).getByRole('radio', { name: 'ASL' }))
    expect(ws.sentOfType('settings').at(-1)).toEqual({ type: 'settings', reply_mode: 'asl' })
    ws.push(reply({ utterance_id: 2, text: 'Hello Sam', signs: [
      { kind: 'sign', label: 'HELLO', english: 'Hello', hint: 'Flat hand from the forehead.', has_reference: false },
      { kind: 'fingerspell', word: 'SAM', letters: ['S', 'A', 'M'] }] }))
    const tile = within(call).getByRole('region', { name: 'ASL Conversation Agent' })
    const steps = within(tile).getByRole('list', { name: 'Reply in ASL' })
    expect(within(steps).getAllByRole('listitem').map((li) => li.textContent)).toEqual(['HELLO', 'fs-SAM'])
    expect(within(tile).getByText('Flat hand from the forehead.')).toBeInTheDocument()
    await act(async () => vi.advanceTimersByTime(1600))
    expect(within(tile).getByText(/fingerspelling/)).toBeInTheDocument()

    // the agent answers its best guess; tapping the word offers the alternatives and sends the fix
    ws.push(reply({ utterance_id: 3, text: 'Water coming up.', understood: 'Water.', confidence: 'partial',
      words: [{ segment_id: 4, label: 'WATER', english: 'Water', source: 'best_guess', status: 'uncertain', alternatives: [{ label: 'EAT', english: 'Eat' }] }] }))
    expect(within(call).getByText('Water coming up.')).toBeInTheDocument()
    await user.click(within(call).getByRole('button', { name: 'Fix “Water”' }))
    const fixes = within(call).getByRole('group', { name: 'Fix “Water”' })
    await user.click(within(fixes).getByRole('button', { name: 'Eat' }))
    expect(ws.sentOfType('correct')).toEqual([{ type: 'correct', utterance_id: 3, segment_id: 4, label: 'EAT', text: null }])
    expect(within(call).getByRole('button', { name: 'Fix “Eat”' })).toBeInTheDocument()
    ws.push({ type: 'learned', utterance_id: 3, segment_id: 4, before: 'WATER', after: 'EAT', saved_clip: true, learning: { corrections: 1, confirmed: 1, saved_clips: 1 } })
    expect(within(call).getByText(/Got it, eat\. Saved to train on\./)).toBeInTheDocument()
    ws.push(reply({ utterance_id: 3, text: 'Hungry? Let us eat.', understood: 'Eat.', confidence: 'confirmed',
      words: [{ segment_id: 4, label: 'EAT', english: 'Eat', source: 'confirmed', status: 'uncertain', alternatives: [{ label: 'WATER', english: 'Water' }] }] }))
    expect(within(call).getByText('Hungry? Let us eat.')).toBeInTheDocument()

    // typing what a sign really was
    await user.click(within(call).getByRole('button', { name: 'Fix “Eat”' }))
    await user.click(within(within(call).getByRole('group', { name: 'Fix “Eat”' })).getByRole('button', { name: 'Type it' }))
    await user.type(within(call).getByLabelText('What did you sign?'), 'coffee{Enter}')
    expect(ws.sentOfType('correct').at(-1)).toEqual({ type: 'correct', utterance_id: 3, segment_id: 4, label: null, text: 'coffee' })

    // nothing readable: a short hint, not spoken and not a chat turn
    speak.mockClear()
    ws.push(reply({ utterance_id: 4, kind: 'missed', text: "Didn't catch that sign. Try again?", confidence: 'unclear' }))
    expect(within(call).getByText("Didn't catch that sign. Try again?")).toHaveAttribute('role', 'status')
    expect(speak).not.toHaveBeenCalled()

    // typing instead of signing
    await user.click(within(call).getByRole('button', { name: 'Type instead' }))
    await user.type(within(call).getByLabelText('Type a message'), 'my name is Sam{Enter}')
    expect(ws.sentOfType('text')).toEqual([{ type: 'text', text: 'my name is Sam', how: 'typed' }])

    await user.click(within(call).getByRole('button', { name: 'Conversation' }))
    const chat = within(call).getByRole('list', { name: 'Conversation' })
    expect(within(chat).getByRole('button', { name: 'Fix “coffee”' })).toBeInTheDocument()
    expect(within(chat).queryByText("Didn't catch that sign. Try again?")).toBeNull()
    expect(within(chat).getByText('my name is Sam')).toBeInTheDocument()
    expect(within(chat).getByText('remembered')).toBeInTheDocument()

    await user.click(within(call).getByRole('button', { name: 'End call' }))
    expect(ws.sentOfType('stop')).toHaveLength(1)
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getByRole('heading', { name: 'Last conversation' })).toBeInTheDocument()
  })

  it('offers other readings and quick replies, shows question brows, and fingerspells a name or a word', async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    render(<ConversationPage />)
    await user.click(screen.getByRole('button', { name: 'Start conversation' }))
    const ws = FakeSocket.last!
    ws.push({ type: 'ready', session_id: 's', method: 'sign_transformer', model_version: 'v', signs: [], composer: 'rule', notes: [], agent: 'llm:anthropic', mode: 'conversation', reply_mode: 'words', spell: true })
    const call = screen.getByRole('dialog', { name: 'Conversation call' })

    ws.push(reply({ utterance_id: 5, text: 'Down the hall on the left.', understood: 'Where is the bathroom?', confidence: 'partial',
      words: [{ segment_id: 9, label: 'BATHROOM', english: 'Bathroom', source: 'chosen_from_context', status: 'uncertain', alternatives: [{ label: 'WATER', english: 'Water' }] }],
      readings: ['Where is the water?'], suggestions: ['Thanks!', 'Is it far?'], face: { eyebrows: 'lowered', question: 'wh' } }))
    expect(within(call).getByText('? brows down')).toBeInTheDocument()
    await user.click(within(within(call).getByRole('group', { name: 'Other readings' })).getByRole('button', { name: 'Where is the water?' }))
    expect(ws.sentOfType('reading')).toEqual([{ type: 'reading', utterance_id: 5, index: 0 }])
    // spell the word of one sign instead of picking an alternative (then change your mind)
    await user.click(within(call).getByRole('button', { name: 'Fix “Bathroom”' }))
    await user.click(within(within(call).getByRole('group', { name: 'Fix “Bathroom”' })).getByRole('button', { name: 'Spell it' }))
    expect(ws.sentOfType('spell')).toEqual([{ type: 'spell', on: true, utterance_id: 5, segment_id: 9 }])
    ws.push({ type: 'spelling', on: true, text: '', target: { utterance_id: 5, segment_id: 9 } })
    expect(within(call).getByText(/^Spell the word/)).toBeInTheDocument()
    await user.click(within(call).getByRole('button', { name: 'Cancel' }))
    expect(ws.sentOfType('spell').at(-1)).toEqual({ type: 'spell', on: false, cancel: true })
    ws.push({ type: 'spelling', on: false, text: '', target: { utterance_id: 5, segment_id: 9 } })

    await user.click(within(within(call).getByRole('group', { name: 'Quick replies' })).getByRole('button', { name: 'Is it far?' }))
    expect(ws.sentOfType('text')).toEqual([{ type: 'text', text: 'Is it far?', how: 'picked' }])

    // spell a name: letters show while reading, then it becomes your message
    await user.click(within(call).getByRole('button', { name: 'Fingerspell' }))
    expect(ws.sentOfType('spell').at(-1)).toEqual({ type: 'spell', on: true })
    ws.push({ type: 'spelling', on: true, text: 'sa', target: null })
    expect(within(call).getByLabelText('Letters so far: SA')).toBeInTheDocument()
    await user.click(within(call).getByRole('button', { name: 'Done' }))
    expect(ws.sentOfType('spell').at(-1)).toEqual({ type: 'spell', on: false })
    ws.push({ type: 'spelling', on: false, text: 'sam', confidence: 0.8, target: null })
    expect(within(call).queryByLabelText('Letters so far: SA')).toBeNull()


    await user.click(within(call).getByRole('button', { name: 'Conversation' }))
    const chat = within(call).getByRole('list', { name: 'Conversation' })
    expect(within(chat).getByText('sam')).toBeInTheDocument()
    expect(within(chat).getByText('fingerspelled')).toBeInTheDocument()
    expect(within(chat).getByText(/eyebrows down: wh-question/)).toBeInTheDocument()
  })

  it('practises fingerspelling as its own call: words come up in turn, are saved, and never go to the agent', async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ words: ['kikki', 'sam'] }), { status: 200 })))
    render(<ConversationPage />)
    await user.click(screen.getByRole('button', { name: /Practise fingerspelling/ }))
    const ws = FakeSocket.last!
    ws.push({ type: 'ready', session_id: 's', method: 'sign_transformer', model_version: 'v', model_input: 'body-v2', signs: ['HELLO'], composer: 'rule', notes: [],
      agent: 'rule', mode: 'conversation', reply_mode: 'words', spell: true })
    const call = screen.getByRole('dialog', { name: 'Conversation call' })
    expect(await within(call).findByText('KIKKI')).toBeInTheDocument()
    await act(() => vi.advanceTimersByTimeAsync(1600))
    expect(ws.sentOfType('spell').at(-1)).toEqual({ type: 'spell', on: true, practice: 'kikki' })
    ws.push({ type: 'spelling', on: true, text: 'ki', target: null, practice: 'kikki' })
    expect(within(call).getByText(/^Practice: spell KIKKI/)).toBeInTheDocument()
    ws.push({ type: 'spelling', on: false, text: 'kiki', target: null, practice: 'kikki', practice_saved: 1 })
    expect(within(call).getByText('SAM')).toBeInTheDocument()
    expect(within(call).getByText(/1 of 20 saved/)).toBeInTheDocument()
    // spelling a name ends practice: it goes to the agent as usual
    await user.click(within(call).getByRole('button', { name: 'Fingerspell' }))
    expect(ws.sentOfType('spell').at(-1)).toEqual({ type: 'spell', on: true })
    ws.push({ type: 'spelling', on: false, text: 'sam', target: null })
    await act(() => vi.advanceTimersByTimeAsync(3000))
    expect(within(call).queryByText('SAM')).toBeNull()
    expect(ws.sentOfType('spell').filter((m) => m.practice)).toHaveLength(1)
    await user.click(within(call).getByRole('button', { name: 'Conversation' }))
    const chat = within(call).getByRole('list', { name: 'Conversation' })
    expect(within(chat).getByText('sam')).toBeInTheDocument()
    expect(within(chat).queryByText('kiki')).toBeNull()
  })
})
