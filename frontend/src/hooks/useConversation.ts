import { useCallback, useEffect, useReducer, useRef } from 'react'
import type { AgentReply, ConversationMessage, ReplyMode } from '../types/api'
import { useLiveTranslation } from './useLiveTranslation'

/** A signed conversation with the agent: the camera stream and sign captions come from
 * useLiveTranslation (on /api/conversation); this hook keeps the conversation itself. */

export type ChatTurn =
  | { id: string; who: 'agent'; at: number; reply: AgentReply }
  | { id: string; who: 'you'; at: number; text: string; how: 'signed' | 'typed' | 'chose' | 'unclear'; words?: AgentReply['words'] }

export interface ConversationState {
  turns: ChatTurn[]
  thinking: number // agent turns in progress
  replyMode: ReplyMode
  agent: string | null
}

const initial: ConversationState = { turns: [], thinking: 0, replyMode: 'words', agent: null }

type Action =
  | { type: 'message'; msg: ConversationMessage | { type: 'ready'; agent?: string; reply_mode?: ReplyMode }; at: number }
  | { type: 'you'; text: string; how: 'typed' | 'chose'; at: number }
  | { type: 'mode'; mode: ReplyMode }
  | { type: 'clear' }

let seq = 0
const nextId = () => `t${++seq}`

export function conversationReducer(s: ConversationState, a: Action): ConversationState {
  switch (a.type) {
    case 'clear':
      return { ...s, turns: [], thinking: 0 }
    case 'mode':
      return { ...s, replyMode: a.mode }
    case 'you':
      return { ...s, turns: [...s.turns, { id: nextId(), who: 'you', at: a.at, text: a.text, how: a.how }] }
  }
  const m = a.msg
  switch (m.type) {
    case 'ready':
      return { ...s, agent: m.agent ?? null, thinking: 0 }
    case 'agent_thinking':
      return { ...s, thinking: s.thinking + 1 }
    case 'settings':
      return { ...s, replyMode: m.reply_mode }
    case 'agent_reply': {
      const turns = [...s.turns]
      // what the agent understood from your signs becomes your side of the chat (typed and chosen turns are already there)
      if (m.kind !== 'greeting' && m.confidence !== 'typed' && m.confidence !== 'confirmed')
        turns.push({ id: nextId(), who: 'you', at: a.at, text: m.understood || 'Not sure what you signed', how: m.understood ? 'signed' : 'unclear', words: m.words })
      turns.push({ id: nextId(), who: 'agent', at: a.at, reply: m })
      return { ...s, turns: turns.slice(-100), thinking: m.kind === 'greeting' ? s.thinking : Math.max(0, s.thinking - 1) }
    }
  }
  return s
}

export function useConversation({ speak, voice }: { speak: (text: string) => void; voice: boolean }) {
  const [conv, dispatch] = useReducer(conversationReducer, initial)
  const voiceRef = useRef({ speak, voice })
  useEffect(() => {
    voiceRef.current = { speak, voice }
  }, [speak, voice])

  const onAnyMessage = useCallback((msg: { type: string }, at: number) => {
    if (!['ready', 'agent_thinking', 'agent_reply', 'settings'].includes(msg.type)) return
    dispatch({ type: 'message', msg: msg as ConversationMessage, at })
    const { speak: say, voice: on } = voiceRef.current
    if (on && msg.type === 'agent_reply') say((msg as AgentReply).text)
  }, [])

  const live = useLiveTranslation({ path: '/api/conversation', speechMode: 'off', speak, onAnyMessage })
  const { send, clear: clearLive } = live
  const modeRef = useRef(conv.replyMode)
  useEffect(() => {
    modeRef.current = conv.replyMode
  }, [conv.replyMode])

  // tell the agent the reply mode once connected, and whenever it changes
  useEffect(() => {
    if (live.state.status === 'live') send({ type: 'settings', reply_mode: modeRef.current })
  }, [live.state.status, send])

  const setReplyMode = useCallback(
    (mode: ReplyMode) => {
      dispatch({ type: 'mode', mode })
      send({ type: 'settings', reply_mode: mode })
    },
    [send],
  )

  const sendText = useCallback(
    (text: string) => {
      const t = text.trim()
      if (!t || !send({ type: 'text', text: t })) return false
      dispatch({ type: 'you', text: t, how: 'typed', at: Date.now() })
      return true
    },
    [send],
  )

  const choose = useCallback(
    (option: { label: string; english: string } | null) => {
      if (!send({ type: 'choose', label: option?.label ?? null })) return
      dispatch({ type: 'you', text: option ? option.english : 'None of these', how: 'chose', at: Date.now() })
    },
    [send],
  )

  const clear = useCallback(() => {
    clearLive()
    dispatch({ type: 'clear' })
  }, [clearLive])

  return { ...live, conv, setReplyMode, sendText, choose, clear }
}
