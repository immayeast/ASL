import { useCallback, useEffect, useReducer, useRef } from 'react'
import type { AgentReply, ConversationMessage, LearnedMessage, ReplyMode, UnderstoodWord } from '../types/api'
import { useLiveTranslation } from './useLiveTranslation'

/** A signed conversation with the agent: the camera stream and sign captions come from
 * useLiveTranslation (on /api/conversation); this hook keeps the conversation itself.
 * The agent never stops to ask what a sign was: it answers its best reading, and the signer can tap
 * any word of their caption to fix it. Each fix is sent back so the agent re-answers and learns. */

export type ChatTurn =
  | { id: string; who: 'agent'; at: number; reply: AgentReply }
  | { id: string; who: 'you'; at: number; text: string; how: 'signed' | 'typed'; utteranceId?: number; words?: UnderstoodWord[] }

export interface ConversationState {
  turns: ChatTurn[]
  thinking: number // agent turns in progress
  replyMode: ReplyMode
  learn: boolean // save corrected signs as training clips
  agent: string | null
  hint: { text: string; at: number } | null // "didn't catch that" under the captions
  learned: (LearnedMessage & { at: number }) | null
}

const initial: ConversationState = { turns: [], thinking: 0, replyMode: 'words', learn: true, agent: null, hint: null, learned: null }

type Action =
  | { type: 'message'; msg: ConversationMessage | { type: 'ready'; agent?: string; reply_mode?: ReplyMode; learn?: boolean }; at: number }
  | { type: 'you'; text: string; at: number }
  | { type: 'fix'; utteranceId: number; segmentId: number; english: string | null; label: string | null }
  | { type: 'mode'; mode: ReplyMode }
  | { type: 'learn'; on: boolean }
  | { type: 'clear' }

let seq = 0
const nextId = () => `t${++seq}`

const sentence = (words: UnderstoodWord[]) => {
  const s = words.filter((w) => w.english).map((w) => w.english).join(' ')
  return s ? `${s[0].toUpperCase()}${s.slice(1)}.` : ''
}

export function conversationReducer(s: ConversationState, a: Action): ConversationState {
  switch (a.type) {
    case 'clear':
      return { ...s, turns: [], thinking: 0, hint: null, learned: null }
    case 'mode':
      return { ...s, replyMode: a.mode }
    case 'learn':
      return { ...s, learn: a.on }
    case 'you':
      return { ...s, hint: null, turns: [...s.turns, { id: nextId(), who: 'you', at: a.at, text: a.text, how: 'typed' }] }
    case 'fix': {
      // show the fix right away; the agent's re-answer follows
      const turns = s.turns.map((t) => {
        if (t.who !== 'you' || t.utteranceId !== a.utteranceId || !t.words) return t
        const words = t.words.map((w): UnderstoodWord =>
          w.segment_id === a.segmentId ? { ...w, label: a.label ?? (a.english ? a.english.toUpperCase() : null), english: a.english, source: a.english ? 'confirmed' : 'left_out', alternatives: [] } : w,
        )
        return { ...t, words, text: sentence(words) || t.text }
      })
      return { ...s, turns }
    }
  }
  const m = a.msg
  switch (m.type) {
    case 'ready':
      return { ...s, agent: m.agent ?? null, thinking: 0 }
    case 'agent_thinking':
      return { ...s, thinking: s.thinking + 1 }
    case 'settings':
      return { ...s, replyMode: m.reply_mode, learn: m.learn ?? s.learn }
    case 'learned':
      return { ...s, learned: { ...m, at: a.at } }
    case 'agent_reply': {
      const thinking = m.kind === 'greeting' ? s.thinking : Math.max(0, s.thinking - 1)
      if (m.kind === 'missed') return { ...s, thinking, hint: { text: m.text, at: a.at } }
      let turns = [...s.turns]
      if (m.kind !== 'greeting' && m.confidence !== 'typed') {
        // what the agent understood from your signs is your side of the chat; a correction updates that turn
        const mine = turns.findIndex((t) => t.who === 'you' && t.utteranceId === m.utterance_id)
        const you: ChatTurn = { id: mine >= 0 ? turns[mine].id : nextId(), who: 'you', at: a.at, text: m.understood || sentence(m.words), how: 'signed', utteranceId: m.utterance_id, words: m.words }
        if (mine >= 0) turns[mine] = you
        else turns.push(you)
      }
      turns.push({ id: nextId(), who: 'agent', at: a.at, reply: m })
      turns = turns.slice(-100)
      return { ...s, turns, thinking, hint: null }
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
    if (!['ready', 'agent_thinking', 'agent_reply', 'settings', 'learned'].includes(msg.type)) return
    dispatch({ type: 'message', msg: msg as ConversationMessage, at })
    const { speak: say, voice: on } = voiceRef.current
    if (on && msg.type === 'agent_reply' && (msg as AgentReply).kind !== 'missed') say((msg as AgentReply).text)
  }, [])

  // 640-pixel frames: hands further from the camera are still found and their fingers resolved
  const live = useLiveTranslation({ path: '/api/conversation', width: 640, speechMode: 'off', speak, onAnyMessage })
  const { send, clear: clearLive } = live
  const settingsRef = useRef({ mode: conv.replyMode, learn: conv.learn })
  useEffect(() => {
    settingsRef.current = { mode: conv.replyMode, learn: conv.learn }
  }, [conv.replyMode, conv.learn])

  // tell the agent the reply mode and learning choice once connected
  useEffect(() => {
    if (live.state.status === 'live') send({ type: 'settings', reply_mode: settingsRef.current.mode, learn: settingsRef.current.learn })
  }, [live.state.status, send])

  const setReplyMode = useCallback(
    (mode: ReplyMode) => {
      dispatch({ type: 'mode', mode })
      send({ type: 'settings', reply_mode: mode })
    },
    [send],
  )

  const setLearn = useCallback(
    (on: boolean) => {
      dispatch({ type: 'learn', on })
      send({ type: 'settings', learn: on })
    },
    [send],
  )

  const sendText = useCallback(
    (text: string) => {
      const t = text.trim()
      if (!t || !send({ type: 'text', text: t })) return false
      dispatch({ type: 'you', text: t, at: Date.now() })
      return true
    },
    [send],
  )

  /** Fix one word of what you signed: pick one of its alternatives, type what it was, or remove it (both null). */
  const correct = useCallback(
    (utteranceId: number, segmentId: number, fix: { label: string; english: string } | { text: string } | null) => {
      const msg = { type: 'correct', utterance_id: utteranceId, segment_id: segmentId, label: fix && 'label' in fix ? fix.label : null, text: fix && 'text' in fix ? fix.text.trim() : null }
      if (!send(msg)) return false
      const english = fix ? ('english' in fix ? fix.english : fix.text.trim()) : null
      dispatch({ type: 'fix', utteranceId, segmentId, english, label: msg.label })
      return true
    },
    [send],
  )

  const clear = useCallback(() => {
    clearLive()
    dispatch({ type: 'clear' })
  }, [clearLive])

  return { ...live, conv, setReplyMode, setLearn, sendText, correct, clear }
}
