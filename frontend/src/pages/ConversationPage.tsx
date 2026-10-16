import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { FloatingWords, HandOverlay, RoundButton } from '../components/call'
import { SignPlayer } from '../components/SignPlayer'
import { Button } from '../components/ui'
import { useConversation, type ChatTurn } from '../hooks/useConversation'
import { useNow } from '../hooks/useNow'
import { useSpeech } from '../hooks/useSpeech'
import { elapsed, pct } from '../lib/format'
import type { AgentReply, ReplyMode } from '../types/api'

const CAPTION_MS = 12_000 // how long the latest exchange stays on screen

const TOOL_LABEL: Record<string, string> = {
  remember: 'remembered',
  lookup_signs: 'checked signs',
  reply: 'replied',
  ask_to_repeat: 'asked you',
}

function HowItDecided({ reply }: { reply: AgentReply }) {
  if (reply.kind === 'greeting') return null
  return (
    <p className="flex flex-wrap items-center gap-1 text-[11px] opacity-70">
      {reply.steps.map((s, i) => (
        <span key={i} title={s.summary} className={`rounded-full px-2 py-0.5 ${s.error ? 'bg-amber-400/20 text-amber-200' : 'bg-white/10'}`}>
          {s.error ? 'retried' : TOOL_LABEL[s.tool] ?? s.tool}
        </span>
      ))}
      {reply.words.some((w) => w.source === 'chosen_from_context') && <span className="rounded-full bg-amber-400/20 px-2 py-0.5 text-amber-200">guessed a sign from context</span>}
      <span>{reply.agent === 'rule' ? 'offline replies' : reply.agent.replace('llm:', 'via ')}</span>
      {reply.fallback_reason && <span title={reply.fallback_reason}>(fallback)</span>}
    </p>
  )
}

function Chat({ turns, onClear }: { turns: ChatTurn[]; onClear: () => void }) {
  const end = useRef<HTMLLIElement | null>(null)
  useEffect(() => end.current?.scrollIntoView?.({ block: 'end' }), [turns.length])
  if (turns.length === 0) return <p className="text-sm opacity-70">Your conversation will appear here.</p>
  return (
    <div className="space-y-3">
      <ol aria-label="Conversation" className="space-y-3">
        {turns.map((t) =>
          t.who === 'you' ? (
            <li key={t.id} className="ml-8 space-y-1 text-right">
              <p className={`inline-block rounded-2xl rounded-br-md px-3.5 py-2 text-sm ${t.how === 'unclear' ? 'bg-white/10 italic opacity-80' : 'bg-teal-500/90 text-black'}`}>
                {t.text}
              </p>
              <p className="text-[11px] opacity-60">
                {t.how === 'typed' ? 'typed' : t.how === 'chose' ? 'chosen' : t.words?.length ? `signed: ${t.words.map((w) => w.english).join(' · ')}` : 'signed'}
              </p>
            </li>
          ) : (
            <li key={t.id} className="mr-8 space-y-1">
              <p className="inline-block rounded-2xl rounded-bl-md bg-white/15 px-3.5 py-2 text-sm">{t.reply.text}</p>
              {t.reply.signs.length > 0 && (
                <p className="text-[11px] uppercase tracking-wide opacity-60">
                  ASL: {t.reply.signs.map((s) => (s.kind === 'sign' ? s.label.replace(/_/g, '-') : `fs-${s.word}`)).join(' ')}
                </p>
              )}
              <HowItDecided reply={t.reply} />
            </li>
          ),
        )}
        <li ref={end} aria-hidden="true" />
      </ol>
      <Button variant="ghost" onClick={onClear} className="!text-current opacity-80 hover:!bg-white/10">
        Clear conversation
      </Button>
    </div>
  )
}

function ModeSwitch({ value, onChange, dark = false }: { value: ReplyMode; onChange: (m: ReplyMode) => void; dark?: boolean }) {
  const opts: { v: ReplyMode; label: string }[] = [
    { v: 'words', label: 'Words' },
    { v: 'asl', label: 'ASL' },
  ]
  return (
    <div role="radiogroup" aria-label="Agent replies in" className={`inline-flex rounded-full p-1 ${dark ? 'bg-white/15 backdrop-blur-md' : 'bg-stone-100'}`}>
      {opts.map((o) => (
        <button
          key={o.v}
          type="button"
          role="radio"
          aria-checked={value === o.v}
          onClick={() => onChange(o.v)}
          className={`rounded-full px-3 py-1.5 text-sm font-medium transition-colors sm:px-4 ${
            value === o.v ? (dark ? 'bg-white text-black' : 'bg-white text-ink shadow-sm') : dark ? 'text-white/80' : 'text-muted'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** The agent's side of the call: its avatar, or its reply played as signs. */
function AgentTile({ reply, mode, thinking, speaking }: { reply: AgentReply | null; mode: ReplyMode; thinking: boolean; speaking: boolean }) {
  const signing = mode === 'asl' && reply && reply.signs.length > 0 && !thinking
  return (
    <section aria-label="ASL Bridge" className="absolute right-3 top-16 flex h-48 w-36 flex-col overflow-hidden rounded-3xl bg-stone-900/85 shadow-2xl ring-1 ring-white/10 backdrop-blur-md sm:right-6 sm:top-20 sm:h-80 sm:w-64">
      <div className="relative min-h-0 flex-1">
        {signing ? (
          <SignPlayer key={`${reply.utterance_id}-${reply.text}`} items={reply.signs} />
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-3">
            <div className="relative">
              {(thinking || speaking) && <span aria-hidden="true" className="absolute inset-0 animate-ping rounded-full bg-teal-400/30" />}
              <div className="relative grid h-16 w-16 place-items-center rounded-full bg-gradient-to-br from-teal-300 to-teal-700 text-2xl shadow-lg sm:h-20 sm:w-20 sm:text-3xl">
                🤟
              </div>
            </div>
            <p className="text-xs opacity-75" aria-live="polite">{thinking ? 'Thinking…' : speaking ? 'Speaking…' : 'Watching you sign'}</p>
          </div>
        )}
      </div>
      <p className="flex items-center justify-between gap-2 border-t border-white/10 px-3 py-2 text-xs">
        <span className="font-semibold">ASL Bridge</span>
        <span className="hidden opacity-60 sm:inline">{mode === 'asl' ? 'replies in ASL' : 'replies in words'}</span>
      </p>
    </section>
  )
}

export function ConversationPage() {
  const speech = useSpeech()
  const [voice, setVoice] = useState(true)
  const [showChat, setShowChat] = useState(false)
  const [typing, setTyping] = useState(false)
  const [draft, setDraft] = useState('')
  const c = useConversation({ speak: speech.speak, voice: voice && speech.supported })
  const { state, conv, attachVideo, stop } = c
  const [video, setVideo] = useState<HTMLVideoElement | null>(null)
  const videoRef = useCallback(
    (el: HTMLVideoElement | null) => {
      attachVideo(el)
      setVideo(el)
    },
    [attachVideo],
  )
  const on = state.status === 'live' || state.status === 'starting'
  const now = useNow(on)
  const agentTurns = conv.turns.filter((t): t is Extract<ChatTurn, { who: 'agent' }> => t.who === 'agent')
  const lastAgent = agentTurns[agentTurns.length - 1]?.reply ?? null
  const lastTurn = conv.turns[conv.turns.length - 1]
  const lastYou = [...conv.turns].reverse().find((t): t is Extract<ChatTurn, { who: 'you' }> => t.who === 'you')
  const recent = (t?: ChatTurn) => !!t && now - t.at < CAPTION_MS
  const question = lastTurn?.who === 'agent' && lastTurn.reply.kind === 'clarify' && lastTurn.reply.options.length > 0 ? lastTurn.reply : null
  const top = state.partial?.candidates[0]
  const thinking = conv.thinking > 0

  useEffect(() => {
    if (!on) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && !typing && stop()
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
    }
  }, [on, stop, typing])

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (c.sendText(draft)) setDraft('')
  }

  return (
    <div className="space-y-6">
      {/* Lobby */}
      <div className="mx-auto max-w-2xl space-y-6 rounded-3xl border border-line bg-white p-6 text-center shadow-[0_1px_2px_rgba(0,0,0,0.03)] sm:p-10">
        <div aria-hidden="true" className="mx-auto grid h-16 w-16 place-items-center rounded-full bg-gradient-to-br from-teal-200 to-teal-600 text-3xl">🤟</div>
        <div className="space-y-2">
          <h2 className="text-2xl font-semibold tracking-tight">Talk with ASL Bridge</h2>
          <p className="text-sm text-muted">
            A video call with an agent that understands your signs. Sign, pause, and it answers in words and voice, or signs back. When it is not
            sure what you signed, it asks. Only the supported vocabulary is recognized, and this is not a substitute for a qualified interpreter.
          </p>
        </div>
        {state.error && !on && (
          <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">
            {state.error}
          </p>
        )}
        <div className="flex flex-col items-center gap-4">
          <div className="flex flex-wrap items-center justify-center gap-4 text-sm text-muted">
            <span className="flex items-center gap-2">
              Replies in <ModeSwitch value={conv.replyMode} onChange={c.setReplyMode} />
            </span>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={voice && speech.supported} disabled={!speech.supported} onChange={(e) => setVoice(e.target.checked)} />
              Speak replies aloud
            </label>
          </div>
          <Button variant="primary" onClick={c.start} className="!rounded-full !px-7 !py-3 !text-base">
            Start conversation
          </Button>
        </div>
        <p className="text-xs text-muted">Camera frames are processed in memory and never stored. Only recognized sign names and your typed text reach the language model.</p>
      </div>
      {!on && conv.turns.length > 1 && (
        <section aria-labelledby="last-conversation" className="mx-auto max-w-2xl rounded-3xl bg-stone-900 p-6 text-white">
          <h2 id="last-conversation" className="mb-3 text-sm font-semibold uppercase tracking-wide opacity-70">Last conversation</h2>
          <Chat turns={conv.turns} onClear={c.clear} />
        </section>
      )}

      {/* Call */}
      {on && (
        <div role="dialog" aria-modal="true" aria-label="Conversation call" className="fixed inset-0 z-50 overflow-hidden bg-black text-white">
          <video ref={videoRef} muted playsInline aria-label="Your camera" className="absolute inset-0 h-full w-full object-cover" style={{ transform: 'scaleX(-1)' }} />
          <HandOverlay points={state.points} signing={state.signing} video={video} />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-black/60 to-transparent" />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 h-80 bg-gradient-to-t from-black/75 to-transparent" />

          <div className="absolute left-0 top-0 flex items-center gap-2 p-4 sm:p-6">
            <div className="flex items-center gap-2 rounded-full bg-black/40 px-3 py-1.5 text-sm font-medium backdrop-blur-md">
              <span className={`h-2.5 w-2.5 rounded-full ${state.signing ? 'animate-pulse bg-teal-400' : state.hands ? 'bg-white' : 'bg-stone-500'}`} aria-hidden="true" />
              {state.status === 'starting' ? 'Connecting…' : state.signing ? 'Signing…' : state.hands ? 'Watching your hands' : 'No hands in view'}
            </div>
            <span className="rounded-full bg-black/40 px-3 py-1.5 text-sm tabular-nums backdrop-blur-md" aria-label="Call length">{elapsed(state.startedAt, now)}</span>
          </div>

          <AgentTile reply={lastAgent} mode={conv.replyMode} thinking={thinking} speaking={speech.speaking} />

          {state.error && (
            <p role="alert" className="absolute left-1/2 top-20 w-[min(90%,32rem)] -translate-x-1/2 rounded-2xl bg-red-600/90 px-4 py-2 text-center text-sm">
              {state.error}
            </p>
          )}

          <div className={`absolute inset-x-0 flex flex-col items-center gap-3 px-4 ${typing ? 'bottom-44 sm:bottom-48' : 'bottom-28 sm:bottom-32'}`}>
            {state.signing && top && (
              <p className="rounded-full bg-black/40 px-4 py-1 text-base italic backdrop-blur-md">
                maybe “{top.english}” <span className="opacity-70">{pct(top.score)}</span>
              </p>
            )}
            <FloatingWords signs={state.signs} now={now} />
            {recent(lastYou) && lastYou && lastYou.how !== 'unclear' && (
              <p className="max-w-[min(92%,40rem)] rounded-full bg-black/40 px-4 py-1.5 text-sm backdrop-blur-md">
                <span className="opacity-60">You: </span>
                {lastYou.text}
              </p>
            )}
            {thinking ? (
              <p className="rounded-2xl bg-black/55 px-5 py-2.5 text-base opacity-80 backdrop-blur-md">
                ASL Bridge is thinking<span className="animate-pulse">…</span>
              </p>
            ) : (
              lastAgent && (recent(agentTurns[agentTurns.length - 1]) || question) && (
                <p aria-live="polite" className="max-w-[min(92%,48rem)] rounded-2xl bg-white/90 px-6 py-3 text-center text-xl font-medium leading-snug text-ink shadow-xl sm:text-2xl">
                  {lastAgent.text}
                </p>
              )
            )}
            {question && !thinking && (
              <div role="group" aria-label="Answer the question" className="flex flex-wrap justify-center gap-2">
                {question.options.map((o) => (
                  <button key={o.label} type="button" onClick={() => c.choose(o)} className="rounded-full bg-teal-400 px-5 py-2 text-base font-semibold text-black shadow-lg hover:bg-teal-300">
                    {o.english}
                  </button>
                ))}
                <button type="button" onClick={() => c.choose(null)} className="rounded-full bg-white/20 px-5 py-2 text-base backdrop-blur-md hover:bg-white/30">
                  None of these
                </button>
              </div>
            )}
          </div>

          {typing && (
            <form onSubmit={submit} className="absolute inset-x-0 bottom-24 mx-auto flex w-[min(92%,36rem)] gap-2 sm:bottom-28">
              <input
                autoFocus
                aria-label="Type a message"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => e.key === 'Escape' && setTyping(false)}
                placeholder="Type instead of signing…"
                maxLength={500}
                className="min-w-0 flex-1 rounded-full bg-white/90 px-5 py-3 text-ink placeholder:text-stone-500"
              />
              <button type="submit" className="rounded-full bg-teal-400 px-5 font-semibold text-black hover:bg-teal-300">Send</button>
            </form>
          )}

          <div className="absolute inset-x-0 bottom-0 flex items-center justify-center gap-2 px-2 py-5 sm:gap-5 sm:p-6">
            <ModeSwitch value={conv.replyMode} onChange={c.setReplyMode} dark />
            <RoundButton label={voice ? 'Voice on' : 'Voice off'} onClick={() => setVoice((v) => !v)} disabled={!speech.supported} pressed={voice}>
              {voice ? '🔊' : '🔇'}
            </RoundButton>
            <RoundButton label="Type instead" onClick={() => setTyping((v) => !v)} pressed={typing}>⌨</RoundButton>
            <RoundButton label="Done signing" onClick={c.endSentence} disabled={state.status !== 'live'}>↵</RoundButton>
            <RoundButton label="Conversation" onClick={() => setShowChat((v) => !v)} pressed={showChat}>☰</RoundButton>
            <RoundButton label="End call" onClick={stop} tone="end">
              <svg aria-hidden="true" viewBox="0 0 24 24" className="h-7 w-7 rotate-[135deg] fill-current">
                <path d="M6.6 10.8a15.1 15.1 0 0 0 6.6 6.6l2.2-2.2a1 1 0 0 1 1-.25 11.4 11.4 0 0 0 3.6.57 1 1 0 0 1 1 1V20a1 1 0 0 1-1 1A17 17 0 0 1 3 4a1 1 0 0 1 1-1h3.5a1 1 0 0 1 1 1c0 1.25.2 2.45.57 3.57a1 1 0 0 1-.25 1z" />
              </svg>
            </RoundButton>
          </div>

          {showChat && (
            <aside aria-label="Conversation history" className="absolute bottom-28 left-4 top-20 w-[min(90%,22rem)] overflow-y-auto rounded-2xl bg-black/75 p-4 backdrop-blur-md sm:left-6">
              <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide opacity-80">Conversation</h2>
              <Chat turns={conv.turns} onClear={c.clear} />
            </aside>
          )}
        </div>
      )}
    </div>
  )
}
