import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { FloatingWords, HandOverlay, LiveGuesses, RoundButton, TrackingStatus } from '../components/call'
import { SignPlayer } from '../components/SignPlayer'
import { Button } from '../components/ui'
import { useConversation, type ChatTurn } from '../hooks/useConversation'
import { useNow } from '../hooks/useNow'
import { useSpeech } from '../hooks/useSpeech'
import { useSystem } from '../hooks/useSystem'
import { elapsed } from '../lib/format'
import { api } from '../services/api'
import type { AgentReply, ReplyMode, UnderstoodWord } from '../types/api'

const CAPTION_MS = 12_000 // how long the latest exchange stays on screen
const HINT_MS = 5_000

/** The word being fixed: which utterance and which sign in it. */
type FixTarget = { utteranceId: number; segmentId: number }
type YouTurn = Extract<ChatTurn, { who: 'you' }>

const unsure = (w: UnderstoodWord) => w.source === 'best_guess' || w.source === 'chosen_from_context' || w.source === 'left_out'

/** What you signed, word by word. Words the agent was unsure of are underlined; tap any word to fix it. */
function Words({ turn, fixing, onPick, dark = true }: { turn: YouTurn; fixing: FixTarget | null; onPick: (t: FixTarget) => void; dark?: boolean }) {
  if (!turn.words?.length || turn.utteranceId === undefined) return <>{turn.text}</>
  const uid = turn.utteranceId
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-1.5 gap-y-1">
      {turn.words.map((w) => {
        const active = fixing?.utteranceId === uid && fixing.segmentId === w.segment_id
        return (
          <button
            key={w.segment_id}
            type="button"
            onClick={() => onPick({ utteranceId: uid, segmentId: w.segment_id })}
            aria-pressed={active}
            aria-label={`Fix “${w.english ?? 'left out sign'}”`}
            className={`rounded-md px-1 ${active ? (dark ? 'bg-white text-black' : 'bg-black/80 text-white') : 'hover:bg-white/20'} ${
              unsure(w) ? 'underline decoration-amber-300 decoration-dotted decoration-2 underline-offset-4' : ''
            } ${w.label === null ? 'opacity-60' : ''}`}
          >
            {w.english ?? '…'}
          </button>
        )
      })}
    </span>
  )
}

/** Alternatives for the word being fixed, plus typing it in or removing it. */
function FixBar({ word, onFix, onType, onSpell, onClose }: { word: UnderstoodWord; onFix: (fix: { label: string; english: string } | null) => void; onType: () => void; onSpell?: () => void; onClose: () => void }) {
  const alts = (word.alternatives ?? []).filter((a) => a.label !== word.label)
  return (
    <div role="group" aria-label={`Fix “${word.english ?? 'left out sign'}”`} className="flex max-w-[min(94%,44rem)] flex-wrap items-center justify-center gap-2 rounded-2xl bg-black/55 px-3 py-2 backdrop-blur-md">
      <span className="text-sm opacity-75">{alts.length ? 'It was' : 'Fix it'}</span>
      {alts.map((a) => (
        <button key={a.label} type="button" onClick={() => onFix(a)} className="rounded-full bg-teal-400 px-4 py-1.5 text-sm font-semibold text-black hover:bg-teal-300">
          {a.english}
        </button>
      ))}
      {onSpell && <button type="button" onClick={onSpell} className="rounded-full bg-white/20 px-4 py-1.5 text-sm hover:bg-white/30">Spell it</button>}
      <button type="button" onClick={onType} className="rounded-full bg-white/20 px-4 py-1.5 text-sm hover:bg-white/30">Type it</button>
      {word.label !== null && (
        <button type="button" onClick={() => onFix(null)} className="rounded-full bg-white/20 px-4 py-1.5 text-sm hover:bg-white/30">Remove</button>
      )}
      <button type="button" onClick={onClose} aria-label="Close" className="rounded-full px-2 py-1 text-sm opacity-70 hover:opacity-100">✕</button>
    </div>
  )
}

/** Other readings of what you signed; tap one and the agent answers that instead. */
function Readings({ readings, onPick, dark = true }: { readings?: string[]; onPick?: (index: number) => void; dark?: boolean }) {
  if (!readings?.length) return null
  return (
    <span role="group" aria-label="Other readings" className="flex flex-wrap items-center justify-center gap-1.5 text-sm">
      <span className="opacity-60">or</span>
      {readings.map((r, i) => (
        <button
          key={r}
          type="button"
          disabled={!onPick}
          onClick={() => onPick?.(i)}
          className={`rounded-full px-3 py-1 ${dark ? 'bg-white/15 hover:bg-white/25' : 'bg-black/10 hover:bg-black/20'} disabled:cursor-default`}
        >
          {r}
        </button>
      ))}
    </span>
  )
}

const FACE_LABEL = { raised: 'eyebrows up: yes/no question', lowered: 'eyebrows down: wh-question' } as const

const HOW_LABEL = { signed: 'signed', typed: 'typed', picked: 'tapped', spelled: 'fingerspelled' } as const

const TOOL_LABEL: Record<string, string> = {
  remember: 'remembered',
  lookup_signs: 'checked signs',
  reply: 'replied',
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
      {reply.words.some(unsure) && <span className="rounded-full bg-amber-400/20 px-2 py-0.5 text-amber-200">guessed a sign, tap it to fix</span>}
      <span>{reply.agent === 'rule' ? 'offline replies' : reply.agent.replace('llm:', 'via ')}</span>
      {reply.fallback_reason && <span title={reply.fallback_reason}>(fallback)</span>}
      {reply.latency_ms != null && <span title="Time the agent took to answer">{(reply.latency_ms / 1000).toFixed(1)} s</span>}
    </p>
  )
}

function Chat({ turns, onClear, fixing, onPick, onReading }: { turns: ChatTurn[]; onClear: () => void; fixing: FixTarget | null; onPick: (t: FixTarget) => void; onReading?: (utteranceId: number, index: number) => void }) {
  const end = useRef<HTMLLIElement | null>(null)
  useEffect(() => end.current?.scrollIntoView?.({ block: 'end' }), [turns.length])
  if (turns.length === 0) return <p className="text-sm opacity-70">Your conversation will appear here.</p>
  return (
    <div className="space-y-3">
      <ol aria-label="Conversation" className="space-y-3">
        {turns.map((t) =>
          t.who === 'you' ? (
            <li key={t.id} className="ml-8 space-y-1 text-right">
              <p className="inline-block rounded-2xl rounded-br-md bg-teal-500/90 px-3.5 py-2 text-sm text-black">
                {t.how === 'signed' && t.words?.length ? <Words turn={t} fixing={fixing} onPick={onPick} dark={false} /> : t.text}
              </p>
              {t.utteranceId !== undefined && (
                <Readings readings={t.readings} onPick={onReading ? (i) => onReading(t.utteranceId as number, i) : undefined} />
              )}
              <p className="text-[11px] opacity-60">
                {t.how === 'signed' && t.words?.some(unsure) ? 'signed, tap a word to fix it' : HOW_LABEL[t.how]}
                {t.face && ` · ${FACE_LABEL[t.face.eyebrows]}`}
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
  // signing back is the agent's main way of answering, so it gets a large share of the screen; in words mode the
  // reply is the big caption and the tile is just a small sign of who is on the call
  const size = mode === 'asl' ? 'h-[42vh] w-[min(46vw,24rem)] sm:h-[60vh] sm:w-[min(40vw,30rem)]' : 'h-32 w-28 sm:h-44 sm:w-40'
  return (
    <section aria-label="ASL Conversation Agent" className={`absolute right-3 top-14 flex flex-col overflow-hidden rounded-3xl bg-stone-900/85 shadow-2xl ring-1 ring-white/10 backdrop-blur-md sm:right-6 sm:top-16 ${size}`}>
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
            <p className="text-xs opacity-75" aria-live="polite">{thinking ? 'Thinking…' : speaking ? 'Speaking aloud…' : 'Watching you sign'}</p>
          </div>
        )}
      </div>
      <p className="flex items-center justify-between gap-2 border-t border-white/10 px-3 py-1.5 text-[11px] opacity-70">
        <span className="truncate font-semibold">ASL Conversation Agent</span>
        <span className="hidden sm:inline">{mode === 'asl' ? 'signs back' : 'replies in words'}</span>
      </p>
    </section>
  )
}

const PRACTICE_GOAL = 20 // practice spellings worth a fine-tune (scripts/train_fingerspelling.py --personal)

/** Practice: the agent waits while you spell words you chose, one after another; each spelling is saved with its
 * word so the reader can be fine-tuned on your hand overnight. */
function PracticePanel({ words, word, saved, last, onWords, onSkip, onClose }: {
  words: string[]; word: string | null; saved: number; last: { text: string; practice?: string | null; practice_saved?: number | null } | null
  onWords: (w: string[]) => void; onSkip: () => void; onClose: () => void
}) {
  const [draft, setDraft] = useState(words.join(', '))
  if (!word)
    return (
      <form onSubmit={(e) => { e.preventDefault(); onWords(draft.split(/[,\n]/).map((w) => w.trim()).filter((w) => w.length >= 2)) }}
        className="flex w-[min(92vw,30rem)] flex-wrap items-center justify-center gap-2 rounded-3xl bg-black/70 px-5 py-4 backdrop-blur-md">
        <label htmlFor="practice-words" className="w-full text-center text-sm opacity-80">Words to practise spelling (your name, places, words it misreads)</label>
        <input id="practice-words" autoFocus value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="kikki, boston, coffee"
          className="min-w-0 flex-1 rounded-full bg-white/90 px-4 py-2 text-ink" />
        <button type="submit" className="rounded-full bg-teal-400 px-4 py-2 font-semibold text-black hover:bg-teal-300">Start</button>
        <button type="button" onClick={onClose} className="rounded-full bg-white/20 px-4 py-2 hover:bg-white/30">Close</button>
      </form>
    )
  return (
    <div role="status" className="flex w-[min(92vw,30rem)] flex-col items-center gap-2 rounded-3xl bg-black/70 px-5 py-4 text-center backdrop-blur-md">
      <span className="text-sm opacity-80">Practice: spell</span>
      <span className="font-mono text-5xl font-semibold tracking-[0.15em] sm:text-6xl">{word.toUpperCase()}</span>
      <span className="text-sm opacity-80">
        {saved} of {PRACTICE_GOAL} saved
        {last && last.practice && <> · last one read as “{last.text || '…'}”{last.practice_saved ? '' : ' (too short, not saved)'}</>}
      </span>
      {saved >= PRACTICE_GOAL && (
        <span className="text-sm text-teal-300">Enough to fit the reader to your hand: run train_fingerspelling.py --personal tonight.</span>
      )}
      <div className="flex gap-2">
        <button type="button" onClick={onSkip} className="rounded-full bg-white/20 px-4 py-1.5 text-sm hover:bg-white/30">Next word</button>
        <button type="button" onClick={onClose} className="rounded-full bg-white/20 px-4 py-1.5 text-sm hover:bg-white/30">Stop practice</button>
      </div>
    </div>
  )
}

/** Names and words the signer spells often. A fingerspelled reading close to one of them becomes that word, which
 * catches a dropped double letter ("kiki" for "kikki") or a rushed letter. */
function SpelledWordsField() {
  const [text, setText] = useState('')
  const [saved, setSaved] = useState<'idle' | 'saved' | 'failed'>('idle')
  useEffect(() => {
    api.spelledWords().then((r) => setText(r.words.join(', ')), () => undefined)
  }, [])
  const save = (e: FormEvent) => {
    e.preventDefault()
    api.setSpelledWords(text.split(/[,\n]/)).then(
      (r) => {
        setText(r.words.join(', '))
        setSaved('saved')
      },
      () => setSaved('failed'),
    )
  }
  return (
    <form onSubmit={save} className="flex w-full max-w-md flex-wrap items-center justify-center gap-2 text-sm text-muted">
      <label htmlFor="spelled-words">Names you fingerspell</label>
      <input id="spelled-words" value={text} placeholder="your name, a street, a pet" onChange={(e) => { setText(e.target.value); setSaved('idle') }}
        className="min-w-0 flex-1 rounded-full border border-line px-3 py-1.5 text-ink" />
      <button type="submit" className="rounded-full border border-line px-3 py-1.5 hover:text-ink">
        {saved === 'saved' ? 'Saved' : saved === 'failed' ? 'Try again' : 'Save'}
      </button>
    </form>
  )
}

export function ConversationPage() {
  const speech = useSpeech()
  // hosted for others (a workshop): nothing is kept, so the learning, memory and practice controls are hidden
  const hosted = useSystem().system?.hosted ?? false
  const [voice, setVoice] = useState(false) // captions and signs come first; speech is for hearing people nearby
  const [forgot, setForgot] = useState<'idle' | 'done' | 'failed'>('idle')
  const forget = () => api.forgetConversations().then(() => setForgot('done'), () => setForgot('failed'))
  const [showChat, setShowChat] = useState(false)
  const [typing, setTyping] = useState(false)
  const [draft, setDraft] = useState('')
  const [fixing, setFixing] = useState<FixTarget | null>(null)
  const [typingFix, setTypingFix] = useState(false)
  const c = useConversation({ speak: speech.speak, voice: voice && speech.supported })
  const { state, conv, attachVideo, stop, stopSpelling } = c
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
  const lastYou = [...conv.turns].reverse().find((t): t is YouTurn => t.who === 'you')
  const recent = (t?: ChatTurn) => !!t && now - t.at < CAPTION_MS
  const fixTurn = fixing ? conv.turns.find((t): t is YouTurn => t.who === 'you' && t.utteranceId === fixing.utteranceId) : undefined
  const fixWord = fixing ? fixTurn?.words?.find((w) => w.segment_id === fixing.segmentId) ?? null : null
  const hint = conv.hint && now - conv.hint.at < HINT_MS ? conv.hint.text : null
  const learned = conv.learned && now - conv.learned.at < HINT_MS && conv.learned.after && conv.learned.before !== conv.learned.after ? conv.learned : null
  const pick = (t: FixTarget) => setFixing((f) => (f && f.utteranceId === t.utteranceId && f.segmentId === t.segmentId ? null : t))
  const fix = (f: { label: string; english: string } | { text: string } | null) => {
    if (fixing && c.correct(fixing.utteranceId, fixing.segmentId, f)) {
      setFixing(null)
      if (typingFix) {
        setTyping(false)
        setTypingFix(false)
        setDraft('')
      }
    }
  }
  const thinking = conv.thinking > 0
  const spelling = conv.spelling
  const spellFix = () => {
    if (fixing && c.startSpelling(fixing)) setFixing(null)
  }
  const toggleSpell = () => {
    if (spelling) return c.stopSpelling()
    setPractice(null) // spelling a name ends practice, so the name goes to the agent
    c.startSpelling()
  }
  // practice: words to spell in turn; `base` is how many were saved when practice started, `skip` words skipped
  const [practice, setPractice] = useState<{ words: string[]; base: number; skip: number } | null>(null)
  const practiceWord = practice?.words.length
    ? practice.words[(conv.practiceSaved - practice.base + practice.skip) % practice.words.length]
    : null
  // practice is its own kind of call, started from the start screen: a normal call never spells for practice
  const practiceNext = useRef(false)
  const startCall = (forPractice: boolean) => {
    practiceNext.current = forPractice
    setPractice(null)
    c.start()
  }
  const closePractice = () => {
    setPractice(null)
    if (spelling?.practice) c.stopSpelling(true)
  }
  const endCall = useCallback(() => {
    setPractice(null)
    stop()
  }, [stop])
  const live = state.status === 'live'
  const startSpelling = c.startSpelling
  const practiceSaved = conv.practiceSaved
  useEffect(() => {
    if (!live || !practiceNext.current) return
    practiceNext.current = false
    api.spelledWords().then(
      (r) => setPractice({ words: r.words, base: practiceSaved, skip: 0 }),
      () => setPractice({ words: [], base: practiceSaved, skip: 0 }),
    )
  }, [live, practiceSaved])
  useEffect(() => {
    // the next practice spelling starts by itself a moment after the last one, so you can keep going hands-free
    if (!practiceWord || spelling || !live) return
    const id = window.setTimeout(() => startSpelling(null, practiceWord), 1500)
    return () => window.clearTimeout(id)
  }, [practiceWord, spelling, live, startSpelling, conv.practiced?.at])
  const lastAgentRecent = !!lastAgent && recent(agentTurns[agentTurns.length - 1])

  useEffect(() => {
    if (!on) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || typing) return
      if (spelling) stopSpelling(true)
      else endCall()
    }
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
    }
  }, [on, endCall, typing, spelling, stopSpelling])

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (typingFix) {
      if (draft.trim()) fix({ text: draft })
    } else if (c.sendText(draft)) setDraft('')
  }
  const typeFix = () => {
    setTypingFix(true)
    setTyping(true)
    setDraft('')
  }

  return (
    <div className="space-y-6">
      {/* Lobby */}
      <div className="mx-auto max-w-2xl space-y-6 rounded-3xl border border-line bg-white p-6 text-center shadow-[0_1px_2px_rgba(0,0,0,0.03)] sm:p-10">
        <div aria-hidden="true" className="mx-auto grid h-16 w-16 place-items-center rounded-full bg-gradient-to-br from-teal-200 to-teal-600 text-3xl">🤟</div>
        <div className="space-y-2">
          <h2 className="text-2xl font-semibold tracking-tight">Talk with the ASL Conversation Agent</h2>
          <p className="text-sm text-muted">
            A video call with an agent that understands your signs. Sign, then lower your hands, and it answers in large captions or signs back.
            When it is not sure what you signed, it answers its best guess and you can tap any word of your caption to fix it. Only the supported vocabulary is recognized, and this is not a substitute for a qualified interpreter.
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
              Also speak replies aloud (for hearing people nearby)
            </label>
            {!hosted && (
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={conv.learn} onChange={(e) => c.setLearn(e.target.checked)} />
                Learn from my corrections
              </label>
            )}
          </div>
          <SpelledWordsField />
          <Button variant="primary" onClick={() => startCall(false)} className="!rounded-full !px-7 !py-3 !text-base">
            Start conversation
          </Button>
          {!hosted && (
            <button type="button" onClick={() => startCall(true)} className="text-sm text-muted underline hover:text-ink">
              Practise fingerspelling, so it reads your hand better
            </button>
          )}
          {!hosted && (
          <p className="text-xs text-muted">
            The agent keeps what you talked about from call to call, and only brings it up when you ask it to remember ("do you remember me?"). It is kept on this computer and sent to the language model with each turn.{' '}
            {forgot === 'done' ? (
              <span role="status">Forgotten.</span>
            ) : (
              <button type="button" onClick={forget} className="underline hover:text-ink">
                {forgot === 'failed' ? 'Could not forget; try again' : 'Forget past conversations'}
              </button>
            )}
          </p>
          )}
        </div>
        <p className="text-xs text-muted">
          Camera frames are processed in memory and never stored. The language model gets the recognized sign names with their alternatives, whether your eyebrows
          marked a question, your typed text and what the agent remembers; never video or images.{' '}
          {hosted
            ? 'On this demo nothing you sign is kept, and each call starts fresh.'
            : 'With learning on, a sign you correct is saved on this computer as hand, body and face points (not video) to train the model on your signing.'}
        </p>
      </div>
      {!on && conv.turns.length > 1 && (
        <section aria-labelledby="last-conversation" className="mx-auto max-w-2xl rounded-3xl bg-stone-900 p-6 text-white">
          <h2 id="last-conversation" className="mb-3 text-sm font-semibold uppercase tracking-wide opacity-70">Last conversation</h2>
          <Chat turns={conv.turns} onClear={c.clear} fixing={null} onPick={() => undefined} />
        </section>
      )}

      {/* Call */}
      {on && (
        <div role="dialog" aria-modal="true" aria-label="Conversation call" className="fixed inset-0 z-50 overflow-hidden bg-black text-white">
          <video ref={videoRef} muted playsInline aria-label="Your camera" className="absolute inset-0 h-full w-full object-cover" style={{ transform: 'scaleX(-1)' }} />
          <HandOverlay points={state.points} pose={state.pose} face={state.face} signing={state.signing} video={video} view={state.view} />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-black/60 to-transparent" />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 h-80 bg-gradient-to-t from-black/75 to-transparent" />

          <div className="absolute left-0 top-0 flex items-start gap-2 p-3 text-xs sm:p-5">
            <div className="flex items-center gap-2 rounded-full bg-black/20 px-2.5 py-1 opacity-70">
              <span className={`h-2.5 w-2.5 rounded-full ${state.signing ? 'animate-pulse bg-teal-400' : state.hands ? 'bg-white' : 'bg-stone-500'}`} aria-hidden="true" />
              {state.status === 'starting' ? 'Connecting…' : state.signing ? 'Signing…' : state.hands ? 'Watching your hands' : 'No hands in view'}
            </div>
            <span className="rounded-full bg-black/20 px-2.5 py-1 tabular-nums opacity-50" aria-label="Call length">{elapsed(state.startedAt, now)}</span>
            <TrackingStatus hands={state.hands} pose={!!state.pose} face={!!state.face} model={state.model} agent={conv.agent} agentModel={conv.agentModel} />
            {conv.agent === 'rule' && (
              <span role="note" title="Set ASL_LLM_PROVIDER with WORKSHOP_TOKEN, OPENROUTER_API_KEY or ANTHROPIC_API_KEY in .env and restart for a real conversation" className="rounded-full bg-amber-400/80 px-2.5 py-1 font-medium text-black">
                Offline: canned replies, no language model connected
              </span>
            )}
          </div>

          <AgentTile reply={lastAgent} mode={conv.replyMode} thinking={thinking} speaking={speech.speaking} />

          {state.error && (
            <p role="alert" className="absolute left-1/2 top-20 w-[min(90%,32rem)] -translate-x-1/2 rounded-2xl bg-red-600/90 px-4 py-2 text-center text-sm">
              {state.error}
            </p>
          )}

          <div className={`absolute inset-x-0 flex flex-col items-center gap-3 px-4 ${conv.replyMode === 'asl' ? 'sm:pr-[42vw]' : ''} ${typing ? 'bottom-44 sm:bottom-48' : 'bottom-28 sm:bottom-32'}`}>
            {state.signing && state.partial && <LiveGuesses candidates={state.partial.candidates} confident={state.partial.confident} />}
            <FloatingWords signs={state.signs} now={now} />
            {hint && (
              <p role="status" className="rounded-full bg-amber-400/90 px-4 py-1.5 text-sm font-medium text-black">{hint}</p>
            )}
            {learned && (
              <p role="status" className="rounded-full bg-teal-400/90 px-4 py-1.5 text-sm font-medium text-black">
                Got it, {learned.after?.replace(/_/g, ' ').toLowerCase()}.{learned.saved_clip ? ' Saved to train on.' : ''}
              </p>
            )}
            {lastYou && (recent(lastYou) || (fixing && fixing.utteranceId === lastYou.utteranceId)) && (
              <p className="max-w-[min(92%,44rem)] rounded-2xl bg-black/45 px-4 py-2 text-lg backdrop-blur-md sm:text-xl">
                <span className="opacity-60">You: </span>
                {lastYou.how === 'signed' ? <Words turn={lastYou} fixing={fixing} onPick={pick} /> : lastYou.text}
                {lastYou.face && (
                  <span title={FACE_LABEL[lastYou.face.eyebrows]} className="ml-2 rounded-full bg-white/20 px-2 py-0.5 text-xs">
                    ? {lastYou.face.eyebrows === 'raised' ? 'brows up' : 'brows down'}
                  </span>
                )}
              </p>
            )}
            {lastYou && lastYou.utteranceId !== undefined && !fixing && !thinking && recent(lastYou) && (
              <Readings readings={lastYou.readings} onPick={(i) => c.pickReading(lastYou.utteranceId as number, i)} />
            )}
            {fixWord && <FixBar word={fixWord} onFix={fix} onType={typeFix} onSpell={conv.canSpell ? spellFix : undefined} onClose={() => setFixing(null)} />}
            {practice && !spelling && (
              <PracticePanel words={practice.words} word={practiceWord} saved={conv.practiceSaved - practice.base} last={conv.practiced}
                onWords={(w) => w.length && setPractice({ words: w, base: conv.practiceSaved, skip: 0 })}
                onSkip={() => setPractice((p) => p && { ...p, skip: p.skip + 1 })} onClose={closePractice} />
            )}
            {spelling && (
              <div role="status" className="flex flex-wrap items-center justify-center gap-x-3 gap-y-2 rounded-3xl bg-black/65 px-5 py-3 backdrop-blur-md">
                <span className="w-full text-center text-sm opacity-75">
                  {spelling.practice ? `Practice: spell ${spelling.practice.toUpperCase()}` : spelling.target ? 'Spell the word' : 'Spelling'}, lower your hand when done
                </span>
                <span aria-label={`Letters so far: ${spelling.text.toUpperCase()}`} className="min-w-[3ch] font-mono text-5xl font-semibold tracking-[0.2em] sm:text-7xl">
                  {spelling.text ? (
                    <>
                      {spelling.text.slice(0, -1).toUpperCase()}
                      <span className="text-teal-300">{spelling.text.slice(-1).toUpperCase()}</span>
                    </>
                  ) : '…'}
                </span>
                <button type="button" onClick={() => c.stopSpelling()} className="rounded-full bg-teal-400 px-4 py-1.5 text-sm font-semibold text-black hover:bg-teal-300">Done</button>
                <button type="button" onClick={() => c.stopSpelling(true)} className="rounded-full bg-white/20 px-4 py-1.5 text-sm hover:bg-white/30">Cancel</button>
              </div>
            )}
            {thinking ? (
              <p role="status" className="flex items-center gap-3 rounded-3xl bg-black/55 px-6 py-3 text-lg backdrop-blur-md sm:text-xl">
                <span className="sr-only">The agent is thinking</span>
                <span aria-hidden="true" className="flex gap-1.5">
                  {[0, 150, 300].map((d) => <span key={d} className="h-3 w-3 animate-bounce rounded-full bg-teal-300" style={{ animationDelay: `${d}ms` }} />)}
                </span>
                <span aria-hidden="true" className="opacity-80">Agent is thinking</span>
              </p>
            ) : (
              lastAgent && (
                <div aria-live="polite" className="max-w-[min(94%,56rem)] rounded-3xl bg-white/95 px-6 py-4 text-center text-ink shadow-2xl sm:px-8 sm:py-5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-stone-500">Agent</p>
                  <p className="text-2xl font-semibold leading-snug sm:text-4xl">{lastAgent.text}</p>
                </div>
              )
            )}
            {!thinking && lastAgentRecent && lastAgent?.fallback_reason && (
              <p role="status" title={lastAgent.fallback_reason} className="max-w-[min(92%,40rem)] truncate rounded-full bg-amber-400/90 px-4 py-1.5 text-sm font-medium text-black">
                The language model did not answer, so this is an offline reply: {lastAgent.fallback_reason}
              </p>
            )}
            {!thinking && !spelling && !!lastAgent?.suggestions?.length && (
              <div role="group" aria-label="Quick replies" className="flex flex-wrap justify-center gap-2">
                {lastAgent.suggestions.map((s) => (
                  <button key={s} type="button" onClick={() => c.sendText(s, 'picked')} className="rounded-full bg-black/55 px-5 py-2 text-base backdrop-blur-md hover:bg-black/75">
                    {s}
                  </button>
                ))}
              </div>
            )}
          </div>

          {typing && (
            <form onSubmit={submit} className="absolute inset-x-0 bottom-24 mx-auto flex w-[min(92%,36rem)] gap-2 sm:bottom-28">
              <input
                autoFocus
                aria-label={typingFix ? 'What did you sign?' : 'Type a message'}
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key !== 'Escape') return
                  setTyping(false)
                  setTypingFix(false)
                }}
                placeholder={typingFix ? `What “${fixWord?.english ?? 'that sign'}” really was…` : 'Type instead of signing…'}
                maxLength={typingFix ? 40 : 500}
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
            <RoundButton label="Type instead" onClick={() => { setTyping((v) => !v); setTypingFix(false) }} pressed={typing && !typingFix}>⌨</RoundButton>
            <RoundButton
              label={conv.canSpell ? (spelling ? 'Done spelling' : 'Fingerspell') : 'Fingerspelling needs its model (scripts/train_fingerspelling.py)'}
              onClick={toggleSpell}
              disabled={!conv.canSpell || state.status !== 'live'}
              pressed={!!spelling}
            >
              <span className="text-sm font-bold">ABC</span>
            </RoundButton>
            <RoundButton label="Done signing" onClick={c.endSentence} disabled={state.status !== 'live'}>↵</RoundButton>
            <RoundButton label="Conversation" onClick={() => setShowChat((v) => !v)} pressed={showChat}>☰</RoundButton>
            <RoundButton label="End call" onClick={endCall} tone="end">
              <svg aria-hidden="true" viewBox="0 0 24 24" className="h-7 w-7 rotate-[135deg] fill-current">
                <path d="M6.6 10.8a15.1 15.1 0 0 0 6.6 6.6l2.2-2.2a1 1 0 0 1 1-.25 11.4 11.4 0 0 0 3.6.57 1 1 0 0 1 1 1V20a1 1 0 0 1-1 1A17 17 0 0 1 3 4a1 1 0 0 1 1-1h3.5a1 1 0 0 1 1 1c0 1.25.2 2.45.57 3.57a1 1 0 0 1-.25 1z" />
              </svg>
            </RoundButton>
          </div>

          {showChat && (
            <aside aria-label="Conversation history" className="absolute bottom-28 left-4 top-20 w-[min(90%,22rem)] overflow-y-auto rounded-2xl bg-black/75 p-4 backdrop-blur-md sm:left-6">
              <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide opacity-80">Conversation</h2>
              <Chat turns={conv.turns} onClear={c.clear} fixing={fixing} onPick={pick} onReading={c.pickReading} />
            </aside>
          )}
        </div>
      )}
    </div>
  )
}
