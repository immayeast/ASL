import { useCallback, useEffect, useState } from 'react'

/** Browser SpeechSynthesis. Speech is always optional: every result is also shown as text. */
export function useSpeech() {
  const supported = typeof window !== 'undefined' && 'speechSynthesis' in window
  const [speaking, setSpeaking] = useState(false)

  const speak = useCallback(
    (text: string) => {
      if (!supported) return
      window.speechSynthesis.cancel()
      const u = new SpeechSynthesisUtterance(text)
      u.lang = 'en-US'
      u.rate = 0.95
      u.onend = () => setSpeaking(false)
      u.onerror = () => setSpeaking(false)
      setSpeaking(true)
      window.speechSynthesis.speak(u)
    },
    [supported],
  )

  /** Speak after anything already queued (live captions arrive one sign at a time). */
  const enqueue = useCallback(
    (text: string) => {
      if (!supported) return
      const u = new SpeechSynthesisUtterance(text)
      u.lang = 'en-US'
      u.rate = 1.05
      u.onend = () => setSpeaking(window.speechSynthesis.pending || window.speechSynthesis.speaking)
      u.onerror = u.onend
      setSpeaking(true)
      window.speechSynthesis.speak(u)
    },
    [supported],
  )

  const cancel = useCallback(() => {
    if (supported) window.speechSynthesis?.cancel()
    setSpeaking(false)
  }, [supported])

  useEffect(() => cancel, [cancel])
  return { supported, speaking, speak, enqueue, cancel }
}
