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

  const cancel = useCallback(() => {
    if (supported) window.speechSynthesis?.cancel()
    setSpeaking(false)
  }, [supported])

  useEffect(() => cancel, [cancel])
  return { supported, speaking, speak, cancel }
}
