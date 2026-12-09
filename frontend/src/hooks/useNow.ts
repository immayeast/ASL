import { useEffect, useState } from 'react'

/** A clock that ticks while ``active``, for fading captions and the call timer. */
export function useNow(active: boolean, everyMs = 500) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const id = window.setInterval(() => setNow(Date.now()), everyMs)
    return () => window.clearInterval(id)
  }, [active, everyMs])
  return now
}
