import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { SystemInfo } from '../types/api'

export function useSystem() {
  const [system, setSystem] = useState<SystemInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [version, setVersion] = useState(0)
  useEffect(() => {
    let alive = true
    api
      .system()
      .then((s) => alive && (setSystem(s), setError(null)))
      .catch((e) => alive && setError(e.message))
    return () => {
      alive = false
    }
  }, [version])
  return { system, error, refresh: () => setVersion((v) => v + 1) }
}
