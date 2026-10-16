export function pct(x: number | null | undefined) {
  return x === null || x === undefined ? '—' : `${Math.round(x * 100)}%`
}

export function prettyLabel(label: string) {
  return label.replace(/_/g, ' ')
}

/** Call length as m:ss. */
export function elapsed(startedAt: number | null, now: number) {
  const s = startedAt === null ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}
