export function pct(x: number | null | undefined) {
  return x === null || x === undefined ? '—' : `${Math.round(x * 100)}%`
}

export function prettyLabel(label: string) {
  return label.replace(/_/g, ' ')
}
