/** Where the API lives. Empty (the default) means this page's own server; a static host such as Netlify sets
 * VITE_API_BASE at build time to the backend's address, e.g. https://example.trycloudflare.com */
export const API_BASE = ((import.meta.env.VITE_API_BASE as string | undefined) ?? '').replace(/\/$/, '')

export const apiUrl = (path: string) => `${API_BASE}${path}`

export function wsUrl(path: string) {
  const base = API_BASE ? new URL(API_BASE) : window.location
  const proto = base.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${base.host}${path}`
}
