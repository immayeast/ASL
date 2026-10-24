import { useEffect, useState } from 'react'
import { useSystem } from './hooks/useSystem'
import { AboutPage } from './pages/AboutPage'
import { ConversationPage } from './pages/ConversationPage'
import { EvaluationPage } from './pages/EvaluationPage'
import { HistoryPage } from './pages/HistoryPage'
import { InterpretPage } from './pages/InterpretPage'
import { LivePage } from './pages/LivePage'
import { TeachPage } from './pages/TeachPage'

// Only the conversation is in the menu for now; the other pages still open by address (#/live, #/interpret, ...).
const ROUTES = [
  { path: '/', label: 'Talk', menu: true },
  { path: '/live', label: 'Live captions', menu: false },
  { path: '/interpret', label: 'Interpret a clip', menu: false },
  { path: '/history', label: 'History', menu: false },
  { path: '/evaluation', label: 'Evaluation', menu: false },
  { path: '/teach', label: 'Teach', menu: false },
  { path: '/about', label: 'About & limitations', menu: false },
] as const

function useHashRoute() {
  const get = () => window.location.hash.replace(/^#/, '') || '/'
  const [route, setRoute] = useState(get)
  useEffect(() => {
    const on = () => setRoute(get())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

export default function App() {
  const route = useHashRoute()
  const { system, error, refresh } = useSystem()
  const current = ROUTES.find((r) => r.path === route) ?? ROUTES[0]
  useEffect(() => {
    document.title = `${current.label} · ASL Bridge`
  }, [current])
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:rounded-lg focus:bg-white focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header className="border-b border-line bg-white/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-4">
          <a href="#/" className="flex items-center gap-2 text-lg font-semibold tracking-tight">
            <span aria-hidden="true" className="grid h-7 w-7 place-items-center rounded-lg bg-ink text-sm text-white">
              ⟷
            </span>
            ASL Bridge
          </a>
          <nav aria-label="Main">
            <ul className="flex flex-wrap gap-1 text-sm">
              {ROUTES.filter((r) => r.menu || r.path === current.path).map((r) => (
                <li key={r.path}>
                  <a
                    href={`#${r.path}`}
                    aria-current={current.path === r.path ? 'page' : undefined}
                    className={`rounded-lg px-3 py-1.5 ${current.path === r.path ? 'bg-stone-100 font-medium text-ink' : 'text-muted hover:text-ink'}`}
                  >
                    {r.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-6xl px-5 py-8">
        <h1 className="sr-only">{current.label}</h1>
        {error && (
          <p role="alert" className="mb-6 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
            {error}
          </p>
        )}
        {system?.planner.planner === 'rule' && (
          <p role="status" className="mb-6 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
            No language model is connected, so replies come from built-in rules. Add <code>ANTHROPIC_API_KEY</code>,{' '}
            <code>OPENAI_API_KEY</code> or <code>OPENROUTER_API_KEY</code> to <code>.env</code> and restart the backend.
          </p>
        )}
        {current.path === '/' && <ConversationPage />}
        {current.path === '/interpret' && <InterpretPage system={system} />}
        {current.path === '/live' && <LivePage />}
        {current.path === '/history' && <HistoryPage />}
        {current.path === '/evaluation' && <EvaluationPage />}
        {current.path === '/teach' && <TeachPage system={system} onTrained={refresh} />}
        {current.path === '/about' && <AboutPage system={system} />}
      </main>
      <footer className="mx-auto max-w-6xl px-5 pb-10 text-xs text-muted">
        Research prototype for isolated-sign recognition. Not a substitute for a qualified ASL interpreter.
      </footer>
    </div>
  )
}
