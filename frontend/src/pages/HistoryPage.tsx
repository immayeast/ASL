import { useCallback, useEffect, useState } from 'react'
import { AgentActivity } from '../components/AgentActivity'
import { Badge, Button, Panel } from '../components/ui'
import { prettyLabel } from '../lib/format'
import { api } from '../services/api'
import type { SessionSummary, TraceEvent } from '../types/api'

export function HistoryPage() {
  const [rows, setRows] = useState<SessionSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState<{ id: string; trace: TraceEvent[] } | null>(null)
  const load = useCallback(() => {
    api.sessions().then(setRows).catch((e) => setError(e.message))
  }, [])
  useEffect(load, [load])

  const remove = async (id: string) => {
    await api.deleteSession(id)
    if (open?.id === id) setOpen(null)
    load()
  }
  const removeAll = async () => {
    if (!window.confirm('Delete all sessions, traces and feedback? This cannot be undone.')) return
    await api.deleteAll()
    setOpen(null)
    load()
  }

  return (
    <div className="space-y-6">
      <Panel title="Session history" id="history-heading" aside={rows?.length ? <Button variant="danger" onClick={removeAll}>Delete all history</Button> : null}>
        {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
        {!rows ? (
          <p className="text-sm text-muted">Loading…</p>
        ) : rows.length === 0 ? (
          <p className="text-sm text-muted">No sessions yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <caption className="sr-only">Previous interpretations</caption>
              <thead className="text-xs uppercase tracking-wide text-muted">
                <tr>
                  <th scope="col" className="py-2 pr-4 font-medium">Date</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Result</th>
                  <th scope="col" className="py-2 pr-4 font-medium">System</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Model</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Feedback</th>
                  <th scope="col" className="py-2 font-medium"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {rows.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2 pr-4 whitespace-nowrap">{new Date(r.created_at).toLocaleString()}</td>
                    <td className="py-2 pr-4">
                      {r.outcome_type === 'accepted' ? <strong>{r.english}</strong> : <span className="text-muted">{r.outcome_type ?? r.status}</span>}
                      {r.is_demo && <span className="ml-2"><Badge tone="demo">demo</Badge></span>}
                    </td>
                    <td className="py-2 pr-4">{r.mode ?? '—'}</td>
                    <td className="py-2 pr-4 font-mono text-xs">{r.model_version ?? '—'}</td>
                    <td className="py-2 pr-4">
                      {r.feedback_verdict ?? '—'}
                      {r.corrected_label ? ` → ${prettyLabel(r.corrected_label)}` : ''}
                    </td>
                    <td className="py-2 text-right whitespace-nowrap">
                      <Button variant="ghost" onClick={async () => setOpen({ id: r.id, trace: await api.trace(r.id) })} aria-label={`View trace for session from ${new Date(r.created_at).toLocaleString()}`}>
                        Trace
                      </Button>
                      <Button variant="ghost" onClick={() => remove(r.id)} aria-label={`Delete session from ${new Date(r.created_at).toLocaleString()}`}>
                        Delete
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      {open && <AgentActivity trace={open.trace} />}
    </div>
  )
}
