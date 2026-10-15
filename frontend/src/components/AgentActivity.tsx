import type { TraceEvent } from '../types/api'
import { Panel } from './ui'

const KIND_STYLE: Record<string, string> = {
  phase: 'bg-stone-400',
  observation: 'bg-sky-500',
  decision: 'bg-accent',
  tool_call: 'bg-stone-300',
  tool_result: 'bg-emerald-500',
  error: 'bg-red-500',
  policy: 'bg-amber-500',
  state_change: 'bg-violet-500',
  final: 'bg-ink',
}

const KIND_LABEL: Record<string, string> = {
  phase: 'Stage',
  observation: 'Observed',
  decision: 'Decided',
  tool_call: 'Tool',
  tool_result: 'Result',
  error: 'Failed',
  policy: 'Policy',
  state_change: 'Saved',
  final: 'Final',
}

function Detail({ ev }: { ev: TraceEvent }) {
  const data: Record<string, unknown> = {}
  if (ev.args && Object.keys(ev.args).length) data.arguments = ev.args
  if (ev.result) data.result = ev.result
  if (ev.state_changes) data.state_changes = ev.state_changes
  if (!Object.keys(data).length) return null
  return (
    <details className="mt-1">
      <summary className="cursor-pointer text-xs text-muted hover:text-ink">Details</summary>
      <pre className="mt-1 max-h-64 overflow-auto rounded-lg bg-stone-50 p-2 text-[11px] leading-relaxed text-stone-700">{JSON.stringify(data, null, 2)}</pre>
    </details>
  )
}

/** Renders the agent's real, persisted execution trace (no simulated messages). */
export function AgentActivity({ trace, session, compact = false }: { trace: TraceEvent[]; session?: { budget?: { iterations_used: number; max_iterations: number; recognition_runs_used: number; max_recognition_runs: number } | null; planner?: string | null } | null; compact?: boolean }) {
  const visible = compact ? trace.filter((e) => e.kind !== 'tool_call') : trace
  return (
    <Panel
      title="3 · Agent activity"
      id="activity-heading"
      aside={session?.budget ? (
        <span className="text-xs text-muted">
          decisions {session.budget.iterations_used}/{session.budget.max_iterations} · recognitions {session.budget.recognition_runs_used}/
          {session.budget.max_recognition_runs}
          {session.planner ? ` · planner ${session.planner}` : ''}
        </span>
      ) : null}
    >
      {visible.length === 0 ? (
        <p className="text-sm text-muted">Each step the agent takes will appear here: what it observed, what it decided, which tool ran, and what changed.</p>
      ) : (
        <ol className="space-y-3" aria-label="Agent execution trace">
          {visible.map((ev) => (
            <li key={ev.seq} className="fade-in flex gap-3">
              <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${KIND_STYLE[ev.kind] ?? 'bg-stone-300'}`} aria-hidden="true" />
              <div className="min-w-0 flex-1">
                <p className="text-sm">
                  <span className="mr-2 text-xs font-medium uppercase tracking-wide text-muted">
                    {ev.iteration ? `#${ev.iteration} ` : ''}
                    {KIND_LABEL[ev.kind] ?? ev.kind}
                  </span>
                  <span className={ev.kind === 'decision' ? 'font-semibold' : ''}>{ev.title}</span>
                  {ev.duration_ms != null && <span className="ml-2 text-xs text-muted">{Math.round(ev.duration_ms)} ms</span>}
                </p>
                {ev.justification && ev.kind === 'decision' && <p className="text-sm text-muted">Why: {ev.justification}</p>}
                {ev.kind === 'decision' && typeof ev.result?.fallback_reason === 'string' && (
                  <p className="text-xs text-amber-800">{ev.result.fallback_reason}</p>
                )}
                <Detail ev={ev} />
              </div>
            </li>
          ))}
        </ol>
      )}
    </Panel>
  )
}
