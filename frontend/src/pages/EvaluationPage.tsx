import { useEffect, useState } from 'react'
import { Badge, Panel } from '../components/ui'
import { pct } from '../lib/format'
import { api } from '../services/api'
import type { EvaluationSummary, ModeUsage } from '../types/api'

const LIVE_ROWS: [keyof ModeUsage, string, 'pct' | 'num'][] = [
  ['sessions', 'Sessions', 'num'],
  ['completion_rate', 'Completion rate (accepted)', 'pct'],
  ['clarification_rate', 'Clarification rate', 'pct'],
  ['abstention_rate', 'Abstention rate', 'pct'],
  ['avg_tool_calls', 'Average tool calls', 'num'],
  ['avg_recognition_runs', 'Average recognition runs', 'num'],
  ['avg_latency_ms', 'Average latency (ms)', 'num'],
  ['feedback_on_accepted', 'Rated accepted results', 'num'],
  ['accepted_accuracy', 'Accuracy on rated accepted results', 'pct'],
]

const OFFLINE_ROWS: [string, string, 'pct' | 'num'][] = [
  ['top1_accuracy', 'Top-1 recognition accuracy', 'pct'],
  ['top3_accuracy', 'Top-3 recognition accuracy', 'pct'],
  ['coverage_accepted', 'Accepted (coverage)', 'pct'],
  ['accuracy_on_accepted', 'Accuracy on accepted', 'pct'],
  ['incorrect_accept_rate', 'Incorrect accepted interpretations', 'pct'],
  ['incorrect_high_confidence_rate', 'Incorrect high-confidence interpretations', 'pct'],
  ['clarification_rate', 'Clarification rate', 'pct'],
  ['abstention_rate', 'Abstention rate', 'pct'],
  ['correct_decline_rate_on_unsupported_or_no_hands', 'Correctly declined (unsupported / no hands)', 'pct'],
  ['correct_after_simulated_clarification', 'Correct after simulated clarification', 'pct'],
  ['avg_tool_calls', 'Average tool calls', 'num'],
  ['avg_recognition_runs', 'Average recognition runs (cost)', 'num'],
  ['avg_latency_ms', 'Average latency (ms)', 'num'],
]

const fmt = (v: number | null | undefined, k: 'pct' | 'num') => (v === null || v === undefined ? '—' : k === 'pct' ? pct(v) : String(v))

export function EvaluationPage() {
  const [data, setData] = useState<EvaluationSummary | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    api.evaluation().then(setData).catch((e) => setError(e.message))
  }, [])
  if (error) return <p role="alert" className="text-sm text-red-700">{error}</p>
  if (!data) return <p className="text-sm text-muted">Loading…</p>
  const live = data.live_usage
  const hasLive = live.agent.sessions + live.baseline.sessions > 0
  return (
    <div className="space-y-6">
      <Panel title="Your sessions" id="live-heading">
        <p className="mb-3 text-sm text-muted">{data.live_usage_note}</p>
        {!hasLive ? (
          <p className="text-sm">No completed non-demo sessions yet, so there is nothing to report.</p>
        ) : (
          <MetricTable cols={['Agent', 'Baseline']} rows={LIVE_ROWS.map(([k, label, f]) => [label, fmt(live.agent[k] as number, f), fmt(live.baseline[k] as number, f)])} />
        )}
      </Panel>
      {data.offline_evaluations.length === 0 ? (
        <Panel title="Offline evaluation" id="offline-heading">
          <p className="text-sm">
            No evaluation runs stored yet. Run <code className="rounded bg-stone-100 px-1">python evaluation/agent_eval.py</code> to compare the agent with the single-pass baseline.
          </p>
        </Panel>
      ) : (
        data.offline_evaluations.map((ev) => {
          const sys = ev.report.results.systems
          const p = ev.report.results.paired
          const fi = ev.report.results.fault_injection
          return (
            <Panel key={ev.id} title={`Offline evaluation · ${ev.dataset}`} id={`ev-${ev.id}`} aside={<Badge tone={ev.synthetic ? 'warn' : 'good'}>{ev.synthetic ? 'Synthetic benchmark' : 'Real held-out data'}</Badge>}>
              <p className="mb-3 text-sm text-muted">{ev.report.disclaimer.replace(/\*\*/g, '')}</p>
              <p className="mb-3 text-xs text-muted">
                {new Date(ev.created_at).toLocaleString()} · planner {ev.report.planner} · model {ev.report.model_version} {ev.report.split ? `· ${ev.report.split}` : ''}
              </p>
              <MetricTable cols={['Agent', 'Baseline (single pass)']} rows={OFFLINE_ROWS.map(([k, label, f]) => [label, fmt(sys.agent?.[k], f), fmt(sys.baseline_single_pass?.[k], f)])} />
              <ul className="mt-4 space-y-1 text-sm">
                <li>Agent avoided or fixed a wrong baseline answer: <strong>{p.agent_improved}</strong> of {p.n}</li>
                <li>Agent lost a correct baseline answer (asked, abstained or changed it): <strong>{p.agent_regressed}</strong> of {p.n}</li>
                <li>Both correct, but the agent spent extra decisions: <strong>{p.correct_but_extra_decisions}</strong></li>
                {fi && <li>Recovery after an injected tool failure: <strong>{pct(fi.fault_recovery_rate)}</strong> of {fi.fault_cases} runs</li>}
              </ul>
            </Panel>
          )
        })
      )}
    </div>
  )
}

function MetricTable({ cols, rows }: { cols: string[]; rows: string[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="text-xs uppercase tracking-wide text-muted">
          <tr>
            <th scope="col" className="py-2 pr-4 font-medium">Metric</th>
            {cols.map((c) => (
              <th key={c} scope="col" className="py-2 pr-4 font-medium">{c}</th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {rows.map(([label, ...vals]) => (
            <tr key={label}>
              <th scope="row" className="py-2 pr-4 font-normal">{label}</th>
              {vals.map((v, i) => (
                <td key={i} className="py-2 pr-4 tabular-nums">{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
