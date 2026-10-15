import { AgentActivity } from '../components/AgentActivity'
import { InputPanel } from '../components/InputPanel'
import { InterpretationPanel } from '../components/InterpretationPanel'
import { useInterpretation } from '../hooks/useInterpretation'
import type { SystemInfo } from '../types/api'

export function InterpretPage({ system }: { system: SystemInfo | null }) {
  const it = useInterpretation()
  const rerecord = it.session?.status === 'created' && it.session.outcome?.type === 'abstained' && it.session.outcome.code === 'rerecord_requested'
  const noModel = system && !Object.values(system.recognizers).some((r) => r.available && r.model_version && r.model_version !== 'mediapipe-gesture-float16' && r.model_version !== 'demo-fixtures')
  return (
    <div className="space-y-6">
      {noModel && (
        <div role="note" className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <strong>No trained sign classifier yet.</strong> Only the pretrained “I love you” handshape can be recognized. Add samples on the{' '}
          <a href="#/teach" className="underline">
            Teach
          </a>{' '}
          page (or train from a dataset) to recognize the full vocabulary{system?.demo_mode ? ', or pick a demo scenario.' : '.'}
        </div>
      )}
      <div className="grid gap-6 lg:grid-cols-2">
        <InputPanel
          system={system}
          busy={it.busy}
          onSubmit={(s) => it.submit({ ...s, reuseSession: rerecord })}
        />
        <InterpretationPanel
          session={it.session}
          busy={it.busy}
          error={it.error}
          vocabulary={system?.vocabulary ?? []}
          onClarify={it.clarify}
          onFeedback={it.sendFeedback}
          onDelete={it.deleteSession}
        />
      </div>
      <AgentActivity trace={it.trace} session={it.session} compact />
    </div>
  )
}
