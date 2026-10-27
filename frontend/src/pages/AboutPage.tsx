import { Panel } from '../components/ui'
import { prettyLabel } from '../lib/format'
import type { SystemInfo } from '../types/api'

export function AboutPage({ system }: { system: SystemInfo | null }) {
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Panel title="About ASL Conversation Agent" id="about-heading">
        <div className="space-y-3 text-sm leading-relaxed">
          <p>
            ASL Conversation Agent is a university prototype of an <strong>agentic</strong> interpreter. A local computer-vision pipeline (MediaPipe hand and pose landmarks) feeds a sign recognizer, and
            an agent decides, within a small budget, whether to accept a result, gather more evidence, ask the signer, or abstain. Every step is shown in the Agent activity panel.
          </p>
          <p>
            <strong>American Sign Language is a complete natural language</strong> with its own grammar, use of space, facial expressions and other non-manual signals. This prototype
            recognizes <em>isolated signs</em> from a small vocabulary. It does not translate ASL sentences, and a single English word is not a translation of a conversation.
          </p>
          <p>
            It is <strong>not a certified interpreter</strong> and must not be relied on for emergency, medical, legal, educational or other high-stakes communication. Use a qualified
            human ASL interpreter for those situations.
          </p>
        </div>
      </Panel>
      <Panel title="Supported signs" id="vocab-heading">
        <ul className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-3">
          {system?.vocabulary.map((v) => (
            <li key={v.label} className="rounded-lg bg-stone-50 px-3 py-2">
              <span className="font-medium">{v.english}</span>
              <span className="block text-xs text-muted">{prettyLabel(v.label)}{v.static ? ' · works from a photo' : ' · needs video'}</span>
            </li>
          ))}
        </ul>
        <p className="mt-3 text-xs text-muted">Signs outside this list cannot be recognized; the agent should abstain or ask instead of guessing.</p>
      </Panel>
      <Panel title="Recognizers on this server" id="rec-heading">
        <ul className="space-y-2 text-sm">
          {system && Object.entries(system.recognizers).map(([k, r]) => (
            <li key={k}>
              <strong>{k.replace(/_/g, ' ')}</strong>: {r.available ? `available (${r.model_version})` : `unavailable: ${r.reason}`}
            </li>
          ))}
        </ul>
        <p className="mt-3 text-sm text-muted">
          The pretrained MediaPipe gesture model only maps its “I love you” category to an ASL sign; its other gestures are not ASL. Demo mode, when enabled, returns scripted fixtures and
          is always labelled as such.
        </p>
      </Panel>
      <Panel title="Privacy and data" id="privacy-heading">
        <ul className="list-disc space-y-2 pl-5 text-sm">
          <li>Video processing runs on this server. Raw uploads are deleted right after processing unless you tick “Keep my recording”.</li>
          <li>
            Agent planner: <strong>{system?.planner.planner ?? '…'}</strong>
            {system?.planner.provider ? ` (${system.planner.provider}, ${system.planner.model}). Sent to the provider: ${system.planner.data_sent}.` : '. Nothing leaves this server.'}
          </li>
          <li>Feedback is stored without names or account identifiers and is never used to retrain automatically.</li>
          <li>The app never infers disability, identity or other personal attributes from appearance.</li>
          <li>You can delete any session, all history, and all training samples at any time.</li>
        </ul>
      </Panel>
    </div>
  )
}
