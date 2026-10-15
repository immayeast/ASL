import { useCallback, useEffect, useId, useState } from 'react'
import { CameraRecorder } from '../components/CameraRecorder'
import { Badge, Button, Panel } from '../components/ui'
import { prettyLabel } from '../lib/format'
import { api } from '../services/api'
import type { SystemInfo } from '../types/api'

/** Record labelled examples (landmark features only) and train the local classifier. */
export function TeachPage({ system, onTrained }: { system: SystemInfo | null; onTrained: () => void }) {
  const [label, setLabel] = useState('HELLO')
  const [signer, setSigner] = useState('signer-1')
  const [consent, setConsent] = useState(false)
  const [counts, setCounts] = useState<{ label: string; kind: string; n: number; signers: number }[]>([])
  const [msg, setMsg] = useState<{ tone: 'good' | 'bad'; text: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const [report, setReport] = useState<string | null>(null)
  const ids = { label: useId(), signer: useId(), consent: useId(), file: useId() }
  const sign = system?.vocabulary.find((v) => v.label === label)

  const load = useCallback(() => {
    api.trainingCounts().then((r) => setCounts(r.counts)).catch(() => undefined)
  }, [])
  useEffect(load, [load])

  const add = async (blob: Blob, name: string) => {
    if (!consent) return setMsg({ tone: 'bad', text: 'Please confirm consent before adding a sample.' })
    setBusy(true)
    setMsg(null)
    try {
      const r = await api.addSample(blob, name, label, signer, true)
      setMsg({ tone: 'good', text: `Added ${prettyLabel(r.label)} (${r.kind}, hands found in ${r.detected_frames} frames). The video itself was discarded.` })
      load()
    } catch (e) {
      setMsg({ tone: 'bad', text: (e as Error).message })
    } finally {
      setBusy(false)
    }
  }

  const train = async () => {
    setBusy(true)
    setMsg(null)
    try {
      const r = await api.train()
      setReport(JSON.stringify(r.report, null, 2))
      setMsg({ tone: 'good', text: `Trained ${r.model_version}. It is used for new interpretations immediately.` })
      onTrained()
    } catch (e) {
      setMsg({ tone: 'bad', text: (e as Error).message })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Panel title="Teach a sign" id="teach-heading">
        <div className="space-y-4">
          <p className="text-sm text-muted">
            Record several examples of each sign (at least 4 per sign, 2+ signs). Only normalized hand and body landmarks are stored, never the video. Use different signers so the
            evaluation can hold out a signer it has never seen.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <label htmlFor={ids.label} className="text-sm font-medium">Sign</label>
            <select id={ids.label} value={label} onChange={(e) => setLabel(e.target.value)} className="rounded-lg border border-line bg-white px-2 py-1.5 text-sm">
              {system?.vocabulary.map((v) => (
                <option key={v.label} value={v.label}>{v.english}{v.static ? ' (static)' : ''}</option>
              ))}
            </select>
            <label htmlFor={ids.signer} className="text-sm font-medium">Signer pseudonym</label>
            <input id={ids.signer} value={signer} maxLength={32} onChange={(e) => setSigner(e.target.value)} className="w-32 rounded-lg border border-line px-2 py-1.5 text-sm" />
          </div>
          {sign && <p className="rounded-lg bg-stone-50 p-3 text-sm"><strong>Reminder:</strong> {sign.hint}</p>}
          <div className="flex items-start gap-2">
            <input id={ids.consent} type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-1 h-4 w-4" />
            <label htmlFor={ids.consent} className="text-sm">I am the signer (or have their permission) and agree to store landmark features of this sample for training. Samples can be deleted below.</label>
          </div>
          <CameraRecorder onRecorded={(b, m) => add(b, `sample.${m.includes('mp4') ? 'mp4' : 'webm'}`)} />
          <div>
            <label htmlFor={ids.file} className="text-sm font-medium">Or upload a clip or image</label>
            <input id={ids.file} type="file" accept="video/mp4,video/webm,video/quicktime,image/jpeg,image/png" disabled={busy}
              onChange={(e) => e.target.files?.[0] && add(e.target.files[0], e.target.files[0].name)} className="mt-1 block w-full text-sm" />
          </div>
          {msg && <p role={msg.tone === 'bad' ? 'alert' : 'status'} className={`text-sm ${msg.tone === 'bad' ? 'text-red-700' : 'text-emerald-800'}`}>{msg.text}</p>}
        </div>
      </Panel>
      <Panel title="Training data" id="data-heading" aside={<Button variant="primary" onClick={train} disabled={busy || !counts.length}>Train classifier</Button>}>
        {counts.length === 0 ? (
          <p className="text-sm text-muted">No samples yet.</p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead className="text-xs uppercase tracking-wide text-muted">
              <tr><th scope="col" className="py-2">Sign</th><th scope="col">Type</th><th scope="col">Samples</th><th scope="col">Signers</th><th scope="col"><span className="sr-only">Actions</span></th></tr>
            </thead>
            <tbody className="divide-y divide-line">
              {counts.map((c) => (
                <tr key={c.label + c.kind}>
                  <td className="py-2">{prettyLabel(c.label)}</td>
                  <td>{c.kind}</td>
                  <td>{c.n} {c.n < 4 && <Badge tone="warn">need 4+</Badge>}</td>
                  <td>{c.signers}</td>
                  <td className="text-right"><Button variant="ghost" onClick={async () => { await api.deleteSamples(c.label); load() }} aria-label={`Delete samples for ${prettyLabel(c.label)}`}>Delete</Button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {report && (
          <details className="mt-4" open>
            <summary className="cursor-pointer text-sm font-medium">Training report (held-out evaluation)</summary>
            <pre className="mt-2 max-h-80 overflow-auto rounded-lg bg-stone-50 p-3 text-xs">{report}</pre>
          </details>
        )}
      </Panel>
    </div>
  )
}
