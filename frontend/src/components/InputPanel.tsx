import { useEffect, useId, useMemo, useState } from 'react'
import type { SystemInfo } from '../types/api'
import { CameraRecorder } from './CameraRecorder'
import { Button, Panel } from './ui'

export interface Submission {
  file: Blob
  filename: string
  retainMedia: boolean
  mode: 'agent' | 'baseline'
  demoScenario: string | null
}

const ACCEPT = 'image/jpeg,image/png,image/webp,video/mp4,video/webm,video/quicktime'

export function InputPanel({ system, busy, onSubmit }: { system: SystemInfo | null; busy: boolean; onSubmit: (s: Submission) => void }) {
  const [tab, setTab] = useState<'upload' | 'record'>('upload')
  const [file, setFile] = useState<{ blob: Blob; name: string } | null>(null)
  const [retain, setRetain] = useState(false)
  const [mode, setMode] = useState<'agent' | 'baseline'>('agent')
  const [scenario, setScenario] = useState<string>('')
  const [fileError, setFileError] = useState<string | null>(null)
  const ids = { file: useId(), retain: useId(), mode: useId(), scenario: useId() }

  const preview = useMemo(() => (file ? URL.createObjectURL(file.blob) : null), [file])
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const maxMb = system?.limits.max_upload_mb ?? 30
  const pick = (f: File | undefined) => {
    setFileError(null)
    if (!f) return
    if (!ACCEPT.split(',').includes(f.type)) return setFileError(`"${f.name}" is not a supported type. Use JPEG, PNG, WebP, MP4, WebM or MOV.`)
    if (f.size > maxMb * 1e6) return setFileError(`"${f.name}" is larger than ${maxMb} MB.`)
    setFile({ blob: f, name: f.name })
  }
  const isVideo = file?.blob.type.startsWith('video/')

  return (
    <Panel title="1 · Input" id="input-heading">
      <div role="tablist" aria-label="Input method" className="mb-4 inline-flex rounded-lg bg-stone-100 p-1">
        {(['upload', 'record'] as const).map((t) => (
          <button
            key={t}
            role="tab"
            type="button"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`rounded-md px-3 py-1.5 text-sm font-medium ${tab === t ? 'bg-white text-ink shadow-sm' : 'text-muted hover:text-ink'}`}
          >
            {t === 'upload' ? 'Upload file' : 'Record with camera'}
          </button>
        ))}
      </div>

      {tab === 'upload' ? (
        <div className="space-y-2">
          <label htmlFor={ids.file} className="block text-sm font-medium">
            Image or short video of one sign
          </label>
          <input
            id={ids.file}
            type="file"
            accept={ACCEPT}
            onChange={(e) => pick(e.target.files?.[0])}
            className="block w-full text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-stone-100 file:px-3 file:py-2 file:text-sm file:font-medium hover:file:bg-stone-200"
          />
          <p className="text-xs text-muted">
            Up to {maxMb} MB and {system?.limits.max_video_seconds ?? 8} seconds. Images work only for static signs (see About).
          </p>
        </div>
      ) : (
        <CameraRecorder onRecorded={(blob, mime) => setFile({ blob, name: `recording.${mime.includes('mp4') ? 'mp4' : 'webm'}` })} />
      )}
      {fileError && (
        <p role="alert" className="mt-2 text-sm text-red-700">
          {fileError}
        </p>
      )}

      {preview && (
        <div className="fade-in mt-4 space-y-2">
          <p className="text-sm font-medium">Preview</p>
          {isVideo ? (
            <video src={preview} controls muted playsInline className="max-h-64 w-full rounded-xl bg-stone-900 object-contain" aria-label="Selected video preview" />
          ) : (
            <img src={preview} alt="Selected image preview" className="max-h-64 w-full rounded-xl bg-stone-100 object-contain" />
          )}
          <Button variant="ghost" onClick={() => setFile(null)}>
            Remove and choose another
          </Button>
        </div>
      )}

      <div className="mt-5 space-y-3 border-t border-line pt-4">
        <div className="flex items-start gap-2">
          <input id={ids.retain} type="checkbox" checked={retain} onChange={(e) => setRetain(e.target.checked)} className="mt-1 h-4 w-4" />
          <label htmlFor={ids.retain} className="text-sm">
            Keep my recording after processing <span className="text-muted">(off by default; only landmarks and results are kept otherwise)</span>
          </label>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor={ids.mode} className="text-sm font-medium">
            System
          </label>
          <select id={ids.mode} value={mode} onChange={(e) => setMode(e.target.value as 'agent' | 'baseline')} className="rounded-lg border border-line bg-white px-2 py-1.5 text-sm">
            <option value="agent">Agent (investigates, may ask or abstain)</option>
            <option value="baseline">Baseline (single pass, top-1)</option>
          </select>
        </div>
        {system?.demo_mode && (
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor={ids.scenario} className="text-sm font-medium">
              Demo scenario
            </label>
            <select id={ids.scenario} value={scenario} onChange={(e) => setScenario(e.target.value)} className="rounded-lg border border-line bg-white px-2 py-1.5 text-sm">
              <option value="">None (real recognition)</option>
              {Object.entries(system.demo_scenarios).map(([k, v]) => (
                <option key={k} value={k}>
                  {k.replace(/_/g, ' ')}: {v}
                </option>
              ))}
            </select>
          </div>
        )}
        <Button
          variant="primary"
          className="w-full py-2.5"
          disabled={!file || busy}
          onClick={() => file && onSubmit({ file: file.blob, filename: file.name, retainMedia: retain, mode, demoScenario: scenario || null })}
        >
          {busy ? 'Interpreting…' : 'Interpret'}
        </Button>
      </div>
    </Panel>
  )
}
