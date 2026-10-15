import { useCamera } from '../hooks/useCamera'
import { Button } from './ui'

/** Live camera preview with a 3-second countdown and an automatic stop. */
export function CameraRecorder({ onRecorded, maxSeconds = 4 }: { onRecorded: (blob: Blob, mime: string) => void; maxSeconds?: number }) {
  const { attachVideo, state, error, countdown, elapsed, start, record, finish, stop } = useCamera(maxSeconds)
  const live = state === 'ready' || state === 'countdown' || state === 'recording'
  return (
    <div className="space-y-3">
      <div className="relative aspect-video overflow-hidden rounded-xl bg-stone-900">
        <video ref={attachVideo} muted playsInline aria-label="Live camera preview" className={`h-full w-full object-cover ${live ? '' : 'hidden'}`} style={{ transform: 'scaleX(-1)' }} />
        {!live && (
          <div className="flex h-full items-center justify-center p-6 text-center text-sm text-stone-300">
            {state === 'requesting' ? 'Waiting for camera permission…' : 'The camera is off. It turns on only when you ask, and turns off after recording.'}
          </div>
        )}
        {state === 'countdown' && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/30 text-6xl font-semibold text-white" aria-hidden="true">
            {countdown || 'Go'}
          </div>
        )}
        {state === 'recording' && (
          <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-red-600 px-3 py-1 text-xs font-semibold text-white">
            <span className="h-2 w-2 rounded-full bg-white" aria-hidden="true" /> Recording {elapsed}s / {maxSeconds}s
          </div>
        )}
      </div>
      <p className="sr-only" role="status" aria-live="assertive">
        {state === 'countdown' ? `Recording starts in ${countdown}` : state === 'recording' ? 'Recording' : ''}
      </p>
      {error && (
        <p role="alert" className="text-sm text-red-700">
          {error}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        {!live ? (
          <Button onClick={start} disabled={state === 'requesting'}>
            Turn on camera
          </Button>
        ) : (
          <>
            <Button variant="primary" onClick={() => record(onRecorded)} disabled={state !== 'ready'}>
              Record one sign ({maxSeconds}s)
            </Button>
            {state === 'recording' && <Button onClick={finish}>Stop now</Button>}
            <Button variant="ghost" onClick={stop}>
              Turn off camera
            </Button>
          </>
        )}
      </div>
      <p className="text-xs text-muted">Only video is recorded; the microphone is never used.</p>
    </div>
  )
}
