import type { ButtonHTMLAttributes, ReactNode } from 'react'

export function Panel({ title, children, id, aside }: { title: string; children: ReactNode; id?: string; aside?: ReactNode }) {
  return (
    <section aria-labelledby={id} className="rounded-2xl border border-line bg-white p-5 shadow-[0_1px_2px_rgba(0,0,0,0.03)] sm:p-6">
      <div className="mb-4 flex items-baseline justify-between gap-3">
        <h2 id={id} className="text-sm font-semibold uppercase tracking-wide text-muted">
          {title}
        </h2>
        {aside}
      </div>
      {children}
    </section>
  )
}

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'
const styles: Record<Variant, string> = {
  primary: 'bg-ink text-white hover:bg-stone-700 disabled:bg-stone-300',
  secondary: 'border border-line bg-white text-ink hover:bg-stone-50 disabled:text-stone-400',
  ghost: 'text-muted hover:text-ink hover:bg-stone-100',
  danger: 'border border-red-200 bg-white text-red-700 hover:bg-red-50',
}

export function Button({ variant = 'secondary', className = '', ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      type="button"
      {...props}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed ${styles[variant]} ${className}`}
    />
  )
}

export function Badge({ tone = 'neutral', children }: { tone?: 'neutral' | 'good' | 'warn' | 'bad' | 'demo'; children: ReactNode }) {
  const t = {
    neutral: 'bg-stone-100 text-stone-700',
    good: 'bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200',
    warn: 'bg-amber-50 text-amber-900 ring-1 ring-amber-200',
    bad: 'bg-red-50 text-red-800 ring-1 ring-red-200',
    demo: 'bg-violet-50 text-violet-800 ring-1 ring-violet-200',
  }[tone]
  return <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${t}`}>{children}</span>
}

export function DemoBanner() {
  return (
    <div role="note" className="rounded-lg border border-violet-200 bg-violet-50 px-3 py-2 text-sm text-violet-900">
      <strong>Demo mode.</strong> These candidates are scripted fixtures used to demonstrate the agent. They are not sign recognition.
    </div>
  )
}
