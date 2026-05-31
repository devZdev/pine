import { useState, useEffect, useRef, useCallback } from 'react'
import { api } from './api'
import type {
  SystemStatus,
  Job,
  Artifacts,
  RegimeResult,
  BacktestResults,
  FileInfo,
} from './types'

type Tab = 'overview' | 'pipeline' | 'backtest' | 'regime' | 'artifacts'

// ── Helpers ───────────────────────────────────────────────────────────────────

function timeAgo(iso: string | null): string {
  if (!iso) return '—'
  const secs = (Date.now() - new Date(iso).getTime()) / 1000
  if (secs < 5) return 'just now'
  if (secs < 60) return `${Math.floor(secs)}s ago`
  if (secs < 3600) return `${Math.floor(secs / 60)}m ago`
  if (secs < 86400) return `${Math.floor(secs / 3600)}h ago`
  return `${Math.floor(secs / 86400)}d ago`
}

function fmtBytes(mb: number): string {
  if (mb < 0.1) return `${(mb * 1024).toFixed(0)} KB`
  if (mb < 1024) return `${mb.toFixed(1)} MB`
  return `${(mb / 1024).toFixed(2)} GB`
}

// ── Primitives ────────────────────────────────────────────────────────────────

type DotStatus = 'online' | 'offline' | 'running' | 'idle' | 'success' | 'failed' | 'cloud'

function Dot({ s }: { s: DotStatus }) {
  const cls: Record<DotStatus, string> = {
    online: 'bg-green-500',
    offline: 'bg-red-500',
    running: 'bg-yellow-400 animate-pulse',
    idle: 'bg-slate-600',
    success: 'bg-green-500',
    failed: 'bg-red-500',
    cloud: 'bg-blue-400',
  }
  return <span className={`inline-block w-2 h-2 rounded-full shrink-0 ${cls[s]}`} />
}

function Badge({ s, label }: { s: DotStatus; label?: string }) {
  const styles: Record<DotStatus, string> = {
    online: 'bg-green-900/40 text-green-300 border-green-800',
    offline: 'bg-red-900/40 text-red-300 border-red-800',
    running: 'bg-yellow-900/40 text-yellow-300 border-yellow-800',
    idle: 'bg-slate-800/60 text-slate-400 border-slate-700',
    success: 'bg-green-900/40 text-green-300 border-green-800',
    failed: 'bg-red-900/40 text-red-300 border-red-800',
    cloud: 'bg-blue-900/40 text-blue-300 border-blue-800',
  }
  const text = label ?? s.charAt(0).toUpperCase() + s.slice(1)
  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-2 py-0.5 rounded border ${styles[s]}`}>
      <Dot s={s} />
      {text}
    </span>
  )
}

function Card({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`bg-pine-900 border border-pine-700 rounded-xl p-5 ${className}`}>
      {children}
    </div>
  )
}

type BtnVariant = 'primary' | 'secondary' | 'danger' | 'ghost'

function Btn({
  children, onClick, variant = 'primary', disabled = false, sm = false,
}: {
  children: React.ReactNode
  onClick?: (e?: React.MouseEvent) => void
  variant?: BtnVariant
  disabled?: boolean
  sm?: boolean
}) {
  const base = 'inline-flex items-center justify-center font-medium rounded-lg transition-colors disabled:opacity-40 disabled:cursor-not-allowed '
  const sz = sm ? 'px-2.5 py-1 text-xs' : 'px-4 py-2 text-sm'
  const v: Record<BtnVariant, string> = {
    primary: 'bg-green-700 hover:bg-green-600 text-white',
    secondary: 'bg-pine-700 hover:bg-pine-600 text-slate-200 border border-pine-600',
    danger: 'bg-red-900/50 hover:bg-red-800/60 text-red-300 border border-red-800',
    ghost: 'hover:bg-pine-800 text-slate-400 hover:text-slate-200',
  }
  return (
    <button className={`${base}${sz} ${v[variant]}`} onClick={onClick} disabled={disabled}>
      {children}
    </button>
  )
}

// ── LogViewer ─────────────────────────────────────────────────────────────────

function LogViewer({ jobId }: { jobId: string }) {
  const [lines, setLines] = useState<string[]>([])
  const [done, setDone] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setLines([])
    setDone(false)
    const es = new EventSource(`/api/jobs/${jobId}/logs`)
    es.onmessage = (e) => {
      const data = JSON.parse(e.data) as { line?: string; done?: boolean }
      if (data.done) { setDone(true); es.close(); return }
      if (typeof data.line === 'string') {
        setLines((prev) => {
          const next = [...prev, data.line!]
          return next.length > 600 ? next.slice(-600) : next
        })
      }
    }
    es.onerror = () => { setDone(true); es.close() }
    return () => es.close()
  }, [jobId])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [lines])

  return (
    <div className="bg-black/70 rounded-lg border border-pine-700 font-mono text-xs p-3 h-56 overflow-y-auto">
      {lines.length === 0 && !done && (
        <span className="text-slate-600 italic">Waiting for output…</span>
      )}
      {lines.map((l, i) => (
        <div key={i} className="text-green-400 leading-5 whitespace-pre-wrap break-all">
          {l || ' '}
        </div>
      ))}
      {done && lines.length > 0 && (
        <div className="text-slate-600 mt-2 italic">── process finished ──</div>
      )}
      <div ref={endRef} />
    </div>
  )
}

// ── JobRow ────────────────────────────────────────────────────────────────────

function JobRow({ job, onCancel, defaultOpen = false }: {
  job: Job
  onCancel: () => void
  defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(defaultOpen || job.status === 'running')
  const dotStatus: DotStatus =
    job.status === 'running' ? 'running'
    : job.status === 'success' ? 'success'
    : job.status === 'failed' ? 'failed'
    : 'idle'

  return (
    <div className="border border-pine-700 rounded-lg overflow-hidden">
      <div
        className="flex items-center justify-between px-4 py-2.5 bg-pine-800/40 cursor-pointer hover:bg-pine-800/70 transition-colors"
        onClick={() => setOpen((o) => !o)}
      >
        <div className="flex items-center gap-3 min-w-0">
          <Badge s={dotStatus} />
          <code className="text-slate-500 text-xs shrink-0">{job.job_id}</code>
          <span className="text-slate-300 text-sm capitalize shrink-0">{job.job_type}</span>
          <span className="text-slate-500 text-xs font-mono truncate">{job.cmd_preview}</span>
        </div>
        <div className="flex items-center gap-2 shrink-0 ml-3">
          <span className="text-slate-500 text-xs">{timeAgo(job.started_at)}</span>
          {job.status === 'running' && (
            <Btn
              variant="danger" sm
              onClick={(e) => { e?.stopPropagation(); onCancel() }}
            >
              Cancel
            </Btn>
          )}
          <span className="text-slate-600 text-xs w-3 text-center">{open ? '▲' : '▼'}</span>
        </div>
      </div>
      {open && (
        <div className="p-3 border-t border-pine-800">
          <LogViewer jobId={job.job_id} />
        </div>
      )}
    </div>
  )
}

// ── Overview Tab ──────────────────────────────────────────────────────────────

function OverviewTab({ status, jobs, artifacts, onRunPipeline, onRunBacktest, onRefreshRegime }: {
  status: SystemStatus | null
  jobs: Job[]
  artifacts: Artifacts | null
  onRunPipeline: () => void
  onRunBacktest: () => void
  onRefreshRegime: () => void
}) {
  const activeJobs = jobs.filter((j) => j.status === 'running')
  const pipelineRunning = activeJobs.some((j) => j.job_type === 'pipeline')
  const backtestRunning = activeJobs.some((j) => j.job_type === 'backtest')
  const parquetMb = artifacts?.parquet.reduce((s, f) => s + f.size_mb, 0) ?? 0

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">

        {/* Phase 1 */}
        <Card>
          <div className="flex items-start justify-between mb-3">
            <div>
              <p className="text-xs text-slate-500 font-medium uppercase tracking-wider mb-0.5">Phase 1</p>
              <h3 className="text-slate-100 font-semibold text-base">Data Pipeline</h3>
            </div>
            <Badge s={pipelineRunning ? 'running' : 'idle'} />
          </div>
          <p className="text-slate-400 text-sm leading-relaxed mb-4">
            Fetches OHLCV from Coinbase (BTC) and Alpaca (TSLA) with async rate-limiting
            and crash-recovery checkpoints. Computes ATR-14, SMA-200, Bollinger Bands,
            and Hurst DFA. Outputs Snappy-compressed Parquet.
          </p>
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-500">
              {artifacts?.parquet.length ?? 0} parquet files · {fmtBytes(parquetMb)}
            </span>
            <Btn variant="primary" onClick={onRunPipeline} disabled={pipelineRunning}>
              ▶ Run Pipeline
            </Btn>
          </div>
        </Card>

        {/* Phase 2 */}
        <Card>
          <div className="flex items-start justify-between mb-3">
            <div>
              <p className="text-xs text-slate-500 font-medium uppercase tracking-wider mb-0.5">Phase 2</p>
              <h3 className="text-slate-100 font-semibold text-base">Regime Classifier</h3>
            </div>
            <Badge s={status?.regime_api.online ? 'online' : 'offline'} />
          </div>
          <p className="text-slate-400 text-sm leading-relaxed mb-4">
            Loads Parquet into memory at startup. Runs Amazon Chronos-T5 (zero-shot
            probabilistic forecasting) and fuses with Hurst exponent to classify market
            regime as TRENDING or MEAN_REVERTING with a confidence score.
          </p>
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-500">
              {status?.regime_api.symbols.length
                ? `Symbols: ${status.regime_api.symbols.join(', ')}`
                : 'No symbols loaded'}
            </span>
            <Btn
              variant="secondary"
              onClick={onRefreshRegime}
              disabled={!status?.regime_api.online}
            >
              ↻ Refresh Data
            </Btn>
          </div>
        </Card>

        {/* Phase 3 */}
        <Card>
          <div className="flex items-start justify-between mb-3">
            <div>
              <p className="text-xs text-slate-500 font-medium uppercase tracking-wider mb-0.5">Phase 3</p>
              <h3 className="text-slate-100 font-semibold text-base">Walk-Forward Backtest</h3>
            </div>
            <Badge s={backtestRunning ? 'running' : 'idle'} />
          </div>
          <p className="text-slate-400 text-sm leading-relaxed mb-4">
            Optimizes BB %B entry and Hurst threshold across 4 rolling folds (2020–2023).
            Simulates CSP trades with Black-Scholes pricing, 0.20-delta put strikes,
            and half-Kelly position sizing. Outputs Calmar, Sharpe, Sortino, Max Drawdown.
          </p>
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-500">
              {artifacts?.csv.length ? `${artifacts.csv.length} result files` : 'No results yet'}
            </span>
            <Btn variant="primary" onClick={onRunBacktest} disabled={backtestRunning}>
              ▶ Run Backtest
            </Btn>
          </div>
        </Card>

        {/* Phase 4 */}
        <Card>
          <div className="flex items-start justify-between mb-3">
            <div>
              <p className="text-xs text-slate-500 font-medium uppercase tracking-wider mb-0.5">Phase 4</p>
              <h3 className="text-slate-100 font-semibold text-base">TradingView Execution</h3>
            </div>
            <Badge s="cloud" label="Cloud" />
          </div>
          <p className="text-slate-400 text-sm leading-relaxed mb-4">
            Pine Script v6 runs on TradingView cloud (24/5 BTC, market-hours TSLA).
            Fires Slack webhook alerts when BB %B, Hurst, and regime conditions align.
            Provides 0.20-delta put strike hint for manual cash-secured put entry.
          </p>
          <div className="text-xs text-slate-500 font-mono">
            tradingview/lib_atr_mean_reversion.pine &nbsp;·&nbsp; tradingview/strategy_csp.pine
          </div>
        </Card>
      </div>

      {/* Active jobs */}
      {activeJobs.length > 0 && (
        <div>
          <h2 className="text-slate-300 font-semibold mb-3 flex items-center gap-2 text-sm">
            <Dot s="running" />
            Active Jobs ({activeJobs.length})
          </h2>
          <div className="space-y-2">
            {activeJobs.map((j) => (
              <JobRow key={j.job_id} job={j} onCancel={() => api.cancelJob(j.job_id)} defaultOpen />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Pipeline Tab ──────────────────────────────────────────────────────────────

function PipelineTab({ jobs, onRefresh }: { jobs: Job[]; onRefresh: () => void }) {
  const [symbols, setSymbols] = useState<string[]>(['BTC', 'TSLA'])
  const [timeframes, setTimeframes] = useState<string[]>(['1m', '5m'])
  const [start, setStart] = useState('2020-01-01')
  const [noHurst, setNoHurst] = useState(false)
  const [submitting, setSubmitting] = useState(false)

  const pipelineJobs = jobs.filter((j) => j.job_type === 'pipeline')
  const isRunning = pipelineJobs.some((j) => j.status === 'running')

  function toggle(arr: string[], set: (a: string[]) => void, val: string) {
    set(arr.includes(val) ? arr.filter((x) => x !== val) : [...arr, val])
  }

  const handleRun = async () => {
    if (!symbols.length || !timeframes.length) return
    setSubmitting(true)
    try {
      await api.runPipeline({ symbols, timeframes, start, no_hurst: noHurst })
      setTimeout(onRefresh, 400)
    } finally {
      setSubmitting(false)
    }
  }

  const chipCls = (active: boolean) =>
    `px-3 py-1.5 rounded-lg text-sm font-medium border transition-colors cursor-pointer ${
      active
        ? 'bg-green-900/50 border-green-700 text-green-300'
        : 'bg-pine-800 border-pine-600 text-slate-400 hover:text-slate-200'
    }`

  return (
    <div className="space-y-6">
      <Card>
        <h3 className="text-slate-100 font-semibold mb-5">Configure Pipeline Run</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-2">
              Symbols
            </label>
            <div className="flex gap-2">
              {['BTC', 'TSLA'].map((s) => (
                <button key={s} className={chipCls(symbols.includes(s))} onClick={() => toggle(symbols, setSymbols, s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
          <div>
            <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-2">
              Timeframes
            </label>
            <div className="flex gap-2 flex-wrap">
              {['1m', '5m', '15m', '1h', '1d'].map((tf) => (
                <button key={tf} className={chipCls(timeframes.includes(tf))} onClick={() => toggle(timeframes, setTimeframes, tf)}>
                  {tf}
                </button>
              ))}
            </div>
          </div>
          <div>
            <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-2">
              Start Date
            </label>
            <input
              type="date"
              value={start}
              onChange={(e) => setStart(e.target.value)}
              className="bg-pine-800 border border-pine-600 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-green-600 transition-colors"
            />
          </div>
          <div>
            <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-2">
              Options
            </label>
            <label className="flex items-center gap-2.5 cursor-pointer group">
              <input
                type="checkbox"
                checked={noHurst}
                onChange={(e) => setNoHurst(e.target.checked)}
                className="w-4 h-4 rounded border-pine-600 bg-pine-800 accent-green-600"
              />
              <span className="text-sm text-slate-300 group-hover:text-slate-100 transition-colors">
                Skip Hurst DFA <span className="text-slate-500">(faster, less accurate)</span>
              </span>
            </label>
          </div>
        </div>
        <div className="mt-5 flex items-center gap-3 border-t border-pine-800 pt-5">
          <Btn variant="primary" onClick={handleRun} disabled={isRunning || submitting || !symbols.length || !timeframes.length}>
            {isRunning ? '⟳ Running…' : '▶ Run Pipeline'}
          </Btn>
          <span className="text-xs text-slate-500">
            {symbols.length} symbol{symbols.length !== 1 ? 's' : ''} ×{' '}
            {timeframes.length} timeframe{timeframes.length !== 1 ? 's' : ''}
            {noHurst ? ' · no Hurst' : ''}
          </span>
        </div>
      </Card>

      {pipelineJobs.length > 0 && (
        <div>
          <h3 className="text-slate-300 font-semibold mb-3 text-sm">Job History</h3>
          <div className="space-y-2">
            {pipelineJobs.slice(0, 10).map((j) => (
              <JobRow key={j.job_id} job={j} onCancel={() => api.cancelJob(j.job_id)} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Backtest Tab ──────────────────────────────────────────────────────────────

function BacktestTab({ jobs, results, onRefresh }: {
  jobs: Job[]
  results: BacktestResults | null
  onRefresh: () => void
}) {
  const [noWfo, setNoWfo] = useState(false)
  const [bbPct, setBbPct] = useState('0.20')
  const [hurst, setHurst] = useState('0.45')
  const [submitting, setSubmitting] = useState(false)

  const backtestJobs = jobs.filter((j) => j.job_type === 'backtest')
  const isRunning = backtestJobs.some((j) => j.status === 'running')

  const handleRun = async () => {
    setSubmitting(true)
    try {
      await api.runBacktest({
        no_wfo: noWfo,
        bb_pct: noWfo ? parseFloat(bbPct) : undefined,
        hurst: noWfo ? parseFloat(hurst) : undefined,
      })
      setTimeout(onRefresh, 400)
    } finally {
      setSubmitting(false)
    }
  }

  const matrix = results?.performance_matrix
  const cols = matrix?.[0] ? Object.keys(matrix[0]) : []

  return (
    <div className="space-y-6">
      <Card>
        <h3 className="text-slate-100 font-semibold mb-5">Configure Backtest</h3>
        <div className="space-y-4">
          <label className="flex items-start gap-3 cursor-pointer group">
            <input
              type="checkbox"
              checked={!noWfo}
              onChange={(e) => setNoWfo(!e.target.checked)}
              className="w-4 h-4 mt-0.5 rounded border-pine-600 bg-pine-800 accent-green-600 shrink-0"
            />
            <div>
              <span className="text-sm text-slate-200 font-medium">Walk-Forward Optimization</span>
              <p className="text-xs text-slate-500 mt-0.5">
                4 rolling folds (2020–2023), optimizes Calmar Ratio across 12 param combos · ~30–60 min
              </p>
            </div>
          </label>

          {noWfo && (
            <div className="grid grid-cols-2 gap-4 pl-7">
              <div>
                <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-1.5">
                  BB %B Entry Threshold
                </label>
                <input
                  type="number"
                  value={bbPct}
                  onChange={(e) => setBbPct(e.target.value)}
                  step="0.05" min="0.05" max="0.50"
                  className="bg-pine-800 border border-pine-600 rounded-lg px-3 py-2 text-sm text-slate-200 w-full focus:outline-none focus:border-green-600 transition-colors"
                />
              </div>
              <div>
                <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-1.5">
                  Hurst DFA Threshold
                </label>
                <input
                  type="number"
                  value={hurst}
                  onChange={(e) => setHurst(e.target.value)}
                  step="0.05" min="0.30" max="0.60"
                  className="bg-pine-800 border border-pine-600 rounded-lg px-3 py-2 text-sm text-slate-200 w-full focus:outline-none focus:border-green-600 transition-colors"
                />
              </div>
            </div>
          )}

          <div className="flex items-center gap-3 border-t border-pine-800 pt-4">
            <Btn variant="primary" onClick={handleRun} disabled={isRunning || submitting}>
              {isRunning ? '⟳ Running…' : noWfo ? '▶ Run Fast Backtest' : '▶ Run Full WFO'}
            </Btn>
            <span className="text-xs text-slate-500">
              {noWfo ? 'Fixed params · ~5–10 min' : 'Grid search across 4 folds · ~30–60 min'}
            </span>
          </div>
        </div>
      </Card>

      {matrix && matrix.length > 0 && (
        <Card>
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-slate-100 font-semibold">Performance Matrix</h3>
            {results?.trade_count !== undefined && (
              <span className="text-xs text-slate-500">{results.trade_count} total trades</span>
            )}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-pine-700">
                  {cols.map((c) => (
                    <th key={c} className="text-left py-2 px-3 text-slate-500 font-medium uppercase tracking-wider whitespace-nowrap">
                      {c.replace(/_/g, ' ')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, i) => (
                  <tr key={i} className="border-b border-pine-800/60 hover:bg-pine-800/30 transition-colors">
                    {cols.map((c) => (
                      <td key={c} className="py-2.5 px-3 text-slate-300 font-mono whitespace-nowrap">
                        {row[c] ?? '—'}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {backtestJobs.length > 0 && (
        <div>
          <h3 className="text-slate-300 font-semibold mb-3 text-sm">Job History</h3>
          <div className="space-y-2">
            {backtestJobs.slice(0, 5).map((j) => (
              <JobRow key={j.job_id} job={j} onCancel={() => api.cancelJob(j.job_id)} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Regime Tab ────────────────────────────────────────────────────────────────

function RegimeTab({ status }: { status: SystemStatus | null }) {
  const [symbol, setSymbol] = useState('BTC')
  const [lookback, setLookback] = useState(512)
  const [result, setResult] = useState<RegimeResult | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [refreshing, setRefreshing] = useState(false)

  const online = status?.regime_api.online ?? false
  const loaded = status?.regime_api.loaded ?? false
  const symbols = status?.regime_api.symbols ?? []

  const handleQuery = async () => {
    setLoading(true)
    setError('')
    try {
      setResult(await api.queryRegime(symbol, lookback))
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  const handleRefresh = async () => {
    setRefreshing(true)
    try { await api.refreshRegime() } catch { /* ignore */ }
    setRefreshing(false)
  }

  const regimeCls =
    result?.regime === 'TRENDING' ? 'text-blue-300'
    : result?.regime === 'MEAN_REVERTING' ? 'text-green-300'
    : 'text-slate-200'

  const StatBox = ({ label, value, sub }: { label: string; value: string; sub?: string }) => (
    <div className="bg-pine-800 rounded-lg p-4">
      <div className="text-xs text-slate-500 uppercase tracking-wider mb-1.5">{label}</div>
      <div className={`text-xl font-bold font-mono ${value === result?.regime ? regimeCls : 'text-slate-100'}`}>{value}</div>
      {sub && <div className="text-xs text-slate-500 mt-1">{sub}</div>}
    </div>
  )

  return (
    <div className="space-y-5">
      <Card>
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-slate-100 font-semibold">Regime API</h3>
          <Badge s={online ? 'online' : 'offline'} />
        </div>
        {!online && (
          <div className="mb-4 p-3 bg-amber-900/20 border border-amber-800/50 rounded-lg text-amber-300 text-sm">
            Regime API is offline. Run <code className="bg-pine-800 px-1.5 py-0.5 rounded text-xs">docker compose up regime-api</code> to start it.
          </div>
        )}
        {online && !loaded && (
          <div className="mb-4 p-3 bg-amber-900/20 border border-amber-800/50 rounded-lg text-amber-300 text-sm">
            API is online but model is still loading. This takes 1–2 minutes on first start.
          </div>
        )}
        <div className="flex items-center gap-3">
          {symbols.length > 0 && (
            <span className="text-xs text-slate-400">
              Loaded symbols: <span className="text-slate-200 font-mono">{symbols.join(', ')}</span>
            </span>
          )}
          <Btn variant="secondary" sm onClick={handleRefresh} disabled={!online || refreshing}>
            {refreshing ? '⟳ Reloading…' : '↻ Reload Parquets'}
          </Btn>
        </div>
      </Card>

      <Card>
        <h3 className="text-slate-100 font-semibold mb-4">Query Regime</h3>
        <div className="flex items-end gap-4 flex-wrap">
          <div>
            <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-1.5">Symbol</label>
            <select
              value={symbol}
              onChange={(e) => setSymbol(e.target.value)}
              className="bg-pine-800 border border-pine-600 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-green-600 transition-colors"
            >
              {(symbols.length ? symbols : ['BTC', 'TSLA']).map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-xs text-slate-500 font-medium uppercase tracking-wider block mb-1.5">
              Lookback (bars)
            </label>
            <input
              type="number"
              value={lookback}
              onChange={(e) => setLookback(Number(e.target.value))}
              min={64} max={2048} step={64}
              className="bg-pine-800 border border-pine-600 rounded-lg px-3 py-2 text-sm text-slate-200 w-28 focus:outline-none focus:border-green-600 transition-colors"
            />
          </div>
          <Btn variant="primary" onClick={handleQuery} disabled={!online || !loaded || loading}>
            {loading ? '⟳ Querying…' : '→ Query'}
          </Btn>
        </div>

        {error && (
          <div className="mt-4 p-3 bg-red-900/30 border border-red-800/60 rounded-lg text-red-300 text-sm">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-5 grid grid-cols-2 md:grid-cols-3 gap-3">
            <StatBox label="Regime" value={result.regime} />
            <StatBox label="Confidence" value={`${(result.confidence * 100).toFixed(1)}%`} />
            <StatBox label="Hurst Exponent" value={result.hurst?.toFixed(3) ?? '—'} sub="< 0.45 = mean-reverting" />
            {result.forecast_range && (
              <div className="bg-pine-800 rounded-lg p-4 col-span-2">
                <div className="text-xs text-slate-500 uppercase tracking-wider mb-1.5">10-step Forecast Range</div>
                <div className="text-xl font-bold font-mono text-slate-100">
                  ${result.forecast_range[0]?.toLocaleString()} – ${result.forecast_range[1]?.toLocaleString()}
                </div>
                <div className="text-xs text-slate-500 mt-1">q10 – q90 from 20 Chronos samples</div>
              </div>
            )}
            <div className="bg-pine-800 rounded-lg p-4">
              <div className="text-xs text-slate-500 uppercase tracking-wider mb-1.5">Timestamp</div>
              <div className="text-sm font-mono text-slate-300">
                {result.timestamp?.slice(0, 19).replace('T', ' ')} UTC
              </div>
            </div>
          </div>
        )}
      </Card>
    </div>
  )
}

// ── Artifacts Tab ─────────────────────────────────────────────────────────────

function ArtifactsTab({ artifacts }: { artifacts: Artifacts | null }) {
  if (!artifacts) {
    return <div className="text-slate-500 text-sm">Loading artifacts…</div>
  }

  function Section({ title, files, icon }: { title: string; files: FileInfo[]; icon: string }) {
    return (
      <Card>
        <h3 className="text-slate-100 font-semibold mb-4">{title}</h3>
        {files.length === 0 ? (
          <p className="text-slate-500 text-sm">No files found.</p>
        ) : (
          <div className="divide-y divide-pine-800">
            {files.map((f) => (
              <div key={f.name} className="flex items-center justify-between py-3">
                <div className="flex items-center gap-3 min-w-0">
                  <span className="text-lg shrink-0">{icon}</span>
                  <div className="min-w-0">
                    <div className="text-slate-200 text-sm font-medium truncate">{f.name}</div>
                    <div className="text-slate-500 text-xs font-mono truncate">{f.path}</div>
                  </div>
                </div>
                <div className="text-right shrink-0 ml-4">
                  <div className="text-slate-300 text-sm font-mono">
                    {f.size_mb >= 0.1 ? fmtBytes(f.size_mb) : `${f.size_kb} KB`}
                  </div>
                  <div className="text-slate-500 text-xs">{timeAgo(f.modified)}</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>
    )
  }

  const totalParquetMb = artifacts.parquet.reduce((s, f) => s + f.size_mb, 0)

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-3 gap-3">
        {[
          { label: 'Parquet Files', value: artifacts.parquet.length, sub: fmtBytes(totalParquetMb) },
          { label: 'Result CSVs', value: artifacts.csv.length, sub: 'backtest/results/' },
          { label: 'Log Files', value: artifacts.logs.length, sub: 'backtest/results/' },
        ].map(({ label, value, sub }) => (
          <div key={label} className="bg-pine-900 border border-pine-700 rounded-xl p-4 text-center">
            <div className="text-2xl font-bold text-slate-100 font-mono">{value}</div>
            <div className="text-xs text-slate-400 font-medium mt-1">{label}</div>
            <div className="text-xs text-slate-600 mt-0.5">{sub}</div>
          </div>
        ))}
      </div>
      <Section title="Data Files — data/raw/" files={artifacts.parquet} icon="📊" />
      <Section title="Backtest Results — backtest/results/" files={artifacts.csv} icon="📄" />
      {artifacts.logs.length > 0 && (
        <Section title="Logs — backtest/results/" files={artifacts.logs} icon="📋" />
      )}
    </div>
  )
}

// ── App Root ──────────────────────────────────────────────────────────────────

const TABS: { id: Tab; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'pipeline', label: 'Pipeline' },
  { id: 'backtest', label: 'Backtest' },
  { id: 'regime', label: 'Regime' },
  { id: 'artifacts', label: 'Artifacts' },
]

export default function App() {
  const [tab, setTab] = useState<Tab>('overview')
  const [status, setStatus] = useState<SystemStatus | null>(null)
  const [jobs, setJobs] = useState<Job[]>([])
  const [artifacts, setArtifacts] = useState<Artifacts | null>(null)
  const [btResults, setBtResults] = useState<BacktestResults | null>(null)
  const [lastUpdate, setLastUpdate] = useState<Date | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [s, j, a] = await Promise.all([
        api.getStatus(),
        api.getJobs(),
        api.getArtifacts(),
      ])
      setStatus(s)
      setJobs(j)
      setArtifacts(a)
      setLastUpdate(new Date())
    } catch { /* backend not ready yet */ }
  }, [])

  const refreshBt = useCallback(async () => {
    try { setBtResults(await api.getBacktestResults()) } catch { /* ignore */ }
  }, [])

  useEffect(() => {
    refresh()
    refreshBt()
    const id = setInterval(refresh, 5000)
    return () => clearInterval(id)
  }, [refresh, refreshBt])

  useEffect(() => {
    if (tab === 'backtest') refreshBt()
  }, [tab, refreshBt])

  const activeCount = status?.active_jobs ?? 0

  return (
    <div className="min-h-screen bg-pine-950 text-slate-200">
      {/* Header */}
      <header className="sticky top-0 z-10 border-b border-pine-800 bg-pine-900/80 backdrop-blur-sm">
        <div className="max-w-6xl mx-auto px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-xl leading-none">🌲</span>
            <h1 className="font-bold text-slate-100 tracking-tight">Pine Control Center</h1>
            {activeCount > 0 && (
              <span className="bg-yellow-900/50 text-yellow-300 border border-yellow-800 text-xs px-2 py-0.5 rounded-full font-medium animate-pulse">
                {activeCount} running
              </span>
            )}
          </div>
          <div className="flex items-center gap-5 text-xs">
            <div className="flex items-center gap-1.5 text-slate-400">
              <Dot s={status?.regime_api.online ? 'online' : 'offline'} />
              regime-api
            </div>
            <div className="flex items-center gap-1.5 text-slate-400">
              <Dot s={status?.pipeline_runner?.online ? 'online' : 'offline'} />
              pipeline-runner
            </div>
            <div className="flex items-center gap-1.5 text-slate-400">
              <Dot s={status ? 'online' : 'running'} />
              control-ui
            </div>
            {lastUpdate && (
              <span className="text-slate-600 hidden sm:block">
                {lastUpdate.toLocaleTimeString()}
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Tab bar */}
      <div className="border-b border-pine-800 bg-pine-900/40">
        <div className="max-w-6xl mx-auto px-6">
          <nav className="flex gap-1" role="tablist">
            {TABS.map((t) => (
              <button
                key={t.id}
                role="tab"
                aria-selected={tab === t.id}
                onClick={() => setTab(t.id)}
                className={`px-4 py-3 text-sm font-medium border-b-2 transition-colors ${
                  tab === t.id
                    ? 'border-green-500 text-green-400'
                    : 'border-transparent text-slate-500 hover:text-slate-300 hover:border-slate-700'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </div>

      {/* Content */}
      <main className="max-w-6xl mx-auto px-6 py-6">
        {tab === 'overview' && (
          <OverviewTab
            status={status}
            jobs={jobs}
            artifacts={artifacts}
            onRunPipeline={async () => {
              await api.runPipeline({ symbols: ['BTC', 'TSLA'], timeframes: ['1m', '5m'], start: '2020-01-01', no_hurst: false })
              setTimeout(refresh, 400)
            }}
            onRunBacktest={async () => {
              await api.runBacktest({ no_wfo: false })
              setTimeout(refresh, 400)
            }}
            onRefreshRegime={async () => {
              await api.refreshRegime()
              refresh()
            }}
          />
        )}
        {tab === 'pipeline' && <PipelineTab jobs={jobs} onRefresh={refresh} />}
        {tab === 'backtest' && (
          <BacktestTab
            jobs={jobs}
            results={btResults}
            onRefresh={() => { refresh(); refreshBt() }}
          />
        )}
        {tab === 'regime' && <RegimeTab status={status} />}
        {tab === 'artifacts' && <ArtifactsTab artifacts={artifacts} />}
      </main>
    </div>
  )
}
