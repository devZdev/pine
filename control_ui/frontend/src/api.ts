import type {
  SystemStatus,
  Job,
  Artifacts,
  RegimeResult,
  PipelineParams,
  BacktestParams,
  BacktestResults,
} from './types'

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}

async function post<T>(url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}

export const api = {
  getStatus: () => get<SystemStatus>('/api/status'),
  getJobs: () => get<Job[]>('/api/jobs'),
  getArtifacts: () => get<Artifacts>('/api/artifacts'),

  runPipeline: (p: PipelineParams) =>
    post<{ job_id: string }>('/api/pipeline/run', p),

  runBacktest: (p: BacktestParams) =>
    post<{ job_id: string }>('/api/backtest/run', p),

  cancelJob: (id: string) =>
    fetch(`/api/jobs/${id}`, { method: 'DELETE' }).then((r) => r.json()),

  queryRegime: (symbol: string, lookback = 512) =>
    get<RegimeResult>(`/api/regime/query?symbol=${symbol}&lookback=${lookback}`),

  refreshRegime: () => post<unknown>('/api/regime/refresh'),

  getBacktestResults: () => get<BacktestResults>('/api/backtest/results'),
}
