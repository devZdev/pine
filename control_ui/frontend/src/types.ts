export interface SystemStatus {
  regime_api: {
    online: boolean
    symbols: string[]
    loaded: boolean
  }
  pipeline_runner: {
    online: boolean
    active_jobs: number
  }
  artifacts: {
    parquet_count: number
    parquet_size_mb: number
    csv_count: number
  }
  active_jobs: number
  timestamp: string
}

export interface Job {
  job_id: string
  job_type: string
  status: 'running' | 'success' | 'failed' | 'cancelled'
  started_at: string
  ended_at: string | null
  exit_code: number | null
  log_lines: number
  cmd_preview: string
}

export interface FileInfo {
  name: string
  path: string
  size_mb: number
  size_kb: number
  modified: string
}

export interface Artifacts {
  parquet: FileInfo[]
  csv: FileInfo[]
  logs: FileInfo[]
}

export interface RegimeResult {
  regime: string
  confidence: number
  hurst: number
  forecast_range: [number, number]
  symbol: string
  timestamp: string
}

export interface PipelineParams {
  symbols: string[]
  timeframes: string[]
  start: string
  no_hurst: boolean
}

export interface BacktestParams {
  no_wfo: boolean
  bb_pct?: number
  hurst?: number
}

export interface PerformanceRow {
  [key: string]: string | undefined
}

export interface BacktestResults {
  performance_matrix?: PerformanceRow[]
  trade_count?: number
}
