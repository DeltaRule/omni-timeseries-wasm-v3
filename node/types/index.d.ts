// Type declarations for omni-timeseries-workflow.

// bigint is the package's exact-integer extension for u64 seeds and i64
// timestamps outside the IEEE-754 safe range.
export type JsonPrimitive = string | number | boolean | null | bigint;
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };

export type PortType =
  | 'Table'
  | 'Dataset'
  | 'TimeSeriesSet'
  | 'Number'
  | 'String'
  | 'JSON'
  | 'Forecast'
  | 'Residuals'
  | 'Metrics'
  | 'Analysis'
  | 'Boolean'
  | 'Error';

export interface PortSpec {
  name: string;
  type: PortType;
  optional: boolean;
  description: string;
}

export interface DynamicPortSpec {
  prefix: string;
  type: PortType;
  optional: boolean;
  description: string;
}

export interface ParamSpec {
  name: string;
  type: string;
  required: boolean;
  default?: JsonValue;
  description: string;
}

export type NodeCategory =
  | 'Input'
  | 'Clean'
  | 'Transform'
  | 'Feature'
  | 'Model'
  | 'Forecast'
  | 'Evaluation'
  | 'Output'
  | 'RawWasm'
  | 'Meta'
  | 'Custom';

export interface RawWasmParam {
  name: string;
  rustType: string;
  optional: boolean;
}

export interface RawFfiNode {
  name: string;
  description: string;
  inputs: RawWasmParam[];
  returnType: string | null;
}

export interface NodeManifest {
  name: string;
  version: number;
  category: NodeCategory;
  description: string;
  inputs: PortSpec[];
  outputs: PortSpec[];
  params: ParamSpec[];
  work_budget:
    | { kind: 'Unbounded' }
    | { kind: 'CrateLimits'; notes: string }
    | { kind: 'Explicit'; operation: string; limit: number };
  cancellation:
    | { kind: 'Supported'; check_interval: string }
    | { kind: 'Unsupported'; reason: string };
  docs_link: string;
  source:
    | { kind: 'Curated' }
    | { kind: 'RawWasm'; export: string }
    | { kind: 'Custom' };
  dynamicInputs?: DynamicPortSpec[];
  dynamicOutputs?: DynamicPortSpec[];
  raw?: { params: RawWasmParam[]; returnType: string | null };
}

export interface RawWasmManifest extends NodeManifest {
  source: { kind: 'RawWasm'; export: string };
  raw: { params: RawWasmParam[]; returnType: string | null };
}

export interface PortRef {
  node: string;
  port: string;
}

export interface WorkflowPosition {
  x: number;
  y: number;
}

export interface WorkflowNode {
  id: string;
  kind: string;
  params: Record<string, JsonValue>;
  position: WorkflowPosition | null;
}

export interface WorkflowEdge {
  id: string;
  from: PortRef;
  to: PortRef;
}

export interface WorkflowOutput {
  name: string;
  node: string;
  port: string;
}

export interface RawInputRef {
  id: string;
  name: string;
  media_type: string;
  path: string | null;
  sha256: string | null;
}

/** The v1 workflow document (canonical JSON field names). */
export interface WorkflowV1 {
  schema_version: 1;
  id: string;
  name: string;
  /** u64 master seed; a bigint when it is outside the IEEE-754 safe range. */
  seed: number | bigint;
  created_at_ms: number | bigint;
  nodes: WorkflowNode[];
  edges: WorkflowEdge[];
  outputs: WorkflowOutput[];
  raw_input: RawInputRef | null;
  metadata: Record<string, string>;
}

/** Dataset-level metadata (closed schema; every field present in output). */
export interface DatasetMetadata {
  timezone?: string | null;
  frequency?: string | null;
  source?: string | null;
  labels?: Record<string, string>;
}

/** Per-series metadata (closed schema; every field present in output). */
export interface SeriesMetadata {
  key: Array<[string, string]>;
  unit?: string | null;
  timezone?: string | null;
  frequency?: string | null;
  source_column?: string | null;
  labels?: Record<string, string>;
}

/**
 * One foundation series. `null` is an absent sample, `"NaN"` a present
 * NaN; timestamps are bigint when they exceed the safe integer range.
 */
export interface DatasetSeries {
  metadata: SeriesMetadata;
  timestamps_ms: Array<number | bigint>;
  values: Array<number | null | 'NaN'>;
}

/** Canonical dataset payload from tickets 1/2. */
export interface DatasetPayload {
  dataset?: DatasetMetadata;
  series: DatasetSeries[];
}

/** Legacy convenience input accepted by normalizeDatasetPayload. */
export interface SeriesPayload {
  key?: string;
  labels?: Record<string, string>;
  timestamps_ms?: Array<number | bigint>;
  timestamps?: Array<number | bigint>;
  values?: Array<number | null | 'NaN'>;
  points?: Array<[number, number] | { timestamp: number; value: number }>;
}

export interface TableColumn {
  name: string;
  type?: 'Int64' | 'Float64' | 'Boolean' | 'Utf8';
  values: Array<number | boolean | string | bigint | null>;
}

export interface TablePayload {
  kind?: 'Table';
  metadata?: Record<string, unknown>;
  columns: TableColumn[];
  row_count?: number;
}

export interface EngineSettings {
  timezone: string;
  seed: number | bigint;
  max_workers: number;
  debounce_ms: number;
  preview_max_points: number;
  work_budget: number | null;
  /** Milliseconds before a worker job fails as WORKER_FAILED; 0 disables the timeout. */
  worker_timeout_ms: number;
  theme: 'system' | 'light' | 'dark';
  reduce_motion: boolean;
  backend: 'auto' | 'inline' | 'worker_threads';
  /** Optional cancellation signal for a run. */
  signal?: AbortSignal;
}

export interface LogEntry {
  timestamp: string;
  level: 'debug' | 'info' | 'warn' | 'error';
  event: string;
  [key: string]: unknown;
}

export interface NodeTiming {
  nodeId: string;
  nodeType: string;
  startedAtMs: number;
  finishedAtMs: number;
  durationMs: number;
  status?: 'ok' | 'error';
  /** Abstract work units charged during the execution. */
  workUnits?: number;
}

export interface RunError {
  code: string;
  nodeId?: string;
  nodeType?: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface OutputPortValue {
  nodeId: string;
  port: string;
  value: unknown;
  version: string;
  type?: PortType;
}

export interface RunResult {
  status: 'ok' | 'error';
  workflow: { id: string; name: string; schema_version: number };
  outputs: Record<string, Record<string, unknown>>;
  outputVersions: Record<string, Record<string, string>>;
  ports: OutputPortValue[];
  sinks: Array<{ nodeId: string; nodeType: string; value: unknown }>;
  logs: LogEntry[];
  timings: NodeTiming[];
  errors: RunError[];
  cache: { hits: number; misses: number; entries: number };
  backend: 'inline' | 'worker_threads';
  settings: EngineSettings;
}

export interface ValidationError {
  code: string;
  path: string;
  message: string;
}

export interface WorkflowLintWarning {
  code: string;
  nodeId: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface ValidationResult {
  valid: boolean;
  errors: ValidationError[];
  warnings?: WorkflowLintWarning[];
  workflow?: WorkflowV1;
}

export interface NodeExecutionContext {
  node: WorkflowNode;
  params: Record<string, JsonValue>;
  inputs: Record<string, unknown>;
  inputValues: Record<string, string | Uint8Array | DatasetPayload>;
  workflow: WorkflowV1;
  settings: EngineSettings;
  /** Deterministic u64 seed derived from the engine master seed and node identity. */
  seed: bigint;
  /** Aborts when the run is cancelled. */
  signal?: AbortSignal;
  /** Charge abstract work units against the node's resolved work budget. */
  chargeWork?: (units: number) => void;
  /** Work units charged so far. */
  workUsed?: () => number;
  sink?: (value: unknown) => void;
}

export type NodeExecutor = (
  context: NodeExecutionContext,
) => Record<string, unknown> | Promise<Record<string, unknown>>;

export class Engine {
  constructor(settings?: Partial<EngineSettings>);
  settings: EngineSettings;
  logs: LogEntry[];
  run(
    workflow: WorkflowV1 | string | Uint8Array,
    inputs?: Record<string, string | Uint8Array | DatasetPayload>,
  ): Promise<RunResult>;
  clearSession(): void;
  log(level: string, event: string, fields?: Record<string, unknown>): LogEntry;
}

export function createEngine(settings?: Partial<EngineSettings>): Engine;
export function createBrowserEngine(settings?: Partial<EngineSettings>): Engine;
export function runInBrowser(
  workflow: WorkflowV1 | string | Uint8Array,
  inputs?: Record<string, string | Uint8Array | DatasetPayload>,
  settings?: Partial<EngineSettings>,
): Promise<RunResult>;
export function runWorkflow(
  workflow: WorkflowV1 | string | Uint8Array,
  inputs?: Record<string, string | Uint8Array | DatasetPayload>,
  settings?: Partial<EngineSettings>,
): Promise<RunResult>;
export function validateWorkflow(workflow: unknown): ValidationResult;
export function lintWorkflow(workflow: unknown): WorkflowLintWarning[];
export function migrateWorkflow(input: unknown): WorkflowV1;
export function listNodes(filter?: { category?: string; search?: string }): NodeManifest[];
export function getNodeManifest(id: string, version?: number): NodeManifest | undefined;
export function registerNode(manifest: NodeManifest, executor: NodeExecutor): NodeManifest;
export function registerExecutor(name: string, version: number, executor: NodeExecutor): void;
export function getExecutor(name: string, version: number): NodeExecutor | undefined;
export function isBuiltinNode(name: string, version?: number): boolean;
export function validateManifest(manifest: NodeManifest): NodeManifest;
export function effectiveParams(
  manifest: NodeManifest,
  provided?: Record<string, JsonValue>,
  nodeId?: string,
): Record<string, JsonValue>;
export function getRegistry(): {
  list(filter?: { category?: string; search?: string }): NodeManifest[];
  get(id: string, version?: number): NodeManifest | undefined;
};

export function loadWorkflow(input: unknown): WorkflowV1;
export function parseWorkflowV1(value: unknown): WorkflowV1;
export function validateWorkflowGraph(workflow: WorkflowV1): WorkflowV1;
export function validateConnection(
  workflow: WorkflowV1,
  from: PortRef,
  to: PortRef,
): { input: PortSpec; output: PortSpec };
export function topologicalOrder(workflow: WorkflowV1): string[];
export function workflowToJson(workflow: WorkflowV1): JsonValue;
export function workflowToJsonText(workflow: WorkflowV1): string;
export function workflowToJsonPretty(workflow: WorkflowV1): string;

export function canonicalJson(value: unknown): string;
export function canonicalJsonPretty(value: unknown): string;
/** Rust's `{:?}` f64 spelling (the foundation's canonical float form). */
export function formatRustFloat(value: number): string;
export function canonicalClone<T>(value: T): T;
export function parseJsonText(text: string, path?: string): unknown;

export function stableId(prefix: string, parts: string[]): string;
export function deriveSeed(seed: number | bigint, parts: string[]): bigint;
export function validateId(id: string): string | null;
export function validatePortName(name: string): string | null;

export const PORT_TYPES: readonly PortType[];
export function portTypeAccepts(input: PortType, output: PortType): boolean;
export function isTabular(type: PortType): boolean;

export function normalizeDatasetPayload(value: unknown, path?: string): DatasetPayload;
export function normalizeSeriesSet(value: unknown, path?: string): { series: DatasetSeries[] };
export function validateSeriesList(series: unknown[], path?: string): DatasetSeries[];
export function seriesKeyOf(series: DatasetSeries): string;
export function emptyDatasetMetadata(): DatasetMetadata;
export function emptySeriesMetadata(keyPairs?: Array<[string, string]>): SeriesMetadata;
export function datasetText(dataset: DatasetPayload): string;
export function canonicalDataset(dataset: DatasetPayload): DatasetPayload;
export function parseDatasetText(text: string, options?: { mediaType?: string; delimiter?: string }): DatasetPayload;
export interface DelimitedCell {
  value: string;
  quoted: boolean;
}
export function parseDelimitedRecords(text: string, delimiter?: string): DelimitedCell[][];
export function parseDelimitedDataset(text: string, delimiter?: string): DatasetPayload;
export function datasetToTable(dataset: DatasetPayload): TablePayload;
export function tableToDataset(table: TablePayload): DatasetPayload;
export function tableFromColumns(columns: TableColumn[], metadata?: Record<string, unknown>): TablePayload;
export function tableFromRows(rows: Array<Record<string, unknown>>): TablePayload;
export function tableRows(table: TablePayload): Array<Record<string, unknown>>;
export function canonicalSeriesKey(labels: Record<string, string> | string): string;
export function labelsOfSeriesKey(key: string): Record<string, string>;
export function datasetToJson(dataset: DatasetPayload): string;
export function payloadToCanonicalJson(payload: unknown): string;

export function serializePayload(payload: unknown, format?: 'csv' | 'tsv' | 'json'): string;
export function tableToDelimited(table: TablePayload, delimiter?: string): string;
export function datasetToDelimited(dataset: DatasetPayload, delimiter?: string): string;
export function payloadToTable(payload: unknown): TablePayload | null;
export function formatExtension(format: string): string;
export function isTabularPayload(payload: unknown): boolean;

export const DEFAULT_ENGINE_SETTINGS: Readonly<EngineSettings>;
export function normalizeSettings(settings?: Partial<EngineSettings>): EngineSettings;
export function validateSettings(settings: EngineSettings): EngineSettings;

export const ENGINE_VERSION: string;
export const SCHEMA_VERSION: 1;
export const NODE_CATEGORIES: readonly NodeCategory[];

export const ERROR_CODES: Readonly<Record<string, string>>;
export class WorkflowError extends Error {
  code: string;
  details: Record<string, unknown>;
  path?: string;
  nodeId?: string;
  readonly exitCode: number;
  toJSON(): Record<string, unknown>;
}
export function workflowError(code: string, message: string, details?: Record<string, unknown>): WorkflowError;
export function asWorkflowError(error: unknown, fallback?: string): WorkflowError;

// Raw WASM node generation (from src/ffi.rs)
export function parseFfiNodes(source: string): RawFfiNode[];
export function rawWasmManifests(source?: string): RawWasmManifest[];
export function rawManifestFromFfi(node: RawFfiNode): RawWasmManifest;
export function returnPortType(returnType: string | null | undefined): PortType | null;
export function mapPortType(rustType: string): PortType | null;
export function executeRawWasmNode(
  manifest: RawWasmManifest | NodeManifest,
  node: { params?: Record<string, unknown> } | null | undefined,
  inputs: Record<string, unknown>,
  wasmModule: Record<string, unknown> | null | undefined,
): Record<string, unknown>;
export function buildRawWasmRegistry(source?: string): {
  manifests: RawWasmManifest[];
  get(name: string): RawWasmManifest | undefined;
  list(): RawWasmManifest[];
};
export function rawArgument(rustType: string, value: unknown, name: string, optional?: boolean, columnSelector?: string): unknown;
export function rawOutput(portType: PortType | 'JSON', returnType: string | null | undefined, result: unknown): Record<string, unknown>;
export const RAW_FFI_PATH: string | null;
