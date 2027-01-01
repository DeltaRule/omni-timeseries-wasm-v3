// omni-timeseries-workflow: deterministic time-series workflow engine.
//
// The same shared core runs in the browser (inline) and in Node.js
// (worker_threads), which is what makes the parity tests meaningful:
// only the transport differs, never the node semantics.

import './nodes/builtin.js';

export { createEngine, runWorkflow, Engine, ENGINE_VERSION } from './engine/engine.js';
export { createBrowserEngine, runInBrowser } from './engine/browser-adapter.js';
export { DEFAULT_ENGINE_SETTINGS, normalizeSettings, validateSettings } from './engine/settings.js';
export {
  validateWorkflow,
  migrateWorkflow,
  parseWorkflowV1,
  validateWorkflowGraph,
  validateConnection,
  topologicalOrder,
  loadWorkflow,
  lintWorkflow,
  workflowToJson,
  workflowToJsonText,
  workflowToJsonPretty,
  SCHEMA_VERSION,
} from './schema.js';
export {
  listNodes,
  getNodeManifest,
  registerNode,
  registerExecutor,
  getExecutor,
  isBuiltinNode,
  validateManifest,
  effectiveParams,
  getRegistry,
  NODE_CATEGORIES,
} from './registry.js';
export {
  canonicalJson,
  canonicalJsonPretty,
  canonicalClone,
  parseJsonText,
  formatRustFloat,
} from './json.js';
export { stableId, deriveSeed, validateId, validatePortName } from './ids.js';
export { PORT_TYPES, portTypeAccepts, isTabular } from './ports.js';
export {
  normalizeDatasetPayload,
  normalizeSeriesSet,
  validateSeriesList,
  parseDatasetText,
  parseDelimitedRecords,
  parseDelimitedDataset,
  datasetToTable,
  tableToDataset,
  tableFromColumns,
  tableFromRows,
  tableRows,
  canonicalSeriesKey,
  labelsOfSeriesKey,
  seriesKeyOf,
  datasetText,
  canonicalDataset,
  emptyDatasetMetadata,
  emptySeriesMetadata,
  datasetToJson,
  payloadToCanonicalJson,
} from './dataset.js';
export {
  serializePayload,
  tableToDelimited,
  datasetToDelimited,
  payloadToTable,
  formatExtension,
  isTabularPayload,
} from './adapters.js';
export { WorkflowError, ERROR_CODES, workflowError, asWorkflowError } from './errors.js';

export {
  parseFfiNodes,
  rawWasmManifests,
  rawManifestFromFfi,
  returnPortType,
  mapPortType,
  executeRawWasmNode,
  buildRawWasmRegistry,
  rawArgument,
  rawOutput,
  RAW_FFI_PATH,
} from './nodes/raw-wasm.js';
