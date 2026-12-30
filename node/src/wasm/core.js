// Synchronous loader and typed wrappers for the shared Rust workflow
// foundation compiled to WebAssembly (wasm-core/, embedded as
// core-bytes.js).
//
// Both the browser and Node instantiate the same module: it is platform
// neutral and has no imports. Calls are synchronous, so a wrapper can be
// used from the engine, the CLI and worker threads alike (each worker
// gets its own instance).

import { CORE_WASM_BASE64, CORE_WASM_SHA256 } from './core-bytes.js';
import { WorkflowError } from '../errors.js';

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true });

function decodeBase64(text) {
  if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(text, 'base64'));
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

let instance;

function core() {
  if (instance === undefined) {
    const module = new WebAssembly.Module(decodeBase64(CORE_WASM_BASE64));
    instance = new WebAssembly.Instance(module, {});
  }
  return instance.exports;
}

/** SHA-256 of the embedded WASM artifact (pinned in tests). */
export const WASM_CORE_SHA256 = CORE_WASM_SHA256;

/** Whether the embedded shared core is available in this runtime. */
export function isCoreAvailable() {
  return typeof WebAssembly === 'object';
}

function call(operation, input) {
  const exports = core();
  const bytes = encoder.encode(input);
  const ptr = bytes.length === 0 ? 0 : exports.omni_alloc(bytes.length);
  if (bytes.length > 0 && ptr === 0) {
    throw new WorkflowError('WORKER_FAILED', `shared core could not allocate ${bytes.length} bytes`);
  }
  if (bytes.length > 0) new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
  const result = exports[operation](ptr, bytes.length);
  if (result === 0) {
    if (bytes.length > 0) exports.omni_dealloc(ptr, bytes.length);
    throw new WorkflowError('WORKER_FAILED', `shared core ${operation} returned no response`);
  }
  const view = new DataView(exports.memory.buffer);
  const length = view.getUint32(result, true);
  const status = new Uint8Array(exports.memory.buffer, result + 4, 1)[0];
  const text = decoder.decode(new Uint8Array(exports.memory.buffer, result + 5, length - 1));
  if (bytes.length > 0) exports.omni_dealloc(ptr, bytes.length);
  exports.omni_dealloc(result, 4 + length);
  if (status === 1) {
    const separator = text.indexOf(':');
    const code = separator < 0 ? 'INVALID_SCHEMA' : text.slice(0, separator);
    const message = separator < 0 ? text : text.slice(separator + 1);
    throw new WorkflowError(code, message);
  }
  return text;
}

/** Canonical compact JSON for JSON text, exactly as the shared core writes it. */
export function canonicalJsonText(text) {
  return call('omni_canonical_json', text);
}

/** Canonical pretty JSON for JSON text (two-space indent, trailing newline). */
export function canonicalJsonPrettyText(text) {
  return call('omni_canonical_json_pretty', text);
}

/** Validate a workflow document; returns canonical workflow JSON text. */
export function validateWorkflowText(text) {
  return call('omni_validate_workflow', text);
}

/** Parse/migrate a workflow document; returns canonical JSON text. */
export function migrateWorkflowText(text) {
  return call('omni_migrate_workflow', text);
}

/** Deterministic topological order (JSON array text) of a valid workflow. */
export function topologicalOrderText(text) {
  return call('omni_topological_order', text);
}

/** Canonical JSON of one node's params, preserving the source spelling. */
export function nodeParamsCanonicalText(workflowText, nodeId) {
  return call('omni_node_params_canonical', `${workflowText}\n${nodeId}`);
}

/** Normalise foundation dataset JSON and return canonical dataset JSON. */
export function datasetFromJsonText(text) {
  return call('omni_dataset_from_json', text);
}

/** Parse long/wide CSV into canonical dataset JSON. */
export function datasetFromCsvText(text) {
  return call('omni_dataset_from_csv', text);
}

/** Parse long/wide TSV into canonical dataset JSON. */
export function datasetFromTsvText(text) {
  return call('omni_dataset_from_tsv', text);
}

/** Canonical dataset JSON from foundation dataset JSON. */
export function datasetToJsonText(text) {
  return call('omni_dataset_to_json', text);
}

/** Run one model forecast via the shared Rust algorithms; returns parsed JSON. */
export function forecastSeries(request) {
  const text = call('omni_forecast_series', JSON.stringify(request));
  return JSON.parse(text);
}

/** Serialize foundation dataset JSON as long CSV. */
export function datasetToCsvText(text) {
  return call('omni_dataset_to_csv', text);
}

/** Serialize foundation dataset JSON as long TSV. */
export function datasetToTsvText(text) {
  return call('omni_dataset_to_tsv', text);
}

/** Infer-typed CSV table -> table JSON text. */
export function tableFromCsvText(text) {
  return call('omni_table_from_csv', text);
}

/** Infer-typed TSV table -> table JSON text. */
export function tableFromTsvText(text) {
  return call('omni_table_from_tsv', text);
}

/** Table JSON text -> CSV bytes. */
export function tableToCsvText(text) {
  return call('omni_table_to_csv', text);
}

/** Table JSON text -> TSV bytes. */
export function tableToTsvText(text) {
  return call('omni_table_to_tsv', text);
}

/** Table JSON text -> canonical dataset JSON. */
export function tableToDatasetText(text) {
  return call('omni_table_to_dataset', text);
}

/** Foundation dataset JSON -> long table JSON text. */
export function datasetToTableText(text) {
  return call('omni_dataset_to_table', text);
}

/** Canonicalise a series key string. */
export function seriesKeyCanonicalText(text) {
  return call('omni_series_key_canonical', text);
}

/** Canonical series key from a JSON object of labels. */
export function seriesKeyFromLabelsText(text) {
  return call('omni_series_key_from_labels', text);
}

/** Parse a series key into a JSON object of labels. */
export function seriesKeyLabelsText(text) {
  return call('omni_series_key_labels', text);
}
