// Stable machine-readable errors shared by the library and the CLI.
//
// The codes are the workflow foundation's documented error-code groups
// plus the CLI contract's codes. Every error carries exactly one code;
// the CLI maps the code to its documented exit status.

export const ERROR_CODES = Object.freeze({
  // JSON / schema
  JSON_SYNTAX: 'JSON_SYNTAX',
  JSON_DEPTH_EXCEEDED: 'JSON_DEPTH_EXCEEDED',
  JSON_TYPE: 'JSON_TYPE',
  UNSUPPORTED_SCHEMA_VERSION: 'UNSUPPORTED_SCHEMA_VERSION',
  INVALID_SCHEMA: 'INVALID_SCHEMA',
  UNSUPPORTED_MIGRATION: 'UNSUPPORTED_MIGRATION',
  // Graph
  DUPLICATE_NODE_ID: 'DUPLICATE_NODE_ID',
  DUPLICATE_EDGE_ID: 'DUPLICATE_EDGE_ID',
  UNKNOWN_NODE_TYPE: 'UNKNOWN_NODE_TYPE',
  UNKNOWN_PORT: 'UNKNOWN_PORT',
  DANGLING_EDGE: 'DANGLING_EDGE',
  PORT_TYPE_MISMATCH: 'PORT_TYPE_MISMATCH',
  DUPLICATE_EDGE: 'DUPLICATE_EDGE',
  CYCLE_DETECTED: 'CYCLE_DETECTED',
  // Params / registry
  UNKNOWN_PARAM: 'UNKNOWN_PARAM',
  MISSING_PARAM: 'MISSING_PARAM',
  INVALID_PARAM: 'INVALID_PARAM',
  DUPLICATE_NODE_MANIFEST: 'DUPLICATE_NODE_MANIFEST',
  INVALID_NODE_MANIFEST: 'INVALID_NODE_MANIFEST',
  // Ids / adapters
  INVALID_ID: 'INVALID_ID',
  INVALID_PORT_NAME: 'INVALID_PORT_NAME',
  CSV_ERROR: 'CSV_ERROR',
  INVALID_TABLE: 'INVALID_TABLE',
  // Engine
  NODE_FAILED: 'NODE_FAILED',
  WORKER_CRASHED: 'WORKER_CRASHED',
  WORKER_CANCELLED: 'WORKER_CANCELLED',
  CACHE_INVALID: 'CACHE_INVALID',
  PORT_INCOMPATIBLE: 'PORT_INCOMPATIBLE',
  // CLI contract
  CLI_USAGE_ERROR: 'CLI_USAGE_ERROR',
  WORKFLOW_INVALID: 'WORKFLOW_INVALID',
  INPUT_NOT_FOUND: 'INPUT_NOT_FOUND',
  INPUT_PARSE_ERROR: 'INPUT_PARSE_ERROR',
  OUTPUT_WRITE_ERROR: 'OUTPUT_WRITE_ERROR',
  NODE_EXECUTION_FAILED: 'NODE_EXECUTION_FAILED',
  WORKER_FAILED: 'WORKER_FAILED',
  CUSTOM_NODE_INVALID: 'CUSTOM_NODE_INVALID',
});

const VALIDATION_CODES = new Set([
  ERROR_CODES.JSON_SYNTAX,
  ERROR_CODES.JSON_DEPTH_EXCEEDED,
  ERROR_CODES.JSON_TYPE,
  ERROR_CODES.UNSUPPORTED_SCHEMA_VERSION,
  ERROR_CODES.INVALID_SCHEMA,
  ERROR_CODES.UNSUPPORTED_MIGRATION,
  ERROR_CODES.DUPLICATE_NODE_ID,
  ERROR_CODES.DUPLICATE_EDGE_ID,
  ERROR_CODES.UNKNOWN_NODE_TYPE,
  ERROR_CODES.UNKNOWN_PORT,
  ERROR_CODES.DANGLING_EDGE,
  ERROR_CODES.PORT_TYPE_MISMATCH,
  ERROR_CODES.DUPLICATE_EDGE,
  ERROR_CODES.CYCLE_DETECTED,
  ERROR_CODES.UNKNOWN_PARAM,
  ERROR_CODES.MISSING_PARAM,
  ERROR_CODES.INVALID_PARAM,
  ERROR_CODES.DUPLICATE_NODE_MANIFEST,
  ERROR_CODES.INVALID_NODE_MANIFEST,
  ERROR_CODES.INVALID_ID,
  ERROR_CODES.INVALID_PORT_NAME,
  ERROR_CODES.CSV_ERROR,
  ERROR_CODES.INVALID_TABLE,
  ERROR_CODES.CLI_USAGE_ERROR,
  ERROR_CODES.WORKFLOW_INVALID,
  ERROR_CODES.INPUT_PARSE_ERROR,
  ERROR_CODES.CUSTOM_NODE_INVALID,
]);

const RUNTIME_CODES = new Set([
  ERROR_CODES.NODE_FAILED,
  ERROR_CODES.WORKER_CRASHED,
  ERROR_CODES.WORKER_CANCELLED,
  ERROR_CODES.CACHE_INVALID,
  ERROR_CODES.PORT_INCOMPATIBLE,
  ERROR_CODES.NODE_EXECUTION_FAILED,
  ERROR_CODES.WORKER_FAILED,
]);

const IO_CODES = new Set([
  ERROR_CODES.INPUT_NOT_FOUND,
  ERROR_CODES.OUTPUT_WRITE_ERROR,
]);

/** A structured workflow/engine failure with a stable code. */
export class WorkflowError extends Error {
  constructor(code, message, details = {}) {
    super(message);
    this.name = 'WorkflowError';
    this.code = code;
    this.details = details;
    if (details.path !== undefined) this.path = details.path;
    if (details.nodeId !== undefined) this.nodeId = details.nodeId;
  }

  /** The CLI exit status documented for this code. */
  get exitCode() {
    if (IO_CODES.has(this.code)) return 3;
    if (RUNTIME_CODES.has(this.code)) return 2;
    if (VALIDATION_CODES.has(this.code)) return 1;
    return 2;
  }

  toJSON() {
    return {
      code: this.code,
      message: this.message,
      ...(this.path === undefined ? {} : { path: this.path }),
      ...(this.nodeId === undefined ? {} : { nodeId: this.nodeId }),
      ...(Object.keys(this.details).length === 0 ? {} : { details: this.details }),
    };
  }
}

/** Construct a {@link WorkflowError}. */
export function workflowError(code, message, details) {
  return new WorkflowError(code, message, details);
}

/** Wrap an unknown thrown value as a WorkflowError with `fallback`. */
export function asWorkflowError(error, fallback = ERROR_CODES.NODE_FAILED) {
  if (error instanceof WorkflowError) return error;
  const message = error instanceof Error ? error.message : String(error);
  return new WorkflowError(fallback, message, {
    cause: error instanceof Error ? error.name : typeof error,
  });
}
