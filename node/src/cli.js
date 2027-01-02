// omni-timeseries-workflow CLI.
//
// Commands: run, watch, validate, nodes list.
// Exit codes: 0 success, 1 validation/schema error, 2 runtime execution
// error, 3 I/O or environment error.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { createEngine } from './engine/engine.js';
import { listNodes, NODE_CATEGORIES } from './registry.js';
import { validateWorkflow } from './schema.js';
import { isTabularPayload, serializePayload, formatExtension } from './adapters.js';
import { isTabular } from './ports.js';
import { canonicalJson, decodeUtf8, parseJsonText } from './json.js';
import { ERROR_CODES, WorkflowError, asWorkflowError } from './errors.js';
import { watchWorkflow } from './watch.js';

const RUN_FLAGS = ['workflow', 'input', 'out', 'port', 'format', 'settings', 'json', 'help'];
const WATCH_FLAGS = ['workflow', 'input', 'out', 'debounce', 'port', 'format', 'settings', 'json', 'help'];
const VALIDATE_FLAGS = ['workflow', 'json', 'help'];
const NODES_FLAGS = ['category', 'search', 'json', 'help'];
const BOOLEAN_FLAGS = new Set(['json', 'help']);

function usage() {
  return [
    'omni-timeseries-workflow <command> [options]',
    '',
    'Commands:',
    '  run      --workflow <file> [--input name=path ...] [--out <dir>] [--port <id>]',
    '           [--format csv|tsv|json|all] [--settings <file>] [--json]',
    '  watch    --workflow <file> [--input name=path ...] [--out <dir>] [--debounce <ms>]',
    '  validate --workflow <file> [--json]',
    '  nodes list [--category <name>] [--search <text>] [--json]',
    '',
    'Exit codes: 0 success, 1 validation/schema error, 2 runtime error, 3 I/O error.',
  ].join('\n');
}

function usageError(message) {
  return new WorkflowError(ERROR_CODES.CLI_USAGE_ERROR, message);
}

function parseArgv(argv) {
  if (argv.length === 0) throw usageError('missing command');
  let command = argv[0];
  let rest = argv.slice(1);
  if (command === 'nodes') {
    if (rest[0] !== 'list') throw usageError('expected `nodes list`');
    command = 'nodes list';
    rest = rest.slice(1);
  }
  if (!['run', 'watch', 'validate', 'nodes list'].includes(command)) {
    throw usageError(`unknown command ${command}`);
  }
  const allowed =
    command === 'run'
      ? RUN_FLAGS
      : command === 'watch'
        ? WATCH_FLAGS
        : command === 'validate'
          ? VALIDATE_FLAGS
          : NODES_FLAGS;
  const flags = { input: [] };
  for (let index = 0; index < rest.length; index += 1) {
    const arg = rest[index];
    if (!arg.startsWith('--')) throw usageError(`unexpected argument ${arg}`);
    const name = arg.slice(2);
    if (!allowed.includes(name)) throw usageError(`unknown option --${name} for ${command}`);
    if (BOOLEAN_FLAGS.has(name)) {
      flags[name] = true;
      continue;
    }
    const value = rest[index + 1];
    if (value === undefined || value.startsWith('--')) throw usageError(`--${name} needs a value`);
    index += 1;
    if (name === 'input') flags.input.push(value);
    else flags[name] = value;
  }
  // --workflow is required by every command that reads one. Checking it
  // here keeps an omitted flag a usage error (exit 1) instead of letting
  // readFileSync(undefined) surface as an I/O error, and keeps `watch`
  // from waiting forever on a run that can never succeed.
  if (['run', 'watch', 'validate'].includes(command) && flags.workflow === undefined && !flags.help) {
    throw usageError(`${command} requires --workflow <file>`);
  }
  // stdin can only be consumed once: a workflow from '-' plus an input (or
  // settings) from '-' would make the second reader see EOF and fail with a
  // confusing parse error instead of a usage error.
  const stdinConsumers = [];
  if (flags.workflow === '-') stdinConsumers.push('--workflow');
  if (flags.settings === '-') stdinConsumers.push('--settings');
  for (const spec of flags.input) {
    const index = spec.indexOf('=');
    if (index > 0 && spec.slice(index + 1) === '-') stdinConsumers.push(`--input ${spec.slice(0, index)}`);
  }
  if (stdinConsumers.length > 1) {
    throw usageError(`stdin can only be read once, but ${stdinConsumers.join(' and ')} all use it`);
  }
  return { command, flags };
}

function makeLogger(flags, io) {
  const json = flags.json === true;
  return {
    json,
    log(entry) {
      if (json) io.stdout.write(`${JSON.stringify(entry)}\n`);
      else {
        const detail = entry.nodeId ? ` ${entry.nodeId} (${entry.nodeType ?? '?'})` : '';
        io.stderr.write(`[${entry.level}] ${entry.event}${detail}${entry.message ? `: ${entry.message}` : ''}\n`);
      }
    },
    result(value) {
      if (json) io.stdout.write(`${JSON.stringify(value)}\n`);
      else io.stdout.write(`${value.event ?? 'result'}\n`);
    },
    error(error) {
      const entry = {
        timestamp: new Date().toISOString(),
        level: 'error',
        event: 'error',
        ...error,
        code: error.code ?? ERROR_CODES.NODE_EXECUTION_FAILED,
        message: error.message ?? String(error),
      };
      if (json) io.stdout.write(`${JSON.stringify(entry)}\n`);
      else io.stderr.write(`[error] ${entry.code}: ${entry.message}\n`);
    },
  };
}

function readFileOrThrow(file, what) {
  try {
    // `-` is the conventional stdin spelling for piped workflows,
    // settings and --input values.
    return file === '-' ? readFileSync(0) : readFileSync(file);
  } catch (error) {
    throw new WorkflowError(ERROR_CODES.INPUT_NOT_FOUND, `cannot read ${what} ${file}: ${error.message}`, {
      path: file,
    });
  }
}

function parseInputs(specs) {
  // Input names are user-controlled (`--input __proto__=...`): a
  // null-prototype map keeps every name an ordinary key.
  const inputs = Object.create(null);
  for (const spec of specs) {
    const index = spec.indexOf('=');
    if (index <= 0) throw usageError(`--input expects name=path, got ${spec}`);
    const name = spec.slice(0, index);
    const file = spec.slice(index + 1);
    if (file === '') throw usageError(`--input ${name}= needs a path`);
    inputs[name] = readFileOrThrow(file, 'input');
  }
  return inputs;
}

function readSettings(file) {
  if (!file) return {};
  const bytes = readFileOrThrow(file, 'settings');
  let text;
  try {
    text = decodeUtf8(bytes);
  } catch (error) {
    throw new WorkflowError(
      ERROR_CODES.CLI_USAGE_ERROR,
      `settings ${file} is not valid UTF-8: ${error.message}`,
    );
  }
  let value;
  try {
    // The strict foundation parser keeps u64 seeds exact (bigint), the
    // same way workflow files are parsed.
    value = parseJsonText(text);
  } catch (error) {
    throw new WorkflowError(ERROR_CODES.CLI_USAGE_ERROR, `invalid settings JSON ${file}: ${error.message}`);
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new WorkflowError(ERROR_CODES.CLI_USAGE_ERROR, `settings ${file} must be a JSON object`);
  }
  return value;
}

const PRESERVED_NODE_CODES = new Set([
  'STATS_UNSUPPORTED',
  'BACKTEST_MISMATCH',
  'DECOMPOSE_INVALID_PERIOD',
  'ANOMALY_THRESHOLD_INVALID',
  'CHART_COLUMN_MISSING',
  'DOWNLOAD_FORMAT_INVALID',
  'ASSERTION_FAILED',
  'RAW_NODE_GENERATION_FAILED',
  'WASM_EXPORT_NOT_FOUND',
  // QA ticket error codes that must surface exactly.
  'INPUT_TOO_LARGE',
  'MISSING_FUTURE_EXOG',
  'FREQUENCY_MISMATCH',
  'CYCLE_DETECTED',
  'PORT_INCOMPATIBLE',
  'PORT_TYPE_MISMATCH',
]);

function cliCodeFor(code) {
  if (code === 'WORKER_FAILED' || code === 'WORKER_CRASHED' || code === 'WORKER_CANCELLED') return ERROR_CODES.WORKER_FAILED;
  if (code === 'NODE_FAILED' || code === 'NODE_EXECUTION_FAILED') return ERROR_CODES.NODE_EXECUTION_FAILED;
  if (code === 'INVALID_TABLE' || code === 'CSV_ERROR' || code === 'JSON_SYNTAX') return ERROR_CODES.INPUT_PARSE_ERROR;
  // Preserve the documented CLI codes: a usage error is not a workflow error.
  if (
    code === 'INPUT_NOT_FOUND' ||
    code === 'INPUT_PARSE_ERROR' ||
    code === 'OUTPUT_WRITE_ERROR' ||
    code === 'CLI_USAGE_ERROR' ||
    code === 'CUSTOM_NODE_INVALID'
  ) {
    return code;
  }
  // Preserve ticket-specified node error codes so CLI surfaces exact failures.
  if (PRESERVED_NODE_CODES.has(code)) return code;
  return ERROR_CODES.WORKFLOW_INVALID;
}

function exitCodeForCliCode(code) {
  if (code === 'INPUT_NOT_FOUND' || code === 'OUTPUT_WRITE_ERROR') return 3;
  if (
    code === 'WORKFLOW_INVALID' || code === 'INPUT_PARSE_ERROR' || code === 'CLI_USAGE_ERROR' || code === 'CUSTOM_NODE_INVALID' ||
    code === 'CYCLE_DETECTED' || code === 'PORT_INCOMPATIBLE' || code === 'PORT_TYPE_MISMATCH'
  ) return 1;
  return 2;
}

function selectPorts(result, selector) {
  if (!selector) return result.ports;
  let selected;
  // Exact names win over the node:port split: node ids may contain ':'.
  const byPort = result.ports.filter((item) => item.port === selector);
  const byNode = result.ports.filter((item) => item.nodeId === selector);
  if (byPort.length > 0) {
    selected = byPort;
  } else if (byNode.length > 0) {
    selected = byNode;
  } else if (selector.includes(':')) {
    const split = selector.lastIndexOf(':');
    const nodeId = selector.slice(0, split);
    const port = selector.slice(split + 1);
    if (nodeId === '' || port === '') {
      throw usageError('--port expects <nodeId>:<portId> or a port/node id');
    }
    selected = result.ports.filter((item) => item.nodeId === nodeId && item.port === port);
  } else {
    selected = [];
  }
  if (selected.length === 0) {
    throw new WorkflowError(ERROR_CODES.CLI_USAGE_ERROR, `--port ${selector} matched no output port`);
  }
  if (selected.length > 1) {
    throw new WorkflowError(
      ERROR_CODES.CLI_USAGE_ERROR,
      `--port ${selector} matched ${selected.length} ports; use --port <nodeId>:<portId>`,
    );
  }
  return selected;
}

const OUTPUT_FORMATS = ['auto', 'csv', 'tsv', 'json', 'all'];

// Output path segments come from workflow ids and port names. Ids may
// contain ':' (legal on POSIX but not Windows), ports may be reserved
// device names or end in a dot, and a node literally named "." or ".."
// must never escape --out. Percent-encode everything Windows rejects
// (plus '%' itself, so encoding stays reversible) and neutralise
// trailing dots/spaces and reserved device names.
const WINDOWS_RESERVED = /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i;
const UNSAFE_SEGMENT = /[%<>:"/\\|?*\u0000-\u001f]/;

function escapeSegmentChar(char) {
  return [...new TextEncoder().encode(char)]
    .map((byte) => `%${byte.toString(16).toUpperCase().padStart(2, '0')}`)
    .join('');
}

function safeSegment(value) {
  let text = '';
  for (const char of String(value)) {
    text += UNSAFE_SEGMENT.test(char) ? escapeSegmentChar(char) : char;
  }
  // Windows silently strips trailing dots and spaces from a component.
  text = text.replace(/[. ]+$/, (match) => [...match].map(escapeSegmentChar).join(''));
  if (text === '') text = '%00';
  if (WINDOWS_RESERVED.test(text)) {
    const chars = [...text];
    text = escapeSegmentChar(chars[0]) + chars.slice(1).join('');
  }
  return text;
}

function outputPath(outDir, ...segments) {
  const file = path.join(outDir, ...segments.map(safeSegment));
  const relative = path.relative(outDir, file);
  if (relative === '' || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
    throw new WorkflowError(ERROR_CODES.OUTPUT_WRITE_ERROR, `refusing to write outside ${outDir}: ${file}`, {
      path: file,
    });
  }
  return file;
}

function validateFormat(flags) {
  const requested = flags.format ?? 'auto';
  if (!OUTPUT_FORMATS.includes(requested)) {
    throw usageError(`--format must be csv, tsv, json or all (got ${requested})`);
  }
  return requested;
}

function isDownloadPayload(value) {
  return !!(value && typeof value === 'object' && !Array.isArray(value) && value.kind === 'Download' && typeof value.content === 'string');
}

function writeDownloadPayload(outDir, sink, written) {
  const v = sink.value;
  const format = ['csv', 'tsv', 'json'].includes(String(v.format).toLowerCase()) ? String(v.format).toLowerCase() : 'json';
  const baseName = typeof v.fileName === 'string' && v.fileName.trim() ? v.fileName.trim() : (typeof v.filename === 'string' && v.filename.trim() ? v.filename.trim() : 'download');
  const ext = formatExtension(format);
  const lower = baseName.toLowerCase();
  const fileName = lower.endsWith(`.${ext}`) ? baseName : `${baseName}.${ext}`;
  const file = outputPath(outDir, sink.nodeId, fileName);
  try {
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, v.content, 'utf8');
  } catch (error) {
    throw new WorkflowError(ERROR_CODES.OUTPUT_WRITE_ERROR, `cannot write ${file}: ${error.message}`, {
      path: file,
    });
  }
  written.push({ nodeId: sink.nodeId, port: 'download', format, file });
}

function writeOutputs(result, flags) {
  const outDir = path.resolve(flags.out ?? 'omni-out');
  const selector = flags.port;
  const requested = validateFormat(flags);
  const written = [];
  const sinkDownloadNodeIds = new Set();
  if (!selector) {
    for (const sink of result.sinks) {
      if (isDownloadPayload(sink.value)) sinkDownloadNodeIds.add(sink.nodeId);
    }
  }
  for (const item of selectPorts(result, selector)) {
    // A Download node may emit via sink (CLI auto-write with fileName/format)
    // and also expose the same payload as an output port. When the sink was
    // written, skip the generic port file to avoid double-writing.
    if (!selector && sinkDownloadNodeIds.has(item.nodeId) && isDownloadPayload(item.value)) {
      continue;
    }
    const formats =
      requested === 'all'
        ? ['csv', 'tsv', 'json']
        : requested === 'auto'
          ? (item.type ? isTabular(item.type) : isTabularPayload(item.value))
            ? ['csv']
            : ['json']
          : [requested];
    for (const format of formats) {
      const extension = formatExtension(format);
      // outputPath() encodes every segment; encoding the port here too
      // would escape the escapes.
      const portFile = `${item.port}.${extension}`;
      const file = selector ? outputPath(outDir, portFile) : outputPath(outDir, item.nodeId, portFile);
      try {
        mkdirSync(path.dirname(file), { recursive: true });
        writeFileSync(file, serializePayload(item.value, format), 'utf8');
      } catch (error) {
        throw new WorkflowError(ERROR_CODES.OUTPUT_WRITE_ERROR, `cannot write ${file}: ${error.message}`, {
          path: file,
        });
      }
      written.push({ nodeId: item.nodeId, port: item.port, format, file });
    }
  }
  if (!selector) {
    for (const sink of result.sinks) {
      if (isDownloadPayload(sink.value)) {
        writeDownloadPayload(outDir, sink, written);
      } else {
        const file = outputPath(outDir, sink.nodeId, 'value.json');
        try {
          mkdirSync(path.dirname(file), { recursive: true });
          writeFileSync(file, `${canonicalJson(sink.value)}\n`, 'utf8');
        } catch (error) {
          throw new WorkflowError(ERROR_CODES.OUTPUT_WRITE_ERROR, `cannot write ${file}: ${error.message}`, {
            path: file,
          });
        }
        written.push({ nodeId: sink.nodeId, port: 'value', format: 'json', file });
      }
    }
  }
  return written;
}

async function executeRun(flags, logger, options = {}) {
  // Reject a bad --format before spending a run on it.
  validateFormat(flags);
  const workflow = readFileOrThrow(flags.workflow, 'workflow');
  const inputs = parseInputs(flags.input);
  const settings = { ...readSettings(flags.settings), onLog: options.onLog };
  if (options.backend) settings.backend = options.backend;
  // watch passes its abort signal through so an in-flight run stops when
  // the watch does instead of finishing first.
  if (options.signal) settings.signal = options.signal;
  const engine = createEngine(settings);
  const result = await engine.run(workflow, inputs);
  if (result.status !== 'ok') {
    let exitCode = 0;
    for (const entry of result.errors) {
      const code = cliCodeFor(entry.code);
      // 3 (I/O) dominates 2 (runtime), which dominates 1 (validation).
      exitCode = Math.max(exitCode, exitCodeForCliCode(code));
      logger.error({ code, message: entry.message, nodeId: entry.nodeId });
    }
    return { result, written: [], exitCode: exitCode || 2 };
  }
  const written = writeOutputs(result, flags);
  logger.result({
    timestamp: new Date().toISOString(),
    level: 'info',
    event: 'run_result',
    status: result.status,
    outputs: written.map((item) => ({
      nodeId: item.nodeId,
      port: item.port,
      format: item.format,
      file: item.file,
    })),
    cache: result.cache,
  });
  return { result, written, exitCode: 0 };
}

async function commandRun(flags, io) {
  const logger = makeLogger(flags, io);
  try {
    const { result, written, exitCode } = await executeRun(flags, logger, {
      onLog: (entry) => logger.log(entry),
    });
    if (exitCode !== 0) return exitCode;
    if (!logger.json) {
      for (const file of written) io.stdout.write(`${file.file}\n`);
    }
    return result.status === 'ok' ? 0 : 2;
  } catch (error) {
    const wrapped = asWorkflowError(error, ERROR_CODES.WORKFLOW_INVALID);
    logger.error({ code: cliCodeFor(wrapped.code), message: wrapped.message });
    return wrapped.exitCode ?? 1;
  }
}

async function commandValidate(flags, io) {
  const logger = makeLogger(flags, io);
  try {
    const workflow = readFileOrThrow(flags.workflow, 'workflow');
    const result = validateWorkflow(workflow);
    const report = { valid: result.valid, errors: result.errors };
    if (flags.json) io.stdout.write(`${JSON.stringify(report)}\n`);
    else if (result.valid) io.stdout.write('workflow is valid\n');
    else for (const entry of result.errors) io.stderr.write(`${entry.code} at ${entry.path}: ${entry.message}\n`);
    return result.valid ? 0 : 1;
  } catch (error) {
    const wrapped = asWorkflowError(error, ERROR_CODES.WORKFLOW_INVALID);
    logger.error({ code: cliCodeFor(wrapped.code), message: wrapped.message });
    return wrapped.exitCode ?? 1;
  }
}

function commandNodes(flags, io) {
  const manifests = listNodes({ category: flags.category, search: flags.search });
  if (flags.json) {
    io.stdout.write(`${JSON.stringify(manifests)}\n`);
    return 0;
  }
  if (manifests.length === 0) {
    io.stdout.write('no nodes matched\n');
    return 0;
  }
  for (const manifest of manifests) {
    io.stdout.write(`${manifest.name}\t${manifest.category}\tv${manifest.version}\t${manifest.description}\n`);
  }
  return 0;
}

// Map a watch run's failure back onto a documented error code so an
// initial failure stops the watch with the same code and status as a
// one-shot run. The run's own errors are authoritative (exit 3 dominates 2,
// which dominates 1); the exit status is only the fallback.
function watchFailure(outcome) {
  const codes = (outcome.result?.errors ?? []).map((entry) => cliCodeFor(entry.code));
  let code;
  let exitCode = 0;
  for (const candidate of codes) {
    const candidateExit = exitCodeForCliCode(candidate);
    if (candidateExit > exitCode) {
      exitCode = candidateExit;
      code = candidate;
    }
  }
  if (code === undefined) {
    code =
      outcome.exitCode === 3
        ? ERROR_CODES.OUTPUT_WRITE_ERROR
        : outcome.exitCode === 2
          ? ERROR_CODES.NODE_EXECUTION_FAILED
          : ERROR_CODES.WORKFLOW_INVALID;
  }
  const error = new WorkflowError(code, `initial watch run exited with code ${outcome.exitCode}`);
  error.reported = true;
  return error;
}

async function commandWatch(flags, io) {
  const logger = makeLogger(flags, io);
  // Validate the raw flag before coercing: Number('') is 0, which would
  // silently accept an empty or whitespace value as a valid debounce.
  let explicitDebounce;
  if (flags.debounce !== undefined) {
    if (!/^\d+$/.test(flags.debounce)) {
      logger.error(usageError('--debounce must be a non-negative integer'));
      return 1;
    }
    explicitDebounce = Number(flags.debounce);
    if (!Number.isSafeInteger(explicitDebounce)) {
      logger.error(usageError('--debounce must be a non-negative integer'));
      return 1;
    }
  }
  // Preflight the workflow before installing watchers: a missing or
  // invalid file must exit with its documented status, never leave the
  // command waiting forever for a run that cannot succeed.
  let configuredDebounce;
  try {
    if (flags.workflow === '-') throw usageError('watch needs a workflow file, not stdin');
    // Every rerun re-reads inputs and settings. A `-` path would consume
    // stdin on the first run and then see EOF, so reject it up front
    // instead of misbehaving on the second run.
    for (const spec of flags.input) {
      const index = spec.indexOf('=');
      if (index > 0 && spec.slice(index + 1) === '-') {
        throw usageError('watch cannot read --input from stdin; give a file path');
      }
    }
    if (flags.settings === '-') throw usageError('watch needs a settings file, not stdin');
    const workflow = readFileOrThrow(flags.workflow, 'workflow');
    const validation = validateWorkflow(workflow);
    if (!validation.valid) {
      for (const entry of validation.errors) {
        // Same documented CLI code as a one-shot run: foundation details such
        // as UNKNOWN_NODE_TYPE are not part of the CLI error contract.
        logger.error({ code: cliCodeFor(entry.code), message: `${entry.path}: ${entry.message}` });
      }
      return 1;
    }
    // --settings participates in watch: its file is watched and its
    // debounce_ms is the default when --debounce is absent.
    configuredDebounce = readSettings(flags.settings).debounce_ms;
  } catch (error) {
    const wrapped = asWorkflowError(error, ERROR_CODES.WORKFLOW_INVALID);
    logger.error({ code: cliCodeFor(wrapped.code), message: wrapped.message });
    return wrapped.exitCode ?? 1;
  }
  // Tests inject an AbortSignal; the real CLI stops on SIGINT/SIGTERM.
  const controller = io.signal ? null : new AbortController();
  const signal = io.signal ?? controller.signal;
  const stop = () => controller?.abort();
  if (controller) {
    process.once('SIGINT', stop);
    process.once('SIGTERM', stop);
  }
  try {
    const inputFiles = flags.input
      .map((spec) => spec.slice(spec.indexOf('=') + 1))
      .filter((file) => file !== '-');
    const files = [
      flags.workflow,
      ...(flags.settings && flags.settings !== '-' ? [flags.settings] : []),
      ...inputFiles,
    ];
    await watchWorkflow({
      files,
      debounceMs: explicitDebounce ?? configuredDebounce ?? 300,
      signal,
      run: async (reason, runSignal) => {
        let outcome;
        try {
          outcome = await executeRun(flags, logger, {
            onLog: (entry) => logger.log(entry),
            signal: runSignal,
          });
        } catch (error) {
          // A cancelled run is a normal watch shutdown, not a failure.
          if (runSignal?.aborted) return;
          // A later change may be a half-written file: report it and keep
          // watching. The initial run has already been preflighted, so a
          // failure there is fatal.
          if (reason === 'initial') throw error;
          const wrapped = asWorkflowError(error);
          logger.error({ code: cliCodeFor(wrapped.code ?? ERROR_CODES.WORKFLOW_INVALID), message: wrapped.message });
          return;
        }
        if (reason === 'initial' && outcome.exitCode !== 0 && !runSignal?.aborted) {
          throw watchFailure(outcome);
        }
      },
    });
    return 0;
  } catch (error) {
    const wrapped = asWorkflowError(error, ERROR_CODES.WORKFLOW_INVALID);
    if (!wrapped.reported) {
      logger.error({ code: cliCodeFor(wrapped.code), message: wrapped.message });
    }
    return wrapped.exitCode ?? 1;
  } finally {
    if (controller) {
      process.removeListener('SIGINT', stop);
      process.removeListener('SIGTERM', stop);
    }
  }
}

// A consumer that stops reading (`... | head`) closes the pipe: writing
// then raises EPIPE. That is a normal end of output, not a crash.
function guardStream(stream) {
  return {
    write(chunk) {
      try {
        return stream.write(chunk);
      } catch (error) {
        if (error?.code === 'EPIPE') return false;
        throw error;
      }
    },
  };
}

/**
 * Run the CLI and return its exit code. `io` defaults to the process
 * streams; tests pass in-memory streams.
 */
export async function main(argv, io = {}) {
  io = { stdout: process.stdout, stderr: process.stderr, ...io };
  io = { ...io, stdout: guardStream(io.stdout), stderr: guardStream(io.stderr) };
  if (argv[0] === '--help' || argv[0] === '-h') {
    io.stdout.write(`${usage()}\n`);
    return 0;
  }
  let parsed;
  try {
    parsed = parseArgv(argv);
  } catch (error) {
    const json = argv.includes('--json');
    const logger = makeLogger({ json }, io);
    logger.error(error);
    return error.exitCode ?? 1;
  }
  const { command, flags } = parsed;
  if (flags.help) {
    io.stdout.write(`${usage()}\n`);
    return 0;
  }
  if (command === 'run') return commandRun(flags, io);
  if (command === 'watch') return commandWatch(flags, io);
  if (command === 'validate') return commandValidate(flags, io);
  return commandNodes(flags, io);
}

export { usage, parseArgv, readSettings, NODE_CATEGORIES };
