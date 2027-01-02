// Engine settings and their documented defaults (mirrors the Rust
// engine): UTC timezone, seed 42, two workers, 300 ms debounce, 2000
// preview points, no global work budget, system theme, motion enabled.
// A caller overrides only what it needs.

export const DEFAULT_ENGINE_SETTINGS = Object.freeze({
  timezone: 'UTC',
  seed: 42,
  max_workers: 2,
  debounce_ms: 300,
  preview_max_points: 2000,
  work_budget: null,
  // A worker job that runs longer than this is failed as WORKER_FAILED.
  // 0 disables the timeout (useful for very large jobs and tests).
  worker_timeout_ms: 60_000,
  theme: 'system',
  reduce_motion: false,
  backend: 'auto',
  limits: null,
});

const ALIASES = {
  maxWorkers: 'max_workers',
  debounceMs: 'debounce_ms',
  previewMaxPoints: 'preview_max_points',
  workBudget: 'work_budget',
  workerTimeoutMs: 'worker_timeout_ms',
  reduceMotion: 'reduce_motion',
  maxRows: 'max_rows',
};

// Settings that are not part of the JSON-facing EngineSettings document
// but are accepted programmatically (the engine consumes them directly).
const CALLBACK_KEYS = ['clock', 'onLog', 'signal'];
const KNOWN_KEYS = new Set([...Object.keys(DEFAULT_ENGINE_SETTINGS), ...CALLBACK_KEYS, 'max_rows']);

/** Merge partial settings with the defaults, accepting camelCase aliases. */
export function normalizeSettings(settings = {}) {
  if (settings === null || settings === undefined) settings = {};
  if (typeof settings !== 'object' || Array.isArray(settings)) {
    throw new Error('engine settings: expected an object');
  }
  // Settings come from user JSON: a null prototype keeps a key such as
  // `__proto__` an ordinary own property instead of changing the result's
  // prototype.
  const merged = Object.assign(Object.create(null), DEFAULT_ENGINE_SETTINGS);
  for (const [key, value] of Object.entries(settings)) {
    if (value === undefined) continue;
    // hasOwnProperty keeps a user key such as `__proto__` from resolving
    // to an inherited property of ALIASES.
    const name = Object.prototype.hasOwnProperty.call(ALIASES, key) ? ALIASES[key] : key;
    if (!KNOWN_KEYS.has(name)) throw new Error(`engine settings: unknown setting ${key}`);
    merged[name] = value;
  }
  validateSettings(merged);
  return merged;
}

const U64_MAX = 0xffffffffffffffffn;

export function isU64(value) {
  if (typeof value === 'bigint') return value >= 0n && value <= U64_MAX;
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && BigInt(value) <= U64_MAX;
}

/** Reject settings the engine cannot honour (every documented field is checked). */
export function validateSettings(settings) {
  const fail = (message) => {
    throw new Error(`engine settings: ${message}`);
  };
  for (const key of Object.keys(settings ?? {})) {
    if (!KNOWN_KEYS.has(key)) fail(`unknown setting ${key}`);
  }
  if (typeof settings.timezone !== 'string' || settings.timezone.trim() === '') {
    fail('timezone must not be empty');
  }
  if (!isU64(settings.seed)) {
    fail('seed must be an unsigned 64-bit integer');
  }
  if (!Number.isInteger(settings.max_workers) || settings.max_workers < 1) {
    fail('max_workers must be at least 1');
  }
  if (!Number.isInteger(settings.debounce_ms) || settings.debounce_ms < 0) {
    fail('debounce_ms must be a non-negative integer');
  }
  if (!Number.isInteger(settings.preview_max_points) || settings.preview_max_points < 1) {
    fail('preview_max_points must be at least 1');
  }
  if (settings.work_budget !== null && settings.work_budget !== undefined) {
    if (!Number.isInteger(settings.work_budget) || settings.work_budget <= 0) {
      fail('work_budget must be a positive integer when set');
    }
  }
  if (!Number.isInteger(settings.worker_timeout_ms) || settings.worker_timeout_ms < 0) {
    fail('worker_timeout_ms must be a non-negative integer (0 disables the timeout)');
  }
  if (!['system', 'light', 'dark'].includes(settings.theme)) {
    fail(`unknown theme ${settings.theme}`);
  }
  if (typeof settings.reduce_motion !== 'boolean') {
    fail('reduce_motion must be a boolean');
  }
  if (!['auto', 'inline', 'worker_threads'].includes(settings.backend)) {
    fail(`unknown backend ${settings.backend}`);
  }
  if (settings.clock !== undefined && typeof settings.clock !== 'function') {
    fail('clock must be a function');
  }
  if (settings.onLog !== undefined && typeof settings.onLog !== 'function') {
    fail('onLog must be a function');
  }
  if (settings.signal !== undefined && settings.signal !== null) {
    const signal = settings.signal;
    if (
      typeof signal !== 'object' ||
      typeof signal.aborted !== 'boolean' ||
      typeof signal.addEventListener !== 'function' ||
      typeof signal.removeEventListener !== 'function'
    ) {
      fail('signal must be an AbortSignal');
    }
  }
  if (settings.limits !== null && settings.limits !== undefined) {
    if (typeof settings.limits !== 'object' || Array.isArray(settings.limits)) {
      fail('limits must be an object when set');
    }
    const mr = settings.limits.maxRows ?? settings.limits.max_rows;
    if (mr !== undefined && (!Number.isInteger(mr) || mr < 1)) {
      fail('limits.maxRows must be a positive integer when set');
    }
  }
  if (settings.max_rows !== undefined && settings.max_rows !== null) {
    if (!Number.isInteger(settings.max_rows) || settings.max_rows < 1) {
      fail('max_rows must be a positive integer when set');
    }
  }
  return settings;
}
