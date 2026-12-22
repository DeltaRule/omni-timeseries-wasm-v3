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
  theme: 'system',
  reduce_motion: false,
  backend: 'auto',
});

const ALIASES = {
  maxWorkers: 'max_workers',
  debounceMs: 'debounce_ms',
  previewMaxPoints: 'preview_max_points',
  workBudget: 'work_budget',
  reduceMotion: 'reduce_motion',
};

/** Merge partial settings with the defaults, accepting camelCase aliases. */
export function normalizeSettings(settings = {}) {
  const merged = { ...DEFAULT_ENGINE_SETTINGS };
  for (const [key, value] of Object.entries(settings ?? {})) {
    if (value === undefined) continue;
    merged[ALIASES[key] ?? key] = value;
  }
  validateSettings(merged);
  return merged;
}

/** Reject settings the engine cannot honour. */
export function validateSettings(settings) {
  const fail = (message) => {
    throw new Error(`engine settings: ${message}`);
  };
  if (typeof settings.timezone !== 'string' || settings.timezone.trim() === '') {
    fail('timezone must not be empty');
  }
  if (!Number.isInteger(settings.max_workers) || settings.max_workers < 1) {
    fail('max_workers must be at least 1');
  }
  if (!Number.isInteger(settings.preview_max_points) || settings.preview_max_points < 1) {
    fail('preview_max_points must be at least 1');
  }
  if (settings.work_budget !== null && settings.work_budget !== undefined && settings.work_budget <= 0) {
    fail('work_budget must be positive when set');
  }
  if (!['auto', 'inline', 'worker_threads'].includes(settings.backend)) {
    fail(`unknown backend ${settings.backend}`);
  }
  return settings;
}
