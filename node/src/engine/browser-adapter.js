// Browser adapter surface: the shared engine with the inline backend.
//
// Inline execution is the browser backend: the Engine has no pluggable
// backend interface, and only Node adds the worker_threads adapter. The
// inline path is the deterministic reference used by parity tests.

import { Engine } from './engine.js';

/** Create an engine that never imports Node-only modules. */
export function createBrowserEngine(settings = {}) {
  return new Engine({ ...settings, backend: 'inline' });
}

/** One-shot browser-form run (the parity counterpart of runWorkflow). */
export async function runInBrowser(workflow, inputs = {}, settings = {}) {
  return createBrowserEngine(settings).run(workflow, inputs);
}
