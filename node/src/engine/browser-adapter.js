// Browser adapter surface: the shared engine with the inline backend.
//
// A browser host can substitute its own Web Worker backend through the
// same Engine interface; the inline adapter is the deterministic
// reference used by parity tests and by browsers without worker
// support.

import { Engine } from './engine.js';

/** Create an engine that never imports Node-only modules. */
export function createBrowserEngine(settings = {}) {
  return new Engine({ ...settings, backend: 'inline' });
}

/** One-shot browser-form run (the parity counterpart of runWorkflow). */
export async function runInBrowser(workflow, inputs = {}, settings = {}) {
  return createBrowserEngine(settings).run(workflow, inputs);
}
