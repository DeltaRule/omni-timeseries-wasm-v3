// worker_threads entry point: execute one built-in node job with the
// shared core executors. Only this Node adapter touches
// node:worker_threads.

import { parentPort } from 'node:worker_threads';
import '../nodes/builtin.js';
import { getExecutor } from '../registry.js';

parentPort.on('message', async (job) => {
  try {
    // The registry is the source of truth (the builtin module registers
    // the curated executors on import); reading it here keeps the worker
    // entry point consistent with the inline adapter.
    const executor = getExecutor(job.nodeType, job.version ?? 1);
    if (!executor) throw new Error(`no worker executor for ${job.nodeType}@${job.version ?? 1}`);
    // The worker context is the same NodeExecutionContext the inline
    // adapter builds: the full workflow document and engine settings,
    // not a partial stub. Output sinks never run in a worker (the
    // engine keeps Output-category nodes in-process), so `sink` is
    // absent rather than a silently-discarding no-op.
    const context = {
      node: job.node,
      params: job.params ?? {},
      inputs: job.inputs ?? {},
      inputValues: job.inputValues ?? {},
      workflow: job.workflow ?? { raw_input: job.rawInput ?? null },
      settings: job.settings ?? {},
      seed: job.seed,
    };
    const outputs = (await executor(context)) ?? {};
    parentPort.postMessage({ id: job.id, ok: true, outputs });
  } catch (error) {
    parentPort.postMessage({
      id: job.id,
      ok: false,
      code: error?.code ?? 'NODE_FAILED',
      message: error?.message ?? String(error),
      details: error?.details ?? {},
    });
  }
});
