// worker_threads entry point: execute one built-in node job with the
// shared core executors. Only this Node adapter touches
// node:worker_threads.

import { parentPort } from 'node:worker_threads';
import { BUILTIN_EXECUTORS } from '../nodes/builtin.js';

parentPort.on('message', async (job) => {
  try {
    const executor = BUILTIN_EXECUTORS[job.nodeType];
    if (!executor) throw new Error(`no worker executor for ${job.nodeType}`);
    const context = {
      node: job.node,
      params: job.params ?? {},
      inputs: job.inputs ?? {},
      inputValues: job.inputValues ?? {},
      workflow: { raw_input: job.rawInput ?? null },
      settings: job.settings ?? {},
      sink: () => {},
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
