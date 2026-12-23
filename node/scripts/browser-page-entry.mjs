// Browser-side entry point for the real-browser parity run.
//
// Served by browser-playwright-runner.mjs from the package root, so the
// relative import resolves to /src/index.js over the local HTTP origin.
// The workflow and input fixture are embedded as JSON script tags by the
// runner; the result is published on window for Playwright to read.

import { canonicalJson, runInBrowser, serializePayload } from '../src/index.js';

try {
  const workflow = JSON.parse(document.getElementById('workflow').textContent);
  const input = JSON.parse(document.getElementById('input').textContent);
  const result = await runInBrowser(workflow, { raw0: input });
  if (result.status !== 'ok') throw new Error(JSON.stringify(result.errors));
  const ports = result.ports.map((item) => ({
    nodeId: item.nodeId,
    port: item.port,
    type: item.type ?? null,
    value: JSON.parse(canonicalJson(item.value)),
  }));
  const files = {};
  for (const item of result.ports) {
    for (const format of ['csv', 'tsv', 'json']) {
      files[`${item.nodeId}:${item.port}.${format}`] = serializePayload(item.value, format);
    }
  }
  window.__result = {
    outputs: JSON.parse(canonicalJson(result.outputs)),
    ports,
    files,
  };
} catch (error) {
  window.__error = error?.stack ?? String(error);
}
