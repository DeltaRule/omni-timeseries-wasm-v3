// Shared fixtures for the Node package tests.

import { mkdtempSync, writeFileSync, mkdirSync } from 'node:fs';
import { spawn } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const CLI = path.join(PACKAGE_ROOT, 'bin', 'omni-timeseries-workflow.js');

export function tempDir(prefix = 'omni-test-') {
  return mkdtempSync(path.join(os.tmpdir(), prefix));
}

export function writeFile(file, content) {
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, content);
  return file;
}

export const MULTI_SERIES_CSV = [
  'timestamp,series_id,value',
  '0,alpha,1',
  '1000,alpha,2',
  '2000,alpha,4',
  '3000,alpha,7',
  '4000,alpha,11',
  '5000,alpha,16',
  '0,beta,10',
  '1000,beta,9',
  '2000,beta,12',
  '3000,beta,8',
  '4000,beta,15',
  '5000,beta,14',
].join('\n');

export function rawInput(id = 'raw0', name = 'multi-series.csv', mediaType = 'text/csv') {
  return { id, name, media_type: mediaType, path: null, sha256: null };
}

export function baseWorkflow(overrides = {}) {
  return {
    schema_version: 1,
    id: 'wf_test',
    name: 'test workflow',
    seed: 0,
    created_at_ms: 0,
    nodes: [],
    edges: [],
    outputs: [],
    raw_input: rawInput(),
    metadata: {},
    ...overrides,
  };
}

/** A multi-series workflow exercising transforms, a model, a forecast and conversions. */
export function multiSeriesWorkflow() {
  return baseWorkflow({
    id: 'wf_multi_series',
    name: 'multi-series parity',
    nodes: [
      { id: 'n0', kind: 'input.timeseries', params: {}, position: null },
      { id: 'n1', kind: 'transform.rolling_mean', params: { window_ms: 2000, min_periods: 1 }, position: null },
      { id: 'n2', kind: 'transform.difference', params: { order: 1 }, position: null },
      { id: 'n3', kind: 'model.ar', params: { order: 1 }, position: null },
      { id: 'n4', kind: 'forecast.ar', params: { horizon: 2 }, position: null },
      { id: 'n5', kind: 'convert.timeseries_to_table', params: {}, position: null },
      { id: 'n6', kind: 'convert.timeseries_to_table', params: {}, position: null },
      { id: 'n7', kind: 'metrics.summary', params: {}, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'n0', port: 'series' }, to: { node: 'n1', port: 'series' } },
      { id: 'e1', from: { node: 'n0', port: 'series' }, to: { node: 'n2', port: 'series' } },
      { id: 'e2', from: { node: 'n1', port: 'series' }, to: { node: 'n3', port: 'series' } },
      { id: 'e3', from: { node: 'n3', port: 'model' }, to: { node: 'n4', port: 'model' } },
      { id: 'e4', from: { node: 'n0', port: 'series' }, to: { node: 'n4', port: 'series' } },
      { id: 'e5', from: { node: 'n1', port: 'series' }, to: { node: 'n5', port: 'series' } },
      { id: 'e6', from: { node: 'n2', port: 'series' }, to: { node: 'n6', port: 'series' } },
      { id: 'e7', from: { node: 'n4', port: 'metrics' }, to: { node: 'n7', port: 'metrics' } },
    ],
    outputs: [{ name: 'rolling', node: 'n1', port: 'series' }],
  });
}

/** Spawn the CLI and collect output; resolves with {status, stdout, stderr}. */
export function spawnCli(args, options = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [CLI, ...args], {
      cwd: options.cwd ?? PACKAGE_ROOT,
      env: process.env,
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => {
      stdout += chunk;
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk;
    });
    child.on('error', reject);
    child.on('close', (status, signal) => resolve({ status, signal, stdout, stderr }));
    if (options.stdin !== undefined) child.stdin.end(options.stdin);
    else child.stdin.end();
  });
}

/** Spawn a long-running CLI and expose lines as they arrive. */
export function spawnCliStream(args, options = {}) {
  const child = spawn(process.execPath, [CLI, ...args], {
    cwd: options.cwd ?? PACKAGE_ROOT,
    env: process.env,
  });
  const lines = [];
  const waiters = [];
  let buffer = '';
  child.stdout.on('data', (chunk) => {
    buffer += chunk;
    let index;
    while ((index = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + 1);
      lines.push(line);
      for (const waiter of waiters.splice(0)) waiter();
    }
  });
  const waitForLine = (predicate, timeoutMs = 8000) =>
    new Promise((resolve, reject) => {
      const check = () => {
        const found = lines.find(predicate);
        if (found) {
          clearTimeout(timer);
          resolve(found);
          return true;
        }
        return false;
      };
      if (check()) return;
      const timer = setTimeout(() => {
        reject(new Error(`timed out waiting for CLI output; got:\n${lines.join('\n')}`));
      }, timeoutMs);
      const waiter = () => {
        if (!check()) waiters.push(waiter);
      };
      waiters.push(waiter);
    });
  const exited = new Promise((resolve, reject) => {
    child.on('error', reject);
    child.on('close', (status, signal) => resolve({ status, signal }));
  });
  return { child, lines, waitForLine, exited };
}
