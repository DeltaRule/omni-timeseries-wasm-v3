// Browser-host parity runner.
//
// Loads the package's browser entry point into an isolated JS realm that
// has only web-platform globals (no process, Buffer, require, module or
// Node filesystem access) and runs the canonical multi-series fixture
// there. The parent test compares this canonical output with the Node
// worker_threads run.
//
// This is the closest thing to a browser without a browser binary: the
// shared core executes with browser-provided globals only, which is
// exactly what the package promises. vm modules are behind
// --experimental-vm-modules, so the test spawns this file with that flag.

import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PACKAGE_ROOT = path.resolve(HERE, '..');
const [workflowFile, inputFile] = process.argv.slice(2);
if (!workflowFile || !inputFile) {
  console.error('usage: browser-host-runner.mjs <workflow.json> <input.csv>');
  process.exit(2);
}
const workflowText = readFileSync(workflowFile, 'utf8');
const inputText = readFileSync(inputFile, 'utf8');

// A browser realm: web APIs only. Deliberately no process, Buffer,
// require, module, __dirname or filesystem access.
const context = vm.createContext({
  console,
  TextEncoder,
  TextDecoder,
  WebAssembly,
  atob,
  setTimeout,
  clearTimeout,
  AbortController,
  AbortSignal,
});
// structuredClone must create objects in *this* realm: callers check
// plain-object prototypes, which a host-realm clone would fail.
// A browser-shaped structured clone: primitives (including bigint),
// arrays, typed arrays and plain objects; symbol-keyed annotations are
// dropped exactly as the real algorithm drops them.
new vm.Script(`globalThis.structuredClone = (value) => {
  if (value === null || typeof value !== 'object') return value;
  if (value instanceof Uint8Array) return new Uint8Array(value);
  if (Array.isArray(value)) return value.map(globalThis.structuredClone);
  const output = {};
  for (const [key, item] of Object.entries(value)) output[key] = globalThis.structuredClone(item);
  return output;
};`).runInContext(context);
const probe = new vm.Script('({process: typeof process, Buffer: typeof Buffer, require: typeof require})').runInContext(
  context,
);
if (probe.process !== 'undefined' || probe.Buffer !== 'undefined' || probe.require !== 'undefined') {
  throw new Error(`browser realm leaked Node globals: ${JSON.stringify(probe)}`);
}

// Preload every shipped module so the linker can stay synchronous:
// Node's vm module linker is happiest when the whole graph is available
// up front, and the package has no dynamic imports on the browser path.
const sources = new Map();
function collect(directory) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) collect(full);
    else if (entry.isFile() && entry.name.endsWith('.js')) {
      sources.set(pathToFileURL(full).href, readFileSync(full, 'utf8'));
    }
  }
}
collect(path.join(PACKAGE_ROOT, 'src'));

const modules = new Map();
function moduleFor(identifier) {
  if (modules.has(identifier)) return modules.get(identifier);
  const source = sources.get(identifier);
  if (source === undefined) throw new Error(`browser realm cannot resolve ${identifier}`);
  const module = new vm.SourceTextModule(source, {
    context,
    identifier,
    initializeImportMeta(meta) {
      meta.url = identifier;
    },
  });
  modules.set(identifier, module);
  return module;
}

const entry = moduleFor(pathToFileURL(path.join(PACKAGE_ROOT, 'src', 'index.js')).href);
await entry.link((specifier, referencing) => moduleFor(new URL(specifier, referencing.identifier).href));
await entry.evaluate();
const api = entry.namespace;

// The realm must genuinely behave like a browser: the Node-only backend
// has to be rejected, not silently available through a leaked global.
let nodeBackendRejected = false;
try {
  await api.runWorkflow(workflowText, { raw0: inputText }, { backend: 'worker_threads' });
} catch (error) {
  nodeBackendRejected = /only available in Node\.js/.test(error.message);
}
if (!nodeBackendRejected) {
  console.error('browser realm unexpectedly accepted the worker_threads backend');
  process.exit(1);
}

const result = await api.runInBrowser(workflowText, { raw0: inputText });
if (result.status !== 'ok') {
  console.error(JSON.stringify(result.errors));
  process.exit(1);
}

const ports = result.ports.map((item) => ({
  nodeId: item.nodeId,
  port: item.port,
  type: item.type ?? null,
  value: JSON.parse(api.canonicalJson(item.value)),
}));
const files = {};
for (const item of result.ports) {
  for (const format of ['csv', 'tsv', 'json']) {
    files[`${item.nodeId}:${item.port}.${format}`] = api.serializePayload(item.value, format);
  }
}
// The envelope is assembled in this host realm, so use plain JSON here;
// every payload inside it was canonicalised by the browser realm above.
process.stdout.write(
  JSON.stringify({
    outputs: JSON.parse(api.canonicalJson(result.outputs)),
    ports,
    files,
  }),
);
