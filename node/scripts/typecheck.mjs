// Typecheck when TypeScript is installed, and always syntax-check every
// shipped JavaScript file. The package has no runtime dependencies, so
// this script must also work in an offline checkout without tsc.

import { readdirSync, existsSync, readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function filesUnder(dir) {
  const result = [];
  const walk = (current) => {
    for (const entry of readdirSync(current, { withFileTypes: true })) {
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.isFile() && entry.name.endsWith('.js')) result.push(full);
    }
  };
  for (const name of dir) {
    const full = path.join(ROOT, name);
    if (existsSync(full)) walk(full);
  }
  return result.sort();
}

let failures = 0;
for (const file of filesUnder(['src', 'bin', 'test', 'scripts'])) {
  const result = spawnSync(process.execPath, ['--check', file], { cwd: ROOT, encoding: 'utf8' });
  if (result.status !== 0) {
    failures += 1;
    console.error(`node --check failed: ${path.relative(ROOT, file)}\n${result.stderr}`);
  }
}
if (failures > 0) process.exit(1);

// Always cross-check the shipped declarations against the real runtime
// exports. This works offline (no TypeScript needed) and catches the
// common drift: a new export without a declaration, a declaration for a
// removed export, or a duplicated type name. When tsc is installed the
// full type check below is authoritative.
async function checkDeclarations() {
  const runtime = await import(pathToFileURL(path.join(ROOT, 'src', 'index.js')).href);
  const runtimeNames = new Set(Object.keys(runtime));
  const text = readFileSync(path.join(ROOT, 'types', 'index.d.ts'), 'utf8');
  const declaredValues = new Set();
  const declaredTypes = new Map();
  const declare = (name, kind) => {
    if (declaredTypes.has(name)) {
      console.error(`types/index.d.ts declares ${name} twice (${declaredTypes.get(name)} and ${kind})`);
      process.exitCode = 1;
    }
    declaredTypes.set(name, kind);
  };
  for (const match of text.matchAll(/^export\s+(?:declare\s+)?(function|const|class)\s+([A-Za-z_$][\w$]*)/gm)) {
    declaredValues.add(match[2]);
    declare(match[2], match[1]);
  }
  for (const match of text.matchAll(/^export\s+(interface|type)\s+([A-Za-z_$][\w$]*)/gm)) {
    declare(match[2], match[1]);
  }
  for (const name of [...runtimeNames].sort()) {
    if (!declaredValues.has(name)) {
      console.error(`types/index.d.ts is missing the runtime export ${name}`);
      process.exitCode = 1;
    }
  }
  for (const name of [...declaredValues].sort()) {
    if (!runtimeNames.has(name)) {
      console.error(`types/index.d.ts declares ${name}, but src/index.js does not export it`);
      process.exitCode = 1;
    }
  }
}

await checkDeclarations();
if (process.exitCode) process.exit(process.exitCode);

const localTsc = path.join(ROOT, 'node_modules', '.bin', 'tsc');
const tsc = existsSync(localTsc) ? localTsc : spawnSync('sh', ['-c', 'command -v tsc'], { encoding: 'utf8' }).stdout.trim();
if (!tsc) {
  console.error(
    'TypeScript is required for `npm run typecheck`: run `npm install` in node/ (the declarations cannot be typechecked without tsc).',
  );
  process.exit(1);
}
const result = spawnSync(tsc, ['--noEmit', '--project', path.join(ROOT, 'tsconfig.json')], {
  cwd: ROOT,
  stdio: 'inherit',
});
process.exit(result.status ?? 1);
