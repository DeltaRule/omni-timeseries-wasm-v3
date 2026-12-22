// Typecheck when TypeScript is installed, and always syntax-check every
// shipped JavaScript file. The package has no runtime dependencies, so
// this script must also work in an offline checkout without tsc.

import { readdirSync, existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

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

const localTsc = path.join(ROOT, 'node_modules', '.bin', 'tsc');
const tsc = existsSync(localTsc) ? localTsc : spawnSync('sh', ['-c', 'command -v tsc'], { encoding: 'utf8' }).stdout.trim();
if (tsc) {
  const result = spawnSync(tsc, ['--noEmit', '--project', path.join(ROOT, 'tsconfig.json')], {
    cwd: ROOT,
    stdio: 'inherit',
  });
  process.exit(result.status ?? 1);
}
console.log('TypeScript is not installed; JavaScript syntax checks passed instead.');
