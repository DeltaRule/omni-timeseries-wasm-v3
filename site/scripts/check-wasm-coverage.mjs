// Pre-commit gate: every WASM export must be USED by the GitHub
// Pages-ready site.
//
//   1. The export set is parsed from the Rust boundary itself
//      (`#[wasm_bindgen] pub fn <name>` in src/ffi.rs), so adding an
//      export without showcasing it fails the commit.
//   2. The showcase registry (site/src/lib/showcase.ts) must list
//      every export exactly once (`name: "<export>"` entries).
//   3. Every export must be genuinely called from a non-test source
//      file under site/src (a `.<name>(` call site) — a registry entry
//      that never calls its export still fails.
//
// Node >= 20 standard library only (no npm install needed), so the
// fast pre-commit `site-wasm-coverage` hook can run it anywhere.
// Run manually with: node site/scripts/check-wasm-coverage.mjs
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export function parseExports(ffiText) {
  const names = new Set();
  for (const match of ffiText.matchAll(/#\[wasm_bindgen\]\s*\npub fn (\w+)/g)) {
    names.add(match[1]);
  }
  return [...names].sort();
}

export function parseShowcaseNames(showcaseText) {
  const names = [];
  for (const match of showcaseText.matchAll(/name:\s*"([a-z][a-z0-9_]*)"/g)) {
    names.push(match[1]);
  }
  return names;
}

export function findCalledExports(sourceTexts) {
  const called = new Set();
  for (const text of sourceTexts) {
    for (const match of text.matchAll(/\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)) {
      called.add(match[1]);
    }
  }
  return called;
}

/**
 * Compare the three sets. Returns sorted lists of problems; an empty
 * `problems` means every export is showcased and called.
 */
export function checkCoverage({ exports: exportNames, showcaseNames, called }) {
  const showcaseSet = new Set(showcaseNames);
  const problems = [];
  for (const name of exportNames) {
    if (!showcaseSet.has(name)) {
      problems.push(`${name}: missing from the showcase registry (site/src/lib/showcase.ts)`);
    }
    if (!called.has(name)) {
      problems.push(`${name}: never called from a non-test source file under site/src/`);
    }
  }
  const duplicates = showcaseNames.filter(
    (name, index) => showcaseNames.indexOf(name) !== index,
  );
  for (const name of [...new Set(duplicates)].sort()) {
    problems.push(`${name}: duplicate showcase registry entries`);
  }
  for (const name of [...showcaseSet].sort()) {
    if (!exportNames.includes(name)) {
      problems.push(`${name}: showcase entry has no matching #[wasm_bindgen] export in src/ffi.rs`);
    }
  }
  return problems.sort();
}

function sourceFiles(dir) {
  const files = [];
  for (const entry of readdirSync(dir).sort()) {
    const full = path.join(dir, entry);
    if (statSync(full).isDirectory()) {
      files.push(...sourceFiles(full));
    } else if (
      /\.(ts|tsx)$/.test(entry) &&
      !entry.includes(".test.") &&
      !entry.endsWith(".d.ts")
    ) {
      files.push(full);
    }
  }
  return files;
}

export function runCheck(root) {
  const ffiText = readFileSync(path.join(root, "src", "ffi.rs"), "utf8");
  const showcasePath = path.join(root, "site", "src", "lib", "showcase.ts");
  const showcaseText = readFileSync(showcasePath, "utf8");
  const srcDir = path.join(root, "site", "src");
  const sourceTexts = sourceFiles(srcDir).map((file) => readFileSync(file, "utf8"));
  const problems = checkCoverage({
    exports: parseExports(ffiText),
    showcaseNames: parseShowcaseNames(showcaseText),
    called: findCalledExports(sourceTexts),
  });
  return {
    problems,
    exportCount: parseExports(ffiText).length,
  };
}

const isEntryPoint =
  process.argv[1] !== undefined &&
  fileURLToPath(import.meta.url) === path.resolve(process.argv[1]);

if (isEntryPoint) {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
  const { problems, exportCount } = runCheck(root);
  if (problems.length > 0) {
    console.error(
      `site WASM coverage: ${problems.length} problem(s) (${exportCount} exports in src/ffi.rs):`,
    );
    for (const problem of problems) {
      console.error(`  - ${problem}`);
    }
    console.error(
      "Add or fix the showcase runner in site/src/lib/showcase.ts so every export is called from the site.",
    );
    process.exitCode = 1;
  } else {
    console.log(
      `site WASM coverage OK: all ${exportCount} exports are showcased and called from site/src/`,
    );
  }
}
