// Fast JavaScript syntax + demo pure-logic checks. Entry point of the
// fast-stage (pre-commit) `node-check-demo-test` hook; run manually with:
//
//   node verification/check_javascript.mjs [file.js|file.cjs|file.mjs ...]
//
// For each listed file it runs `node --check` (one invocation per file:
// `node --check` with several file arguments only checks the first), and
// when every file parses it runs `node --test demo/demo.test.mjs`. With
// no file arguments every JS/CJS/MJS file under demo/, examples/, and
// verification/ is checked. The web-glue harness
// (demo/demo.web.test.mjs) is only syntax-checked here: executing it
// needs a built web package, so it stays in the pre-push
// release-artefact gate.
//
// Node >= 20 standard library only (node:child_process/fs/path/url) --
// no npm packages and no package.json, matching the demo's
// dependency-free constraint. The repo deliberately has no
// package.json, so a `.js` file is ambiguous between CommonJS and ESM
// and `node --check file.js` cannot be trusted for ESM files on
// Node 20 (it exits 0 even for invalid ESM such as
// `export const x = ;`, while the runtime's module detection loads
// demo/demo.js as a module). `.js` sources are therefore fed via
// stdin as `--input-type=commonjs --check` and, failing that, as
// `--input-type=module --check`, and pass when either parse succeeds
// -- mirroring the runtime's detect-module fallback. `.mjs`/`.cjs`
// files are unambiguous and checked with `node --check <file>`.
//
// `main` is exported (and only auto-run when this file is the entry
// point) so verification/test_check_javascript.py can exercise the
// Node-version, no-files-found, and spawn-failure branches by
// passing overrides ({nodeVersion, spawnSync, searchRoots}) from an
// importing Node process: a second, old Node binary is not assumed
// present, and a spawn failure cannot be provoked through the real
// process.execPath. Production invocation passes no overrides.

import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync, realpathSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DEMO_TEST = path.join(ROOT, "demo", "demo.test.mjs");
const SEARCH_ROOTS = ["demo", "examples", "verification"];
const JS_FILE = /\.(?:js|cjs|mjs)$/;

function childOutput(result) {
  const stdout = result.stdout ?? "";
  const stderr = result.stderr ?? "";
  return (stderr + stdout).trim();
}

// Syntax errors for one file (empty list when the file parses).
function checkFile(file, spawn = spawnSync) {
  const absolute = path.isAbsolute(file) ? file : path.resolve(ROOT, file);
  if (file.endsWith(".mjs") || file.endsWith(".cjs")) {
    const result = spawn(process.execPath, ["--check", absolute], {
      cwd: ROOT,
      encoding: "utf8",
    });
    return result.status === 0 ? [] : [childOutput(result)];
  }
  const source = readFileSync(absolute, "utf8");
  const errors = [];
  for (const inputType of ["commonjs", "module"]) {
    const result = spawn(
      process.execPath,
      [`--input-type=${inputType}`, "--check"],
      { cwd: ROOT, encoding: "utf8", input: source },
    );
    if (result.status === 0) {
      return [];
    }
    errors.push(`--input-type=${inputType} --check:\n${childOutput(result)}`);
  }
  return errors;
}

function discoverFiles(searchRoots = SEARCH_ROOTS) {
  const found = [];
  const walk = (dir) => {
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return; // Absent search root (e.g. a partial tree): nothing to add.
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile() && JS_FILE.test(entry.name)) {
        found.push(path.relative(ROOT, full));
      }
    }
  };
  for (const root of searchRoots) {
    walk(path.join(ROOT, root));
  }
  return found.sort();
}

export function main(argv, overrides = {}) {
  const nodeVersion = overrides.nodeVersion ?? process.versions.node;
  const spawn = overrides.spawnSync ?? spawnSync;
  const nodeMajor = Number.parseInt(nodeVersion.split(".")[0], 10);
  if (nodeMajor < 20) {
    console.error(
      `Node >= 20 is required (found ${nodeVersion}); ` +
        "upgrade Node to run the JavaScript checks",
    );
    return 1;
  }
  const args = argv.filter((arg) => arg !== "--");
  for (const arg of args) {
    if (!JS_FILE.test(arg)) {
      console.error(`not a JS/CJS/MJS file: ${arg}`);
      return 1;
    }
  }
  const files =
    args.length > 0 ? args : discoverFiles(overrides.searchRoots ?? SEARCH_ROOTS);
  if (files.length === 0) {
    console.error("no JavaScript files found to check");
    return 1;
  }

  let failures = 0;
  for (const file of files) {
    let errors;
    try {
      errors = checkFile(file, spawn);
    } catch (error) {
      errors = [String(error)];
    }
    if (errors.length > 0) {
      failures += 1;
      console.error(`node --check failed: ${file}`);
      for (const error of errors) {
        console.error(error);
      }
    }
  }
  if (failures > 0) {
    console.error(
      `JavaScript syntax: ${failures} of ${files.length} file(s) failed`,
    );
    return 1;
  }
  console.log(`JavaScript syntax OK: ${files.length} file(s) checked`);

  if (!existsSync(DEMO_TEST)) {
    console.error(`demo test file missing: ${path.relative(ROOT, DEMO_TEST)}`);
    return 1;
  }
  const result = spawn(process.execPath, ["--test", DEMO_TEST], {
    cwd: ROOT,
    stdio: "inherit",
  });
  if (result.error) {
    console.error(`failed to run node --test: ${result.error.message}`);
    return 1;
  }
  return result.status === 0 ? 0 : 1;
}

// Entry-point detection must realpath argv[1]: Node realpaths
// import.meta.url, so comparing it against the merely resolved
// (unrealpathed) argv[1] path silently matched nothing when this
// file was invoked through a symlinked file or directory path --
// the gate exited 0 having checked nothing. An argv[1] that cannot
// be realpathed (e.g. an importing process that replaced it with a
// nonexistent path) is not this file's entry point.
function isEntryPoint() {
  if (process.argv[1] === undefined) {
    return false;
  }
  try {
    return (
      import.meta.url ===
      pathToFileURL(realpathSync(path.resolve(process.argv[1]))).href
    );
  } catch {
    return false;
  }
}
if (isEntryPoint()) {
  process.exitCode = main(process.argv.slice(2));
}
