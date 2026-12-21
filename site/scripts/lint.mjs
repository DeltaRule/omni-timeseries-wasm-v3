// `npm run lint` for the site: there is no ESLint in this project (the
// TypeScript surface is covered by `npm run typecheck` and the Vite
// build), but the plain-JavaScript assets (build scripts, the
// service-worker template) are not type-checked. This runs Node's own
// parser over every committed .js/.cjs/.mjs file under site/ so a syntax
// error fails `npm run lint` instead of the later build.
import { spawnSync } from "node:child_process";
import { readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SEARCH_ROOTS = ["scripts", "pwa"];
const JS_FILE = /\.(?:js|cjs|mjs)$/;

function discover(dir) {
  const found = [];
  const walk = (current, prefix) => {
    let entries;
    try {
      entries = readdirSync(current, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
      const relative = prefix === "" ? entry.name : `${prefix}/${entry.name}`;
      if (entry.isDirectory()) {
        walk(path.join(current, entry.name), relative);
      } else if (entry.isFile() && JS_FILE.test(entry.name)) {
        found.push(relative);
      }
    }
  };
  walk(path.join(ROOT, dir), dir);
  return found;
}

const files = SEARCH_ROOTS.flatMap(discover).sort();
if (files.length === 0) {
  console.error("lint: no JavaScript files found");
  process.exitCode = 1;
} else {
  let failures = 0;
  for (const file of files) {
    const result = spawnSync(process.execPath, ["--check", path.join(ROOT, file)], {
      encoding: "utf8",
    });
    if (result.status !== 0) {
      failures += 1;
      console.error(`lint: ${file} failed node --check`);
      console.error((result.stderr || result.stdout || "").trim());
    }
  }
  if (failures > 0) {
    console.error(`lint: ${failures} of ${files.length} file(s) failed`);
    process.exitCode = 1;
  } else {
    console.log(`lint: node --check passed for ${files.length} file(s)`);
  }
}
