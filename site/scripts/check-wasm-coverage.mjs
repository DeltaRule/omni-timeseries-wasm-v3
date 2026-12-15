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
//      that never calls its export still fails. Comments (and, for the
//      call search, string literals) are stripped first, so a commented
//      -out or merely quoted `.<name>(` does not count as a call.
//
// Node >= 20 standard library only (no npm install needed), so the
// fast pre-commit `site-wasm-coverage` hook can run it anywhere.
// Run manually with: node site/scripts/check-wasm-coverage.mjs
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Skip a Rust string literal starting at `text[start] === '"'`. Returns the
 * index just past the closing quote (or end of text if unterminated).
 */
function skipRustString(text, start) {
  let i = start + 1;
  while (i < text.length) {
    if (text[i] === "\\") {
      i += 2;
    } else if (text[i] === '"') {
      return i + 1;
    } else {
      i += 1;
    }
  }
  return text.length;
}

/** Skip a (possibly nested) block comment starting at `start` (`/*`). */
function skipRustBlockComment(text, start) {
  let depth = 0;
  let i = start;
  while (i < text.length) {
    if (text[i] === "/" && text[i + 1] === "*") {
      depth += 1;
      i += 2;
    } else if (text[i] === "*" && text[i + 1] === "/") {
      depth -= 1;
      i += 2;
      if (depth === 0) {
        return i;
      }
    } else {
      i += 1;
    }
  }
  return text.length;
}

/**
 * Parse an attribute starting at `start` (`#[`). Returns the attribute
 * content (between `#[` and the matching `]`, honouring string literals,
 * comments and nested brackets) and the index just past the `]`.
 */
function parseRustAttribute(text, start) {
  let depth = 1;
  let i = start + 2;
  while (i < text.length) {
    const ch = text[i];
    const next = text[i + 1] ?? "";
    if (ch === "/" && next === "/") {
      while (i < text.length && text[i] !== "\n") i += 1;
    } else if (ch === "/" && next === "*") {
      i = skipRustBlockComment(text, i);
    } else if (ch === '"') {
      i = skipRustString(text, i);
    } else if (ch === "[") {
      depth += 1;
      i += 1;
    } else if (ch === "]") {
      depth -= 1;
      i += 1;
      if (depth === 0) {
        return { content: text.slice(start + 2, i - 1), end: i };
      }
    } else {
      i += 1;
    }
  }
  return { content: text.slice(start + 2), end: text.length };
}

/**
 * Skip whitespace, comments (including doc comments) and further outer
 * attributes between a `#[wasm_bindgen]` attribute and its item. Returns
 * the index of the first significant token after the interlude.
 */
function skipAttributeInterlude(text, start) {
  let i = start;
  for (;;) {
    while (i < text.length && /\s/.test(text[i])) i += 1;
    if (text[i] === "/" && text[i + 1] === "/") {
      while (i < text.length && text[i] !== "\n") i += 1;
      continue;
    }
    if (text[i] === "/" && text[i + 1] === "*") {
      i = skipRustBlockComment(text, i);
      continue;
    }
    if (text[i] === "#" && text[i + 1] === "[") {
      i = parseRustAttribute(text, i).end;
      continue;
    }
    return i;
  }
}

/**
 * Extract every `#[wasm_bindgen]` function export from the Rust boundary.
 * Tolerant of the valid spellings rustc accepts: arguments on the
 * attribute (`#[wasm_bindgen(js_name = "...")]`, possibly multi-line),
 * doc comments / other attributes between the attribute and the `fn`,
 * and `pub fn` on the same line. Attribute-looking text inside comments
 * or string literals is ignored. Mirrored by `parse_ffi_exports` in
 * verification/test_github_pages_site.py.
 */
export function parseExports(ffiText) {
  const names = new Set();
  let i = 0;
  while (i < ffiText.length) {
    const ch = ffiText[i];
    const next = ffiText[i + 1] ?? "";
    if (ch === "/" && next === "/") {
      while (i < ffiText.length && ffiText[i] !== "\n") i += 1;
    } else if (ch === "/" && next === "*") {
      i = skipRustBlockComment(ffiText, i);
    } else if (ch === '"') {
      i = skipRustString(ffiText, i);
    } else if (ch === "#" && next === "[") {
      const { content, end } = parseRustAttribute(ffiText, i);
      const path = content.trim().split(/[\s(=]/, 1)[0] ?? "";
      if (path !== "wasm_bindgen") {
        i = end;
        continue;
      }
      const itemStart = skipAttributeInterlude(ffiText, end);
      const match = ffiText
        .slice(itemStart)
        .match(/^pub\s*(?:\(\s*crate\s*\))?\s*(?:const\s+|unsafe\s+|async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)/);
      if (match) {
        names.add(match[1]);
        i = itemStart + match[0].length;
      } else {
        i = end;
      }
    } else {
      i += 1;
    }
  }
  return [...names].sort();
}

/**
 * Remove `//` and `/* ... *\/` comments from TypeScript source,
 * honouring single/double/backtick string literals (a `//` inside a
 * string is not a comment). With `stripStrings`, string literal
 * contents are blanked too, so `.<name>(` inside a string cannot pose
 * as a call site. Template-literal `${...}` interpolations are treated
 * as string content (no call sites live there in this codebase).
 */
export function stripComments(text, { stripStrings = false } = {}) {
  let out = "";
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    const next = text[i + 1] ?? "";
    if (ch === "/" && next === "/") {
      while (i < text.length && text[i] !== "\n") i += 1;
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < text.length && !(text[i] === "*" && text[i + 1] === "/")) i += 1;
      i += 2;
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      if (!stripStrings) out += ch;
      i += 1;
      while (i < text.length && text[i] !== quote) {
        if (text[i] === "\\") {
          if (!stripStrings) out += text[i] + (text[i + 1] ?? "");
          i += 2;
        } else {
          if (!stripStrings) out += text[i];
          i += 1;
        }
      }
      if (!stripStrings && i < text.length) out += text[i];
      i += 1;
    } else {
      out += ch;
      i += 1;
    }
  }
  return out;
}

export function parseShowcaseNames(showcaseText) {
  const code = stripComments(showcaseText);
  const names = [];
  for (const match of code.matchAll(/name:\s*"([a-z][a-z0-9_]*)"/g)) {
    names.push(match[1]);
  }
  return names;
}

export function findCalledExports(sourceTexts) {
  const called = new Set();
  for (const text of sourceTexts) {
    const code = stripComments(text, { stripStrings: true });
    for (const match of code.matchAll(/\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)) {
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
