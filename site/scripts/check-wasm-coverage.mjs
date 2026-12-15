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
 * The JS-visible name from a `js_name = "..."` wasm-bindgen argument,
 * or null when the attribute carries none. wasm-bindgen exports the
 * function under `js_name`, NOT under the Rust fn name, so the gate
 * must look for a showcase entry and call site of the *renamed*
 * export (`wasm.<js_name>(`); returning the Rust name instead made a
 * genuinely showcased renamed export fail the gate (and sourced the
 * expected name from code JS can never call by that spelling).
 * Rust string escapes are unescaped (`\"`, `\\`, `\n`, `\u{...}`,
 * `\xNN`); real js_names are identifiers, so this is normally inert.
 */
function wasmBindgenJsName(content) {
  const match = content.match(/\bjs_name\s*=\s*"((?:\\.|[^"\\])*)"/);
  if (!match) {
    return null;
  }
  const unescaped = match[1]
    .replace(/\\u\{([0-9a-fA-F]+)\}/g, (_, hex) =>
      String.fromCodePoint(Number.parseInt(hex, 16)),
    )
    .replace(/\\x([0-9a-fA-F]{2})/g, (_, hex) =>
      String.fromCharCode(Number.parseInt(hex, 16)),
    )
    .replace(/\\(.)/gs, (_, ch) =>
      ch === "n" ? "\n" : ch === "t" ? "\t" : ch === "r" ? "\r" : ch,
    );
  return unescaped.length > 0 ? unescaped : null;
}

/**
 * Extract every `#[wasm_bindgen]` function export from the Rust boundary,
 * named by its JS-visible export name (`js_name` when present, else the
 * Rust fn name). Tolerant of the valid spellings rustc accepts: arguments
 * on the attribute (`#[wasm_bindgen(js_name = "...")]`, possibly
 * multi-line, with other arguments around `js_name`), doc comments /
 * other attributes between the attribute and the `fn`, and `pub fn` on
 * the same line. Attribute-looking text inside comments or string
 * literals is ignored. Mirrored by `parse_ffi_exports` in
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
        names.add(wasmBindgenJsName(content) ?? match[1]);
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
 * Remove `//` and `/* ... *\/` comments from TypeScript source with a
 * small state-stack scanner, honouring string literals and — crucially
 * — template-literal interpolations:
 *
 *   * template *text* is string content (a `//` or `.<name>(` there is
 *     not a comment / call), but `${ ... }` interpolations are real
 *     code: comments there are stripped and, with `stripStrings`,
 *     calls inside them are preserved. The previous scanner treated a
 *     whole template as one string, so a genuine call that lives only
 *     inside `${wasm.foo()}` was invisible to the gate, and a nested
 *     template's backtick ended the outer string early, leaking its
 *     text as code.
 *   * nested templates and strings/braces inside interpolations are
 *     tracked with a frame stack (each `${` pushes a code frame that
 *     pops at its matching `}`), so `` `${fn("`")} ${wasm.bar()}` ``
 *     keeps `bar` (real code) and drops the quoted `wasm.` text.
 *
 * Options:
 *   * `stripStrings` — blank single/double-quoted string contents and
 *     template text, so `.<name>(` inside a literal cannot pose as a
 *     call site. Interpolation code (and its `${}` delimiters) is kept.
 *   * `stripTemplateText` — blank only template *text* (interpolation
 *     code and quoted strings are preserved). Used by
 *     `parseShowcaseNames`, so a `name: "ghost"` written as template
 *     text cannot pose as a registry entry while real entries (and
 *     entries inside interpolations) still count.
 */
export function stripComments(
  text,
  { stripStrings = false, stripTemplateText = false } = {},
) {
  const emitString = (...parts) => {
    if (!stripStrings) {
      out += parts.join("");
    }
  };
  const emitTemplateText = (...parts) => {
    if (!stripStrings && !stripTemplateText) {
      out += parts.join("");
    }
  };
  let out = "";
  let i = 0;
  // Frame stack: { kind: "code", braces, interpolation } | { kind: "template" }.
  // An interpolation code frame starts with braces=1 (its opening `${`);
  // `{`/`}` adjust the count and the frame pops at zero, returning to
  // the enclosing template.
  const stack = [{ kind: "code", braces: 0, interpolation: false }];
  const top = () => stack[stack.length - 1];
  while (i < text.length) {
    const frame = top();
    const ch = text[i];
    const next = text[i + 1] ?? "";
    if (frame.kind === "template") {
      if (ch === "\\") {
        emitTemplateText(ch, next);
        i += 2;
      } else if (ch === "`") {
        // Template delimiters are string syntax, not code.
        emitTemplateText(ch);
        stack.pop();
        i += 1;
      } else if (ch === "$" && next === "{") {
        // Interpolation delimiters are code syntax: always kept.
        out += "${";
        stack.push({ kind: "code", braces: 1, interpolation: true });
        i += 2;
      } else {
        emitTemplateText(ch);
        i += 1;
      }
      continue;
    }
    // Code frame (top level, or inside a template interpolation).
    if (ch === "/" && next === "/") {
      // A space keeps tokens on either side from fusing; the newline
      // itself is emitted by the code branch next iteration.
      out += " ";
      while (i < text.length && text[i] !== "\n") i += 1;
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < text.length && !(text[i] === "*" && text[i + 1] === "/")) {
        if (text[i] === "\n") out += "\n";
        i += 1;
      }
      i += 2;
      out += " ";
    } else if (ch === '"' || ch === "'") {
      const quote = ch;
      emitString(ch);
      i += 1;
      while (i < text.length && text[i] !== quote && text[i] !== "\n") {
        if (text[i] === "\\") {
          emitString(text[i], text[i + 1] ?? "");
          i += 2;
        } else {
          emitString(text[i]);
          i += 1;
        }
      }
      if (i < text.length && text[i] === quote) {
        emitString(text[i]);
        i += 1;
      }
    } else if (ch === "`") {
      emitTemplateText(ch);
      stack.push({ kind: "template" });
      i += 1;
    } else if (ch === "{") {
      if (frame.interpolation) frame.braces += 1;
      out += ch;
      i += 1;
    } else if (ch === "}") {
      out += ch;
      i += 1;
      if (frame.interpolation) {
        frame.braces -= 1;
        if (frame.braces === 0) {
          stack.pop();
        }
      }
    } else {
      out += ch;
      i += 1;
    }
  }
  return out;
}

export function parseShowcaseNames(showcaseText) {
  // Template text blanked (it is string content, never a registry
  // entry); quoted strings and interpolation code preserved.
  const code = stripComments(showcaseText, { stripTemplateText: true });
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
