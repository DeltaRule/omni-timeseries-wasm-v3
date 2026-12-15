// Pre-commit gate: every WASM export must be USED by the GitHub
// Pages-ready site.
//
//   1. The export set is parsed from the Rust boundary itself
//      (`#[wasm_bindgen] pub fn <name>` in src/ffi.rs), so adding an
//      export without showcasing it fails the commit.
//   2. The showcase registry (site/src/lib/showcase.ts) must list
//      every export exactly once (`name: "<export>"` entries).
//   3. Every export must be genuinely called ON THE WASM MODULE from a
//      non-test source file under site/src (a `wasm.<name>(` call site,
//      including `ctx.wasm.<name>(` / `loaded.wasm.<name>(`) — a call on
//      any other receiver (`other.<name>(`) does not count, and a
//      registry entry that never calls its export still fails.
//      Comments (and, for the call search, string literals) are
//      stripped first, so a commented-out or merely quoted
//      `wasm.<name>(` does not count as a call either.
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

/**
 * End index of a Rust char literal starting at `start` (`'x'`, `'\n'`,
 * `'"'`), or null when the apostrophe is a lifetime (`'a`) instead.
 * Without this, a char literal containing a quote (`'"'`) starts a
 * phantom string in the export scanner and swallows real exports.
 */
function rustCharLiteralEnd(text, start) {
  const match = text.slice(start).match(/^'(?:\\[\s\S]|[^'\\\n])'/);
  return match ? start + match[0].length : null;
}

/**
 * End index of a Rust raw string starting at `start` (`r"..."`,
 * `r#"..."#`, `br#"..."#`), or null when `start` does not begin one.
 */
function rustRawStringEnd(text, start) {
  let i = start;
  if (text[i] === "b") i += 1;
  if (text[i] !== "r") return null;
  i += 1;
  let hashes = 0;
  while (text[i] === "#") {
    hashes += 1;
    i += 1;
  }
  if (text[i] !== '"') return null;
  const closing = '"' + "#".repeat(hashes);
  const end = text.indexOf(closing, i + 1);
  return end === -1 ? text.length : end + closing.length;
}

/**
 * If a Rust string/char/raw-string literal starts at `start`, return
 * the index just past it; otherwise null. Covers `"..."`, `b"..."`,
 * `r"..."`, `r#"..."#`, `br"..."`, `'x'` and `b'x'`.
 */
function rustStringLiteralEnd(text, start) {
  const ch = text[start];
  if (ch === '"') return skipRustString(text, start);
  if (ch === "'") return rustCharLiteralEnd(text, start);
  if (ch === "r") return rustRawStringEnd(text, start);
  if (ch === "b") {
    if (text[start + 1] === '"') return skipRustString(text, start + 1);
    if (text[start + 1] === "'") return rustCharLiteralEnd(text, start + 1);
    if (text[start + 1] === "r") return rustRawStringEnd(text, start);
  }
  return null;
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
    } else if (ch === '"' || ch === "'" || ch === "r" || ch === "b") {
      const literalEnd = rustStringLiteralEnd(text, i);
      if (literalEnd !== null) {
        i = literalEnd;
        continue;
      }
      i += 1;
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
  // Also honours raw-string spellings (`js_name = r"foo"`,
  // `js_name = r#"foo"#`): the hashes backreference makes the closing
  // quote require the same hash count the raw string opened with.
  const match = content.match(/\bjs_name\s*=\s*(br|r|b)?(#*)"((?:\\.|[^"\\])*)"\2/);
  if (!match) {
    return null;
  }
  if ((match[1] ?? "").includes("r")) {
    // Raw-string content is literal: no escape processing.
    return match[3].length > 0 ? match[3] : null;
  }
  const unescaped = match[3]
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
    } else if (
      ch === '"' ||
      ch === "'" ||
      ch === "r" ||
      ch === "b"
    ) {
      const literalEnd = rustStringLiteralEnd(ffiText, i);
      i = literalEnd !== null ? literalEnd : i + 1;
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
        .match(
          /^pub\s*(?:\(\s*crate\s*\))?\s*(?:(?:const|unsafe|async)\s+)*(?:extern\s+"[^"]*"\s+)?(?:(?:const|unsafe|async)\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)/,
        );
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
 *   * regex literals are honoured too: a `/` in a position where a
 *     value cannot end (after an operator, `(`, `=`, `return`, `${`,
 *     …) starts a regex — consumed to its closing `/` outside a
 *     character class, escapes included — while a `/` after a value
 *     is division. Without this, `/\//` read as a line comment, a
 *     backtick/quote inside a regex swallowed the code after it, and
 *     `wasm.ghost(` inside a regex posed as a call.
 *
 * Options:
 *   * `stripStrings` — blank single/double-quoted string contents,
 *     template text and regex literals, so `.<name>(` inside a
 *     literal cannot pose as a call site. Interpolation code (and
 *     its `${}` delimiters) is kept.
 *   * `stripTemplateText` — blank only template *text* (interpolation
 *     code and quoted strings are preserved).
 *   * `keepRegistryStrings` — with `stripStrings`, still emit a
 *     quoted string verbatim when it is the value of a `name:` key in
 *     real code (tracked via the significant-code tail). Used by
 *     `parseShowcaseNames`: registry entries count, while
 *     `name: "ghost"` inside a quoted string, a template, a regex or
 *     a comment does not — the previous scanner preserved every
 *     quoted string, so `'name: "ghost"'` posed as an entry.
 *
 *   * JSX (in `.tsx` sources) is tracked too: a `<tag>` in an
 *     expression position opens a tag frame, and its children are
 *     *text* — blanked like string content when `stripStrings`, so
 *     `<p>wasm.foo()</p>` is not a call and an apostrophe in JSX
 *     text (`don't`) does not start a phantom string hiding a real
 *     call later on the line. `{ ... }` expression containers (in
 *     children or attributes) are real code, exactly like template
 *     interpolations. A `<` after a value stays a comparison (or a
 *     generic parameter list), never a JSX opener.
 */
export function stripComments(
  text,
  {
    stripStrings = false,
    stripTemplateText = false,
    keepRegistryStrings = false,
  } = {},
) {
  const emitTemplateText = (...parts) => {
    if (!stripStrings && !stripTemplateText) {
      out += parts.join("");
    }
  };
  // JSX text/tag source behaves like template text: preserved only
  // when bare string content is preserved, blanked otherwise.
  const emitJsxText = (...parts) => {
    if (!stripStrings && !stripTemplateText) {
      out += parts.join("");
    }
  };
  let out = "";
  let i = 0;
  // Significant-code tail (comments/strings/regexes/templates reduced
  // to placeholders) for `keepRegistryStrings`, and the previous
  // significant token kind ("value" | "operator") for deciding
  // regex-literal vs division at a `/`.
  let codeTail = "";
  let lastToken = "operator";
  const appendCode = (part) => {
    out += part;
    codeTail = (codeTail + part).slice(-96);
  };
  const appendPlaceholder = () => {
    codeTail = (codeTail + '""').slice(-96);
  };
  const REGEX_ALLOWED_KEYWORDS = new Set([
    "return",
    "typeof",
    "case",
    "delete",
    "void",
    "in",
    "of",
    "instanceof",
    "new",
    "throw",
    "yield",
    "await",
    "do",
    "else",
  ]);
  const isIdentStart = (c) =>
    (c >= "A" && c <= "Z") ||
    (c >= "a" && c <= "z") ||
    c === "_" ||
    c === "$" ||
    c.charCodeAt(0) > 127;
  const isIdentChar = (c) => isIdentStart(c) || (c >= "0" && c <= "9");
  /**
   * Whether the `<` at `start` opens a generic parameter list
   * (`<T,>(...) => ...`, `<T>(...) => ...` in `.ts`) rather than a
   * JSX tag: a comma right after the first parameter name, or a
   * parenthesised list immediately followed by `=>`.
   */
  const looksLikeGenericParams = (src, start) => {
    let j = start + 1;
    if (!isIdentStart(src[j] ?? "")) {
      return false;
    }
    while (j < src.length && isIdentChar(src[j])) j += 1;
    while (j < src.length && /\s/.test(src[j])) j += 1;
    if (src[j] === ",") {
      return true;
    }
    if (src[j] !== "(") {
      return false;
    }
    let depth = 0;
    while (j < src.length) {
      if (src[j] === "(") depth += 1;
      else if (src[j] === ")") {
        depth -= 1;
        if (depth === 0) {
          j += 1;
          break;
        }
      } else if (src[j] === "\n" || src[j] === ";") {
        return false;
      }
      j += 1;
    }
    while (j < src.length && /\s/.test(src[j])) j += 1;
    return src.startsWith("=>", j);
  };
  // Frame stack: { kind: "code", braces, interpolation } |
  // { kind: "template" } | { kind: "jsxText" } | { kind: "jsxTag" }.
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
        lastToken = "value";
        appendPlaceholder();
      } else if (ch === "$" && next === "{") {
        // Interpolation delimiters are code syntax: always kept.
        appendCode("${");
        lastToken = "operator";
        stack.push({ kind: "code", braces: 1, interpolation: true });
        i += 2;
      } else {
        emitTemplateText(ch);
        i += 1;
      }
      continue;
    }
    if (frame.kind === "jsxText") {
      // Children of an element: everything is text (blanked with the
      // strings) except `{...}` expression containers and nested
      // tags. An apostrophe/quote/backtick here is just a character.
      if (ch === "<" && next === "/") {
        // Closing tag: consume through `>` and pop this element.
        let j = i + 2;
        while (j < text.length && text[j] !== ">") j += 1;
        emitJsxText(text.slice(i, Math.min(j + 1, text.length)));
        i = j < text.length ? j + 1 : j;
        stack.pop();
        lastToken = "value";
      } else if (ch === "<" && (isIdentStart(next) || next === ">")) {
        emitJsxText(ch);
        stack.push({ kind: "jsxTag" });
        lastToken = "operator";
        i += 1;
      } else if (ch === "{") {
        appendCode(ch);
        lastToken = "operator";
        stack.push({ kind: "code", braces: 1, interpolation: true });
        i += 1;
      } else {
        emitJsxText(ch);
        i += 1;
      }
      continue;
    }
    if (frame.kind === "jsxTag") {
      // Inside `< ... >`: tag/attribute names are text, quoted
      // attribute values are strings, `{...}` containers are code.
      if (ch === '"' || ch === "'") {
        const quote = ch;
        let j = i + 1;
        while (j < text.length && text[j] !== quote && text[j] !== "\n") {
          j += text[j] === "\\" ? 2 : 1;
        }
        const closed = j < text.length && text[j] === quote;
        if (!stripStrings) {
          out += text.slice(i, closed ? j + 1 : j);
        }
        i = closed ? j + 1 : j;
        appendPlaceholder();
      } else if (ch === "{") {
        appendCode(ch);
        lastToken = "operator";
        stack.push({ kind: "code", braces: 1, interpolation: true });
        i += 1;
      } else if (ch === "/" && next === ">") {
        emitJsxText("/>");
        stack.pop();
        lastToken = "value";
        i += 2;
      } else if (ch === ">") {
        emitJsxText(ch);
        stack.pop();
        stack.push({ kind: "jsxText" });
        lastToken = "value";
        i += 1;
      } else {
        emitJsxText(ch);
        i += 1;
      }
      continue;
    }
    // Code frame (top level, or inside a template interpolation).
    if (ch === "/" && next === "/") {
      // A space keeps tokens on either side from fusing; the newline
      // itself is emitted by the code branch next iteration.
      appendCode(" ");
      while (i < text.length && text[i] !== "\n") i += 1;
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < text.length && !(text[i] === "*" && text[i + 1] === "/")) {
        if (text[i] === "\n") out += "\n";
        i += 1;
      }
      i += 2;
      appendCode(" ");
    } else if (ch === "/" && lastToken !== "value") {
      // Regex literal: consume to the closing `/` outside a
      // character class (escapes honoured), plus trailing flags.
      let j = i + 1;
      let inClass = false;
      while (j < text.length) {
        const c = text[j];
        if (c === "\\") {
          j += 2;
          continue;
        }
        if (c === "\n") break;
        if (c === "[") inClass = true;
        else if (c === "]") inClass = false;
        else if (c === "/" && !inClass) {
          j += 1;
          break;
        }
        j += 1;
      }
      while (j < text.length && /[A-Za-z]/.test(text[j])) j += 1;
      if (!stripStrings) out += text.slice(i, j);
      i = j;
      lastToken = "value";
      appendPlaceholder();
    } else if (ch === '"' || ch === "'") {
      const quote = ch;
      let j = i + 1;
      while (j < text.length && text[j] !== quote && text[j] !== "\n") {
        j += text[j] === "\\" ? 2 : 1;
      }
      const closed = j < text.length && text[j] === quote;
      const raw = text.slice(i, closed ? j + 1 : j);
      const preserve =
        keepRegistryStrings &&
        /(^|[^A-Za-z0-9_$])name\s*:\s*$/.test(codeTail);
      if (preserve || !stripStrings) {
        out += raw;
      }
      i = closed ? j + 1 : j;
      lastToken = "value";
      appendPlaceholder();
    } else if (ch === "`") {
      emitTemplateText(ch);
      stack.push({ kind: "template" });
      i += 1;
      lastToken = "operator";
    } else if (
      ch === "<" &&
      lastToken !== "value" &&
      (isIdentStart(next) || next === ">") &&
      !looksLikeGenericParams(text, i)
    ) {
      // JSX element in expression position (`return <div>...`,
      // `cond && <span/>`, a fragment `<>...`). A `<` after a value
      // is a comparison / generic list, handled by the else branch.
      emitJsxText(ch);
      stack.push({ kind: "jsxTag" });
      lastToken = "operator";
      i += 1;
    } else if (ch === "{") {
      if (frame.interpolation) frame.braces += 1;
      appendCode(ch);
      lastToken = "operator";
      i += 1;
    } else if (ch === "}") {
      appendCode(ch);
      i += 1;
      lastToken = "value";
      if (frame.interpolation) {
        frame.braces -= 1;
        if (frame.braces === 0) {
          stack.pop();
        }
      }
    } else if ((ch === "+" || ch === "-") && next === ch) {
      appendCode(ch + ch);
      i += 2;
      // Postfix keeps value-ness (`i++ / 2` is division); prefix does not.
      if (lastToken !== "value") lastToken = "operator";
    } else if (isIdentStart(ch)) {
      let j = i + 1;
      while (j < text.length && isIdentChar(text[j])) j += 1;
      const word = text.slice(i, j);
      appendCode(word);
      lastToken = REGEX_ALLOWED_KEYWORDS.has(word) ? "operator" : "value";
      i = j;
    } else if (ch >= "0" && ch <= "9") {
      let j = i + 1;
      while (j < text.length && /[0-9A-Za-z._]/.test(text[j])) j += 1;
      appendCode(text.slice(i, j));
      lastToken = "value";
      i = j;
    } else {
      appendCode(ch);
      if (ch === ")" || ch === "]") {
        lastToken = "value";
      } else if (!/\s/.test(ch)) {
        lastToken = "operator";
      }
      i += 1;
    }
  }
  return out;
}

export function parseShowcaseNames(showcaseText) {
  // Only a quoted string that is the value of a `name:` key in real
  // code survives (keepRegistryStrings); string/template/regex text
  // and comments are blanked, interpolation code is preserved.
  const code = stripComments(showcaseText, {
    stripStrings: true,
    stripTemplateText: true,
    keepRegistryStrings: true,
  });
  const names = [];
  for (const match of code.matchAll(/name:\s*["']([a-z][a-z0-9_]*)["']/g)) {
    names.push(match[1]);
  }
  return names;
}

export function findCalledExports(sourceTexts) {
  const called = new Set();
  for (const text of sourceTexts) {
    const code = stripComments(text, { stripStrings: true });
    // Only calls on the WASM module receiver count: `wasm.<name>(`,
    // `ctx.wasm.<name>(`, `loaded.wasm.<name>(`. A `.<name>(` on any
    // other receiver (or on an identifier merely containing "wasm",
    // like `notwasm.<name>(`) must not pose as showcase coverage.
    for (const match of code.matchAll(/\bwasm\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)) {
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
