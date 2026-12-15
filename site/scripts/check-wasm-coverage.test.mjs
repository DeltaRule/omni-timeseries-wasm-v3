// Node-stdlib tests for the site WASM-coverage gate (no npm install
// needed): node --test site/scripts/check-wasm-coverage.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  checkCoverage,
  findCalledExports,
  parseExports,
  parseShowcaseNames,
} from "./check-wasm-coverage.mjs";

const FFI = `
#[wasm_bindgen]
pub fn crate_version() -> String { String::new() }

#[wasm_bindgen]
pub fn rolling_mean_series(a: &[i64]) -> Result<Vec<f64>, JsValue> { Ok(vec![]) }
`;

test("parseExports extracts wasm_bindgen wrappers in order", () => {
  assert.deepEqual(parseExports(FFI), ["crate_version", "rolling_mean_series"]);
});

test("parseExports tolerates valid wasm_bindgen spellings", () => {
  const cases = [
    // js_name renames the JS-visible export: the exported name is
    // "renamed", NOT the Rust fn name. A gate expecting the Rust name
    // would demand a showcase entry/call JS can never make.
    ['#[wasm_bindgen(js_name = "renamed")] pub fn same_line() {}\n', ["renamed"]],
    // Multi-line arguments, still js_name-visible.
    ['#[wasm_bindgen(\n  js_name = "renamed",\n)]\npub fn multi_line() {}\n', ["renamed"]],
    // Other arguments around js_name (before, after, tight spacing).
    ['#[wasm_bindgen(inspectable, js_name = "renamed")] pub fn a() {}\n', ["renamed"]],
    ['#[wasm_bindgen(js_name="renamed", inspectable)] pub fn b() {}\n', ["renamed"]],
    // Doc comment between attribute and fn.
    ["#[wasm_bindgen]\n/// Doc comment between.\npub fn doc_between() {}\n", ["doc_between"]],
    // Line comment and another attribute between attribute and fn.
    ["#[wasm_bindgen]\n// Line comment.\n#[must_use]\npub fn attr_between() {}\n", ["attr_between"]],
    // Block comment and an allow attribute between.
    ["#[wasm_bindgen]\n/* Block. */\n#[allow(clippy::all)]\npub fn block_between() {}\n", ["block_between"]],
    // Attribute stacked before wasm_bindgen (the crate_version shape).
    ["#[must_use]\n#[wasm_bindgen]\npub fn stacked_before() {}\n", ["stacked_before"]],
    // Arguments plus a doc comment plus same-line pub fn, combined:
    // the js_name ("x") is the export name here too.
    ['#[wasm_bindgen(js_name = "x")] /// Docs.\npub fn combined() {}\n', ["x"]],
  ];
  for (const [text, expected] of cases) {
    assert.deepEqual(parseExports(text), expected, text);
  }
});

test("a js_name-renamed export is showcased/called under its JS name", () => {
  const problems = checkCoverage({
    exports: parseExports('#[wasm_bindgen(js_name = "renamed")] pub fn orig() {}\n'),
    showcaseNames: parseShowcaseNames('export const X = [{ name: "renamed" }];'),
    called: findCalledExports(["wasm.renamed();"]),
  });
  assert.deepEqual(problems, []);
  // The Rust name is not a valid showcase target for a renamed export.
  const wrong = checkCoverage({
    exports: parseExports('#[wasm_bindgen(js_name = "renamed")] pub fn orig() {}\n'),
    showcaseNames: ["orig"],
    called: new Set(["orig"]),
  });
  assert.match(wrong.join("\n"), /renamed.*missing from the showcase registry/);
});

test("parseExports ignores non-export attributes, comments and strings", () => {
  const text = [
    "#[inline]",
    "pub fn not_an_export() {}",
    "// #[wasm_bindgen]",
    "// pub fn commented_out() {}",
    "/* #[wasm_bindgen] pub fn block_commented() {} */",
    'const S: &str = "#[wasm_bindgen] pub fn in_string()";',
    "#[wasm_bindgen]",
    "pub fn real_export() {}",
  ].join("\n");
  assert.deepEqual(parseExports(text), ["real_export"]);
});

test("parseShowcaseNames extracts registry name literals", () => {
  const text = 'export const X = [{ name: "crate_version" }, { name: "rolling_mean_series" }]';
  assert.deepEqual(parseShowcaseNames(text), ["crate_version", "rolling_mean_series"]);
});

test("findCalledExports sees .name( call sites only", () => {
  const called = findCalledExports([
    "wasm.crate_version(); helper(crate_version); x.rolling_mean_series (a);",
  ]);
  assert.ok(called.has("crate_version"));
  assert.ok(called.has("rolling_mean_series"));
  assert.ok(!called.has("helper"));
});

test("findCalledExports ignores .name( in comments and string literals", () => {
  const called = findCalledExports([
    [
      "// wasm.ghost_line() was removed",
      "/* wasm.ghost_block() too */",
      'const help = "call wasm.ghost_string() here";',
      "const tpl = `and wasm.ghost_template()`;",
      "wasm.crate_version(); // real call survives",
    ].join("\n"),
  ]);
  assert.ok(called.has("crate_version"));
  assert.ok(!called.has("ghost_line"));
  assert.ok(!called.has("ghost_block"));
  assert.ok(!called.has("ghost_string"));
  assert.ok(!called.has("ghost_template"));
});

test("findCalledExports sees real calls inside template interpolations", () => {
  const cases = [
    // The call lives ONLY inside ${...}: it is real, executed code.
    ["const s = `${wasm.foo()}`;", "foo", []],
    // Nested template: the inner interpolation is code again.
    ["const s = `a ${`b ${wasm.inner()}`} c`;", "inner", []],
    // Object braces inside the interpolation do not end it early.
    ["const s = `${({ f: wasm.braced() }).f}`;", "braced", []],
    // A brace/backtick inside a string in the interpolation is text.
    ['const s = `${fn("} ` wasm.ghost()")} ${wasm.real()}`;', "real", ["ghost"]],
    // Comments inside an interpolation are still comments.
    ["const s = `${/* wasm.ghost() */ wasm.kept()}`;", "kept", ["ghost"]],
    // Template text (even nested) never counts.
    ["const s = `wasm.ghost() ${fn(`wasm.ghost_nested()`)}`;", null, ["ghost", "ghost_nested"]],
  ];
  for (const [source, present, absent] of cases) {
    const called = findCalledExports([source]);
    if (present !== null) {
      assert.ok(called.has(present), `${present} in: ${source}`);
    }
    for (const name of absent) {
      assert.ok(!called.has(name), `${name} must not count in: ${source}`);
    }
  }
});

test("findCalledExports still finds calls after a template literal", () => {
  // Regression: the old scanner ended the template at the first inner
  // backtick and leaked the rest as code (or swallowed real calls).
  const called = findCalledExports([
    "const s = `a ${`b`} c ${wasm.after()}`; wasm.plain();",
  ]);
  assert.ok(called.has("after"));
  assert.ok(called.has("plain"));
});

test("parseShowcaseNames ignores template text but sees interpolations", () => {
  const text = [
    'const a = `name: "ghost_template"`;',
    'const b = `x ${ { name: "real_interp" } }`;',
    'export const X = [{ name: "crate_version" }];',
  ].join("\n");
  assert.deepEqual(parseShowcaseNames(text), ["real_interp", "crate_version"]);
});

test("parseShowcaseNames ignores registry-looking text in comments", () => {
  const text = [
    '// { name: "ghost_commented" }',
    "/* { name: \"ghost_block\" } */",
    'export const X = [{ name: "crate_version" }];',
  ].join("\n");
  assert.deepEqual(parseShowcaseNames(text), ["crate_version"]);
});

test("checkCoverage passes when every export is showcased and called", () => {
  const problems = checkCoverage({
    exports: ["crate_version", "rolling_mean_series"],
    showcaseNames: ["crate_version", "rolling_mean_series"],
    called: new Set(["crate_version", "rolling_mean_series"]),
  });
  assert.deepEqual(problems, []);
});

test("checkCoverage names missing showcase entries, uncalled exports, duplicates and extras", () => {
  const problems = checkCoverage({
    exports: ["crate_version", "rolling_mean_series", "sort_series"],
    showcaseNames: ["crate_version", "crate_version", "ghost_series"],
    called: new Set(["crate_version"]),
  });
  const joined = problems.join("\n");
  assert.match(joined, /rolling_mean_series.*missing from the showcase registry/);
  assert.match(joined, /rolling_mean_series.*never called/);
  assert.match(joined, /sort_series.*missing from the showcase registry/);
  assert.match(joined, /crate_version.*duplicate/);
  assert.match(joined, /ghost_series.*no matching/);
});
