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
    // Arguments on the attribute, pub fn on the same line.
    ['#[wasm_bindgen(js_name = "renamed")] pub fn same_line() {}\n', ["same_line"]],
    // Multi-line arguments.
    ['#[wasm_bindgen(\n  js_name = "renamed",\n)]\npub fn multi_line() {}\n', ["multi_line"]],
    // Doc comment between attribute and fn.
    ["#[wasm_bindgen]\n/// Doc comment between.\npub fn doc_between() {}\n", ["doc_between"]],
    // Line comment and another attribute between attribute and fn.
    ["#[wasm_bindgen]\n// Line comment.\n#[must_use]\npub fn attr_between() {}\n", ["attr_between"]],
    // Block comment and an allow attribute between.
    ["#[wasm_bindgen]\n/* Block. */\n#[allow(clippy::all)]\npub fn block_between() {}\n", ["block_between"]],
    // Attribute stacked before wasm_bindgen (the crate_version shape).
    ["#[must_use]\n#[wasm_bindgen]\npub fn stacked_before() {}\n", ["stacked_before"]],
    // Arguments plus a doc comment plus same-line pub fn, combined.
    ['#[wasm_bindgen(js_name = "x")] /// Docs.\npub fn combined() {}\n', ["combined"]],
  ];
  for (const [text, expected] of cases) {
    assert.deepEqual(parseExports(text), expected, text);
  }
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
