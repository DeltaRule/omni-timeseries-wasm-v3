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
