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
    // Raw-string js_name spellings are literal (no unescaping).
    ['#[wasm_bindgen(js_name = r"renamed")] pub fn raw_js() {}\n', ["renamed"]],
    ['#[wasm_bindgen(js_name = r#"renamed"#)] pub fn raw_hash_js() {}\n', ["renamed"]],
    // &, unsafe fn modifiers in any combination, and extern "C".
    ["#[wasm_bindgen]\npub async unsafe fn async_unsafe() {}\n", ["async_unsafe"]],
    ['#[wasm_bindgen]\npub extern "C" fn extern_c() {}\n', ["extern_c"]],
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

test("parseExports ignores raw strings and char literals containing quotes", () => {
  // A '"' char literal or a raw string containing a quote / a fake
  // attribute must not start a phantom string that swallows (or
  // invents) exports.
  const text = [
    "const C: char = '\"';",
    'const S: &str = r#"a "quoted" #[wasm_bindgen] pub fn ghost_raw() {}"#;',
    "#[wasm_bindgen]",
    "pub fn real_export() {}",
  ].join("\n");
  assert.deepEqual(parseExports(text), ["real_export"]);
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

test("findCalledExports sees wasm.<name>( call sites only", () => {
  const called = findCalledExports([
    "wasm.crate_version(); helper(crate_version); x.rolling_mean_series (a);",
  ]);
  assert.ok(called.has("crate_version"));
  // A call on any other receiver is not WASM coverage.
  assert.ok(!called.has("rolling_mean_series"));
  assert.ok(!called.has("helper"));
});

test("findCalledExports counts only calls on the wasm receiver (any other receiver does not count)", () => {
  // Regression: the gate used to count `.<name>(` on ANY receiver, so
  // `other.sort_series()` (or `notwasm.sort_series()`) posed as proof
  // the export is showcased. Only the WASM module receiver counts —
  // including the `ctx.wasm.` / `loaded.wasm.` shapes the site uses.
  const called = findCalledExports([
    [
      "other.sort_series(a); notwasm.deduplicate_series(b); my_wasm.merge_series(c);",
      "wasm.crate_version(); ctx.wasm.rolling_mean_series(d); loaded.wasm.lag_features_series(e);",
      "obj.wasm.concat_series(f); wasm .placeholder_mean(g);",
    ].join("\n"),
  ]);
  for (const name of ["crate_version", "rolling_mean_series", "lag_features_series", "concat_series"]) {
    assert.ok(called.has(name), name);
  }
  for (const name of ["sort_series", "deduplicate_series", "merge_series", "placeholder_mean"]) {
    assert.ok(!called.has(name), `${name} must not count`);
  }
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

test("findCalledExports honours regex literals vs division", () => {
  // A regex is string-like: `.ghost(` inside it is not a call, and a
  // backtick/quote/`//` inside it must not swallow the real code
  // after it. A `/` after a value is division, not a regex start.
  const cases = [
    ["const r = /wasm.ghost(/; wasm.foo();", ["foo"], ["ghost"]],
    ["const r = /`/; wasm.foo();", ["foo"], []],
    ['const r = /"/; wasm.foo();', ["foo"], []],
    ["const r = /\\//; wasm.foo();", ["foo"], []],
    ["const r = /[/]/; wasm.foo();", ["foo"], []],
    ["const q = a / b / c; wasm.foo();", ["foo"], []],
    ["let i = 0; i++; const q = i / 2; wasm.foo();", ["foo"], []],
    ["function f() { return /wasm.ghost(/; } wasm.foo();", ["foo"], ["ghost"]],
  ];
  for (const [source, present, absent] of cases) {
    const called = findCalledExports([source]);
    for (const name of present) assert.ok(called.has(name), `${name} in: ${source}`);
    for (const name of absent) assert.ok(!called.has(name), `${name} must not count in: ${source}`);
  }
});

test("parseShowcaseNames ignores registry-looking text in quoted strings", () => {
  // Only a string that is the value of a real-code `name:` key
  // counts; the same text inside a quoted string is string content.
  const text = [
    `const a = 'name: "ghost_single"';`,
    'const b = "name: \\"ghost_double\\"";',
    "const c = /name: \"ghost_regex\"/;",
    'export const X = [{ name: "crate_version" }];',
  ].join("\n");
  assert.deepEqual(parseShowcaseNames(text), ["crate_version"]);
  // A single-quoted registry value in real code counts too.
  assert.deepEqual(parseShowcaseNames("export const X = [{ name: 'single_quoted' }];"), [
    "single_quoted",
  ]);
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

test("findCalledExports is JSX-text aware in .tsx sources", () => {
  const cases = [
    // JSX text is not code: a `.name(` there is prose, not a call.
    ["const el = <p>wasm.foo()</p>;", [], ["foo"]],
    // An apostrophe in JSX text must not start a phantom string that
    // hides the genuine call later on the same line.
    ["const el = <p>don't call wasm.foo() here</p>; wasm.bar();", ["bar"], ["foo"]],
    // Attribute strings are strings; attribute/children expression
    // containers are code.
    [
      'const el = <div title="wasm.ghost()" data-x={wasm.attr()}>don\'t {wasm.child()}<span>{wasm.nested()}</span></div>; wasm.after();',
      ["attr", "child", "nested", "after"],
      ["ghost"],
    ],
    // Nested elements, fragments and dotted components.
    ["const el = <section><p>wasm.ghost()</p>{wasm.real()}<Foo.Bar/></section>;", ["real"], ["ghost"]],
    ["const el = <>wasm.ghost2(){wasm.frag()}</>;", ["frag"], ["ghost2"]],
    // JSX returned from a callback, after `(`.
    ["items.map((x) => (<li key={x.id}>{wasm.item(x)}</li>));", ["item"], []],
    // A comparison after a value is not JSX, and code after it counts.
    ["const ok = a < b ? wasm.cond() : wasm.other();", ["cond", "other"], []],
    ["if (a < b) { wasm.guarded(); }", ["guarded"], []],
    // Generic parameter lists are not JSX tags.
    ["const f = <T,>(x: T) => wasm.generic(x);", ["generic"], []],
    // Self-closing tags pop straight back to code.
    ["const el = <div><br/>text</div>; wasm.after_br();", ["after_br"], []],
    // A `>` inside a quoted attribute does not end the tag.
    ['const el = <div title="a > b">{wasm.x()}</div>;', ["x"], []],
    // JSX comments are comments; comparisons inside containers are code.
    ["const el = <p>{/* wasm.ghost() */}text</p>; wasm.y();", ["y"], ["ghost"]],
    ["const el = <div>{a < b ? wasm.cond() : null}</div>;", ["cond"], []],
    // Nested JSX inside a container expression.
    ["const el = <div>{items.map((x) => <span>{wasm.z(x)}</span>)}</div>;", ["z"], []],
  ];
  for (const [source, present, absent] of cases) {
    const called = findCalledExports([source]);
    for (const name of present) assert.ok(called.has(name), `${name} in: ${source}`);
    for (const name of absent) assert.ok(!called.has(name), `${name} must not count in: ${source}`);
  }
});

test("parseShowcaseNames ignores JSX text but sees expression containers", () => {
  const text = [
    'const el = <p>name: "ghost_jsx" don\'t</p>;',
    'const el2 = <div>{ { name: "real_container" } }</div>;',
    'export const X = [{ name: "crate_version" }];',
  ].join("\n");
  assert.deepEqual(parseShowcaseNames(text), ["real_container", "crate_version"]);
});

test("the JSX scanner still passes the real site sources (App.tsx et al.)", () => {
  // Exercised end-to-end by runCheck in the gate itself; here the
  // point is a type-only/generic-heavy snippet from real code shapes.
  const called = findCalledExports([
    "export function f(x: number): string { return x < 3 ? wasm.small() : wasm.big(); }",
    "const s = useState<number | null>(null); wasm.after_state();",
  ]);
  assert.ok(called.has("small"));
  assert.ok(called.has("big"));
  assert.ok(called.has("after_state"));
  assert.ok(!called.has("null"));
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
