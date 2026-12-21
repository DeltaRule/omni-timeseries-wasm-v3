// Pre-commit gate: every exported forecast/model function in src/ffi.rs
// must be selectable in manual pick mode, in BOTH manual pickers.
//
//   1. The export set is parsed from the Rust boundary itself
//      (`#[wasm_bindgen] pub fn <name>` in src/ffi.rs, honouring
//      `js_name`), exactly like check-wasm-coverage.mjs. Every export
//      whose JS-visible name contains a `forecast` segment counts as a
//      forecast/model export.
//   2. Each one must be either
//        * wired into the site manual picker: a key in
//          FORECAST_MODEL_KEYS (site/src/lib/pipeline.ts) mapped by
//          FORECAST_MODEL_EXPORTS to that export, with that key's own
//          `runForecastModel` switch case actually dispatching the
//          export (directly or through a local helper function), or
//        * listed in the explicit allowlist below.
//   3. Each wired export must also be called by the FORECAST_MODELS
//      entry in demo/demo.js for the SAME key (`wasm.<export>(` inside
//      that entry, not merely somewhere in the registry), and every
//      demo model key must have a matching <option> in demo/index.html.
//   4. Site and demo key sets must agree, and the allowlist must stay
//      minimal: a stale entry (not an export, not forecast-shaped, or
//      already wired) fails the gate.
//
// Allowlist policy: only genuinely non-model exports belong here.
// Today that is the rolling-origin backtest helper, the five
// `*_forecast_options_series` variants of models the picker already
// offers, and multivariate VAR (the manual picker is univariate).
//
// Node >= 20 standard library only (no npm install needed), so the
// fast pre-commit `site-manual-forecast-models` hook can run it
// anywhere. Run manually with:
//   node site/scripts/check-manual-forecast-models.mjs
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { parseExports, stripComments } from "./check-wasm-coverage.mjs";

/**
 * Forecast/model exports that are deliberately NOT manual-pick models,
 * each with the reason it is exempt. Keep this minimal: a new forecast
 * export is wired into the pickers, not allowlisted, unless it is
 * genuinely not a single-series forecast model.
 */
export const NON_PICKER_FORECAST_EXPORTS = Object.freeze({
  forecast_backtest_series:
    "rolling-origin backtest helper: refits a named model over folds and returns per-fold errors, not one forecast model",
  seasonal_naive_forecast_options_series:
    "options variant of the seasonal-naive model already in the picker (period search / preprocessing)",
  simple_exponential_smoothing_forecast_options_series:
    "options variant of the SES model already in the picker (preprocessing)",
  holt_forecast_series:
    "legacy undamped Holt without preprocessing: the manual picker uses holt_forecast_options_series (damped trend + seasonal adjustment)",
  holt_winters_forecast_options_series:
    "options variant of the Holt-Winters models already in the picker (period search / damped trend / preprocessing)",
  ar_forecast_options_series:
    "options variant of the AR model already in the picker (order search / preprocessing)",
  var_forecast_series:
    "multivariate VAR forecast: the manual picker is single-series (VAR is showcased on the site instead)",
  vecm_forecast_series:
    "multivariate VECM level forecast: the manual picker is single-series (VECM is showcased on the site instead)",
  varmax_forecast_series:
    "multivariate VARMAX forecast with an exog path: the manual picker is single-series (VARMAX is showcased on the site instead)",
});

/** Whether a JS-visible export name is a forecast/model export. */
export function isForecastModelExport(name) {
  return /(^|_)forecast(_|$)/.test(name);
}

/**
 * Skip a quoted string or template literal starting at `start`
 * (backslash escapes honoured). Returns the index just past it.
 */
function skipQuoted(text, start) {
  const quote = text[start];
  let i = start + 1;
  while (i < text.length) {
    if (text[i] === "\\") {
      i += 2;
    } else if (text[i] === quote) {
      return i + 1;
    } else {
      i += 1;
    }
  }
  return text.length;
}

/**
 * Index of the `close` bracket matching the `open` bracket at `start`
 * (strings skipped, so a brace in a label/comment-looking string does
 * not close early), or -1 when unbalanced.
 */
export function matchingBracketEnd(text, start, open = "{", close = "}") {
  let depth = 0;
  let i = start;
  while (i < text.length) {
    const ch = text[i];
    if (ch === '"' || ch === "'" || ch === "`") {
      i = skipQuoted(text, i);
      continue;
    }
    if (ch === open) {
      depth += 1;
    } else if (ch === close) {
      depth -= 1;
      if (depth === 0) {
        return i;
      }
    }
    i += 1;
  }
  return -1;
}

/** Body text between the braces of `const NAME ... = { ... }`, or null. */
function objectBodyAfter(text, name) {
  const match = text.match(
    new RegExp(`\\b(?:const|let|var)\\s+${name}\\b[^=;]*=\\s*\\{`),
  );
  if (!match) return null;
  const open = (match.index ?? 0) + match[0].length - 1;
  const close = matchingBracketEnd(text, open);
  return close === -1 ? null : text.slice(open + 1, close);
}

/** Body text between the brackets of `const NAME ... = [ ... ]`, or null. */
function arrayBodyAfter(text, name) {
  const match = text.match(
    new RegExp(`\\b(?:const|let|var)\\s+${name}\\b[^=;]*=\\s*\\[`),
  );
  if (!match) return null;
  const open = (match.index ?? 0) + match[0].length - 1;
  const close = matchingBracketEnd(text, open, "[", "]");
  return close === -1 ? null : text.slice(open + 1, close);
}

/** Split an object body into its top-level `key: value` entries (as text). */
function topLevelEntries(body) {
  const entries = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < body.length; i += 1) {
    const ch = body[i];
    if (ch === '"' || ch === "'" || ch === "`") {
      i = skipQuoted(body, i) - 1;
    } else if (ch === "{" || ch === "[" || ch === "(") {
      depth += 1;
    } else if (ch === "}" || ch === "]" || ch === ")") {
      depth -= 1;
    } else if (ch === "," && depth === 0) {
      entries.push(body.slice(start, i));
      start = i + 1;
    }
  }
  entries.push(body.slice(start));
  return entries.map((entry) => entry.trim()).filter((entry) => entry.length > 0);
}

/**
 * The `FORECAST_MODEL_KEYS` array from site/src/lib/pipeline.ts
 * (`["holt-winters-additive", ...] as const`), in order.
 */
export function parseForecastModelKeys(pipelineText) {
  const body = arrayBodyAfter(stripComments(pipelineText), "FORECAST_MODEL_KEYS");
  if (body === null) return [];
  return [...body.matchAll(/["']([^"']+)["']/g)].map((match) => match[1]);
}

/**
 * The `FORECAST_MODEL_EXPORTS` record from site/src/lib/pipeline.ts
 * (`"model-key": "wasm_export_name"` entries), as an ordered array of
 * `[key, exportName]` pairs.
 */
export function parseForecastModelExports(pipelineText) {
  const body = objectBodyAfter(stripComments(pipelineText), "FORECAST_MODEL_EXPORTS");
  if (body === null) return [];
  const pairs = [];
  for (const entry of topLevelEntries(body)) {
    const match = entry.match(
      /^(?:"([^"]+)"|'([^']+)'|([A-Za-z_$][\w$]*))\s*:\s*["']([^"']+)["']/,
    );
    if (match) {
      pairs.push([match[1] ?? match[2] ?? match[3], match[4]]);
    }
  }
  return pairs;
}

/**
 * Index of the `{` opening a function body, given the `)` closing its
 * parameter list. TypeScript return annotations may themselves contain
 * braces (`): { order: number } {`), so a brace after `:` is only the
 * body when it is not followed by another brace; a union/intersection
 * or array type keeps scanning.
 */
function bodyBraceAfter(code, closeParen) {
  let i = closeParen + 1;
  const skipWhitespace = () => {
    while (/\s/.test(code[i] ?? "")) i += 1;
  };
  skipWhitespace();
  if (code[i] !== ":") {
    return code[i] === "{" ? i : -1;
  }
  i += 1;
  while (i < code.length) {
    skipWhitespace();
    if (code[i] === "{") {
      const close = matchingBracketEnd(code, i);
      if (close === -1) return -1;
      let next = close + 1;
      while (/\s/.test(code[next] ?? "")) next += 1;
      if (code[next] === "{") return next;
      if ("|&=>[".includes(code[next] ?? "")) {
        i = next;
        continue;
      }
      return i;
    }
    if (code[i] === ";") return -1;
    i += 1;
  }
  return -1;
}

/** Body text of `function NAME(...) { ... }` in comment-stripped code. */
function functionBody(code, name) {
  const match = code.match(
    new RegExp(`\\bfunction\\s+${name}\\s*\\(`),
  );
  if (!match) return null;
  const openParen = (match.index ?? 0) + match[0].length - 1;
  const closeParen = matchingBracketEnd(code, openParen, "(", ")");
  if (closeParen === -1) return null;
  const openBrace = bodyBraceAfter(code, closeParen);
  if (openBrace === -1) return null;
  const closeBrace = matchingBracketEnd(code, openBrace);
  return closeBrace === -1 ? null : code.slice(openBrace + 1, closeBrace);
}

/** Names of the local `function NAME(...)` declarations in the file. */
function localFunctionNames(code) {
  return new Set(
    [...code.matchAll(/\bfunction\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/g)].map(
      (match) => match[1],
    ),
  );
}

/**
 * Every WASM export reachable from a function body: its direct
 * `wasm.<export>(` calls plus the exports of local helper functions it
 * calls (e.g. the `ar` case calls `arForecastWithFallback`, which calls
 * `wasm.ar_forecast_series`), resolved recursively with a cycle guard.
 */
function wasmExportsCalledFrom(code, body, functionNames, seen) {
  // Strings are blanked first: a label or message that merely mentions
  // `wasm.some_forecast(` is not a call.
  const bodyCode = stripComments(body, { stripStrings: true });
  const called = new Set(
    [...bodyCode.matchAll(/\bwasm\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)].map(
      (match) => match[1],
    ),
  );
  for (const match of bodyCode.matchAll(/\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/g)) {
    const name = match[1];
    if (!functionNames.has(name) || seen.has(name)) continue;
    seen.add(name);
    const helperBody = functionBody(code, name);
    if (helperBody === null) continue;
    for (const exportName of wasmExportsCalledFrom(
      code,
      helperBody,
      functionNames,
      seen,
    )) {
      called.add(exportName);
    }
  }
  return called;
}

/**
 * The top-level `case "label":` / `default:` segments of a switch body,
 * as `{ label, body }` entries (label null for `default`).
 */
function switchSegments(switchBody) {
  const segments = [];
  let depth = 0;
  let i = 0;
  let current = null;
  const push = (end) => {
    if (current !== null) {
      segments.push({ ...current, body: switchBody.slice(current.bodyStart, end) });
    }
  };
  while (i < switchBody.length) {
    const ch = switchBody[i];
    if (ch === '"' || ch === "'" || ch === "`") {
      i = skipQuoted(switchBody, i);
      continue;
    }
    if (ch === "{" || ch === "(" || ch === "[") {
      depth += 1;
    } else if (ch === "}" || ch === ")" || ch === "]") {
      depth -= 1;
    } else if (depth === 0) {
      const rest = switchBody.slice(i);
      const caseMatch = rest.match(/^case\s+(["'])((?:\\.|(?!\1).)*)\1\s*:/);
      const defaultMatch = rest.match(/^default\s*:/);
      if (caseMatch) {
        push(i);
        current = { label: caseMatch[2], bodyStart: i + caseMatch[0].length };
        i += caseMatch[0].length;
        continue;
      }
      if (defaultMatch) {
        push(i);
        current = { label: null, bodyStart: i + defaultMatch[0].length };
        i += defaultMatch[0].length;
        continue;
      }
    }
    i += 1;
  }
  push(switchBody.length);
  return segments;
}

/**
 * The manual-model dispatch in `runForecastModel`
 * (site/src/lib/pipeline.ts): `{ cases, defaultCase }`, where `cases`
 * maps each switch label to the WASM exports that case actually calls
 * (helpers resolved) and `defaultCase` records a `default:` arm.
 */
export function parseForecastRunnerDispatch(pipelineText) {
  const code = stripComments(pipelineText);
  const result = { cases: {}, defaultCase: false };
  const body = functionBody(code, "runForecastModel");
  if (body === null) return result;
  const switchMatch = body.match(/\bswitch\s*\(\s*model\s*\)\s*\{/);
  if (!switchMatch) return result;
  const open = (switchMatch.index ?? 0) + switchMatch[0].length - 1;
  const close = matchingBracketEnd(body, open);
  if (close === -1) return result;
  const functionNames = localFunctionNames(code);
  for (const segment of switchSegments(body.slice(open + 1, close))) {
    if (segment.label === null) {
      result.defaultCase = true;
    } else {
      result.cases[segment.label] = [
        ...wasmExportsCalledFrom(code, segment.body, functionNames, new Set()),
      ].sort();
    }
  }
  return result;
}

/**
 * The manual forecast registry in demo/demo.js: top-level
 * `FORECAST_MODELS` keys, the WASM export(s) each entry calls, and the
 * union of all of them.
 */
export function parseDemoForecastModels(demoText) {
  const body = objectBodyAfter(stripComments(demoText), "FORECAST_MODELS");
  if (body === null) {
    return { keys: [], dispatch: {}, called: new Set() };
  }
  const keys = [];
  const dispatch = {};
  for (const entry of topLevelEntries(body)) {
    const match = entry.match(/^(?:"([^"]+)"|'([^']+)'|([A-Za-z_$][\w$]*))\s*:/);
    if (!match) continue;
    const key = match[1] ?? match[2] ?? match[3];
    keys.push(key);
    // Strings are blanked: a label that merely mentions `wasm.x(` is
    // not a call.
    dispatch[key] = [
      ...new Set(
        [
          ...stripComments(entry, { stripStrings: true }).matchAll(
            /\bwasm\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g,
          ),
        ].map((call) => call[1]),
      ),
    ].sort();
  }
  const called = new Set(Object.values(dispatch).flat());
  return { keys, dispatch, called };
}

/**
 * The `<option value="...">` values of the #prediction-model select.
 * HTML comments are stripped first: an option inside `<!-- ... -->`
 * is never rendered, so it must not count as selectable.
 */
export function parseDemoForecastOptions(indexHtmlText) {
  const html = indexHtmlText.replace(/<!--[\s\S]*?-->/g, "");
  const selectMatch = html.match(
    /<select[^>]*\bid=["']prediction-model["'][^>]*>([\s\S]*?)<\/select>/,
  );
  if (!selectMatch) return [];
  return [...selectMatch[1].matchAll(/<option\b[^>]*\bvalue=["']([^"']+)["']/g)].map(
    (match) => match[1],
  );
}

/**
 * Whether site/src/App.tsx really renders the manual model list:
 * `FORECAST_MODEL_KEYS.map(` must be live code, not a comment or a
 * string (a commented-out selector renders no options at all).
 */
export function siteSelectorRendersKeys(appText) {
  return /FORECAST_MODEL_KEYS\s*\.\s*map\s*\(/.test(
    stripComments(appText, { stripStrings: true }),
  );
}

function setDifference(left, right) {
  return [...new Set(left)]
    .filter((value) => !right.has(value))
    .sort();
}

/**
 * Compare the parsed mappings. Returns sorted problem strings; an
 * empty list means every forecast/model export is pickable in both
 * manual pickers (or explicitly, documentedly allowlisted).
 */
export function checkManualForecastCoverage({
  exports: exportNames,
  siteKeys,
  siteManifestKeys,
  siteExports,
  siteCalled,
  siteDispatch = {},
  demoKeys,
  demoCalled,
  demoDispatch = {},
  demoOptions,
  siteSelectorUsesKeys = true,
  allowlist = NON_PICKER_FORECAST_EXPORTS,
}) {
  const problems = [];
  const exportSet = new Set(exportNames);
  const allowlisted = new Set(Object.keys(allowlist));
  const forecastExports = [...exportSet]
    .filter((name) => isForecastModelExport(name))
    .sort();
  const expected = forecastExports.filter((name) => !allowlisted.has(name));
  const wiredSite = new Set(siteExports);
  const wiredDemo = new Set(demoCalled);

  // Allowlist discipline: every entry is a real forecast export that is
  // still unwired, and carries a reason.
  for (const name of [...allowlisted].sort()) {
    if (!exportSet.has(name)) {
      problems.push(
        `${name}: allowlisted but not a #[wasm_bindgen] export in src/ffi.rs (remove the stale entry)`,
      );
    } else if (!isForecastModelExport(name)) {
      problems.push(`${name}: allowlisted but not a forecast/model export`);
    }
    if (wiredSite.has(name) || wiredDemo.has(name)) {
      problems.push(
        `${name}: allowlisted but already wired into manual pick mode (remove it from the allowlist)`,
      );
    }
    if (typeof allowlist[name] !== "string" || allowlist[name].trim() === "") {
      problems.push(`${name}: allowlist entry needs a documented reason`);
    }
  }

  // Every applicable export is selectable AND actually dispatched.
  const siteCalledSet = new Set(siteCalled);
  for (const name of expected) {
    if (!wiredSite.has(name)) {
      problems.push(
        `${name}: not selectable in the site manual picker (FORECAST_MODEL_EXPORTS in site/src/lib/pipeline.ts)`,
      );
    }
    if (!siteCalledSet.has(name)) {
      problems.push(
        `${name}: not dispatched by the site manual runner (no wasm.${name}( call in site/src/lib/pipeline.ts)`,
      );
    }
    if (!wiredDemo.has(name)) {
      problems.push(
        `${name}: not dispatched by the demo manual runner (FORECAST_MODELS in demo/demo.js)`,
      );
    }
  }

  // Each key's own runForecastModel case must dispatch the export the
  // manifest maps it to -- a call somewhere else in the file does not
  // count (a key mapped to X but switched to Y is a wiring bug the
  // old export-name-set check could not see).
  const dispatchByKey = new Map(
    Object.entries(siteDispatch).map(([key, names]) => [key, new Set(names)]),
  );
  const siteExportByKey = new Map(
    siteManifestKeys.map((key, index) => [key, siteExports[index]]),
  );
  const siteKeySet = new Set(siteKeys);
  for (const key of siteKeys) {
    const dispatched = dispatchByKey.get(key);
    if (dispatched === undefined) {
      problems.push(
        `${key}: no runForecastModel switch case in site/src/lib/pipeline.ts`,
      );
      continue;
    }
    const expectedExport = siteExportByKey.get(key);
    if (expectedExport !== undefined && !dispatched.has(expectedExport)) {
      problems.push(
        `${key}: FORECAST_MODEL_EXPORTS maps to ${expectedExport} but its runForecastModel case dispatches ${
          [...dispatched].sort().join(", ") || "no wasm export"
        }`,
      );
    }
  }
  for (const key of [...dispatchByKey.keys()].sort()) {
    if (!siteKeySet.has(key)) {
      problems.push(
        `${key}: runForecastModel switch case has no FORECAST_MODEL_KEYS entry`,
      );
    }
  }

  // The demo mirror of that check: each FORECAST_MODELS entry must call
  // the export the key is mapped to, so swapping two runners (theta
  // running ARIMA and vice versa) fails even though the union of calls
  // still contains both exports.
  for (const key of demoKeys) {
    const expectedExport = siteExportByKey.get(key);
    if (expectedExport === undefined) continue;
    const dispatched = new Set(demoDispatch[key] ?? []);
    if (!dispatched.has(expectedExport)) {
      problems.push(
        `${key}: FORECAST_MODEL_EXPORTS maps to ${expectedExport} but its FORECAST_MODELS entry in demo/demo.js dispatches ${
          [...dispatched].sort().join(", ") || "no wasm export"
        }`,
      );
    }
  }

  // The mappings only name real exports.
  for (const name of [...wiredSite].sort()) {
    if (!exportSet.has(name)) {
      problems.push(
        `${name}: mapped in FORECAST_MODEL_EXPORTS but not exported from src/ffi.rs`,
      );
    }
  }

  // The pickers expose the same keys, and the demo select offers them all.
  for (const key of setDifference(siteKeys, new Set(siteManifestKeys))) {
    problems.push(`${key}: FORECAST_MODEL_KEYS entry has no FORECAST_MODEL_EXPORTS mapping`);
  }
  for (const key of setDifference(siteManifestKeys, new Set(siteKeys))) {
    problems.push(`${key}: FORECAST_MODEL_EXPORTS entry has no FORECAST_MODEL_KEYS entry`);
  }
  for (const key of setDifference(siteKeys, new Set(demoKeys))) {
    problems.push(`${key}: site manual model key missing from FORECAST_MODELS in demo/demo.js`);
  }
  for (const key of setDifference(demoKeys, new Set(siteKeys))) {
    problems.push(`${key}: demo manual model key missing from FORECAST_MODEL_KEYS in site/src/lib/pipeline.ts`);
  }
  for (const key of setDifference(demoKeys, new Set(demoOptions))) {
    problems.push(`${key}: demo model has no <option> in demo/index.html (#prediction-model)`);
  }
  for (const key of setDifference(demoOptions, new Set(demoKeys))) {
    problems.push(`${key}: demo <option> has no FORECAST_MODELS entry in demo/demo.js`);
  }

  // The site selector is driven by the key list (so adding a key is
  // enough to make it selectable in the UI).
  if (!siteSelectorUsesKeys) {
    problems.push(
      "site selector does not render FORECAST_MODEL_KEYS (site/src/App.tsx)",
    );
  }

  return problems.sort();
}

/** Read the repository files and run the gate. */
export function runCheck(root) {
  const ffiText = readFileSync(path.join(root, "src", "ffi.rs"), "utf8");
  const pipelineText = readFileSync(
    path.join(root, "site", "src", "lib", "pipeline.ts"),
    "utf8",
  );
  const appText = readFileSync(path.join(root, "site", "src", "App.tsx"), "utf8");
  const demoText = readFileSync(path.join(root, "demo", "demo.js"), "utf8");
  const indexHtml = readFileSync(
    path.join(root, "demo", "index.html"),
    "utf8",
  );

  const pipelineCode = stripComments(pipelineText, { stripStrings: true });
  const sitePairs = parseForecastModelExports(pipelineText);
  const demo = parseDemoForecastModels(demoText);
  const problems = checkManualForecastCoverage({
    exports: parseExports(ffiText),
    siteKeys: parseForecastModelKeys(pipelineText),
    siteManifestKeys: sitePairs.map(([key]) => key),
    siteExports: sitePairs.map(([, exportName]) => exportName),
    siteCalled: new Set(
      [...pipelineCode.matchAll(/\bwasm\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)].map(
        (match) => match[1],
      ),
    ),
    siteDispatch: parseForecastRunnerDispatch(pipelineText).cases,
    demoKeys: demo.keys,
    demoCalled: demo.called,
    demoDispatch: demo.dispatch,
    demoOptions: parseDemoForecastOptions(indexHtml),
    siteSelectorUsesKeys: siteSelectorRendersKeys(appText),
  });
  return {
    problems,
    forecastExportCount: parseExports(ffiText).filter(isForecastModelExport).length,
    allowlistedCount: Object.keys(NON_PICKER_FORECAST_EXPORTS).length,
  };
}

const isEntryPoint =
  process.argv[1] !== undefined &&
  fileURLToPath(import.meta.url) === path.resolve(process.argv[1]);

if (isEntryPoint) {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
  const { problems, forecastExportCount, allowlistedCount } = runCheck(root);
  if (problems.length > 0) {
    console.error(
      `manual forecast model coverage: ${problems.length} problem(s) ` +
        `(${forecastExportCount} forecast exports in src/ffi.rs, ` +
        `${allowlistedCount} documented non-picker allowlist entries):`,
    );
    for (const problem of problems) {
      console.error(`  - ${problem}`);
    }
    console.error(
      "Wire the export into both manual pickers (site/src/lib/pipeline.ts and demo/demo.js + demo/index.html) " +
        "or, only for a genuinely non-model export, document it in NON_PICKER_FORECAST_EXPORTS.",
    );
    process.exitCode = 1;
  } else {
    console.log(
      `manual forecast model coverage OK: all ${
        forecastExportCount - allowlistedCount
      } applicable forecast exports are selectable in the site and demo manual pickers ` +
        `(${allowlistedCount} documented non-picker exports allowlisted)`,
    );
  }
}
