// Node-stdlib tests for the manual-forecast-model coverage gate (no
// npm install needed):
//   node --test site/scripts/check-manual-forecast-models.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

import { parseExports } from "./check-wasm-coverage.mjs";
import {
  NON_PICKER_FORECAST_EXPORTS,
  checkManualForecastCoverage,
  isForecastModelExport,
  parseDemoForecastModels,
  parseDemoForecastOptions,
  parseForecastModelExports,
  parseForecastModelKeys,
  parseForecastRunnerDispatch,
  runCheck,
  siteSelectorRendersKeys,
} from "./check-manual-forecast-models.mjs";

/** A minimal fully-wired fixture (two models). */
function wiredFixture() {
  return {
    exports: ["crate_version", "holt_forecast_series", "ses_forecast_series"],
    siteKeys: ["holt", "ses"],
    siteManifestKeys: ["holt", "ses"],
    siteExports: ["holt_forecast_series", "ses_forecast_series"],
    siteCalled: new Set(["holt_forecast_series", "ses_forecast_series"]),
    siteDispatch: {
      holt: ["holt_forecast_series"],
      ses: ["ses_forecast_series"],
    },
    demoKeys: ["holt", "ses"],
    demoCalled: new Set(["holt_forecast_series", "ses_forecast_series"]),
    demoDispatch: {
      holt: ["holt_forecast_series"],
      ses: ["ses_forecast_series"],
    },
    demoOptions: ["holt", "ses"],
    allowlist: {},
  };
}

test("forecast/model exports are recognised by name shape", () => {
  for (const name of [
    "holt_forecast_series",
    "forecast_backtest_series",
    "var_forecast_series",
    "seasonal_naive_forecast_options_series",
    "unobserved_components_forecast_series",
  ]) {
    assert.ok(isForecastModelExport(name), name);
  }
  for (const name of [
    "crate_version",
    "garch_volatility_series",
    "arima_fit_series",
    "residual_diagnostics_series",
  ]) {
    assert.ok(!isForecastModelExport(name), name);
  }
});

test("a fully wired set passes", () => {
  assert.deepEqual(checkManualForecastCoverage(wiredFixture()), []);
});

test("a newly added, un-wired forecast export fails", () => {
  // The regression this gate exists for: add an export to src/ffi.rs
  // without touching either manual picker.
  const problems = checkManualForecastCoverage({
    ...wiredFixture(),
    exports: [
      "crate_version",
      "holt_forecast_series",
      "ses_forecast_series",
      "brand_new_forecast_series",
    ],
  });
  const joined = problems.join("\n");
  assert.match(joined, /brand_new_forecast_series: not selectable in the site manual picker/);
  assert.match(joined, /brand_new_forecast_series: not dispatched by the site manual runner/);
  assert.match(joined, /brand_new_forecast_series: not dispatched by the demo manual runner/);
});

test("a js_name-renamed export is gated under its JS-visible name", () => {
  // wasm-bindgen exports under js_name, so the gate must expect (and
  // fail on) "renamed_forecast_series", never the Rust fn name.
  const exports = parseExports(
    '#[wasm_bindgen(js_name = "renamed_forecast_series")]\npub fn internal_name() {}\n',
  );
  assert.deepEqual(exports, ["renamed_forecast_series"]);
  const problems = checkManualForecastCoverage({
    ...wiredFixture(),
    exports: [...wiredFixture().exports, ...exports],
  });
  assert.match(problems.join("\n"), /renamed_forecast_series: not selectable/);
  assert.doesNotMatch(problems.join("\n"), /internal_name/);
});

test("the allowlist must be minimal, current and reasoned", () => {
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    exports: [...fixture.exports, "backtest_forecast_series"],
    // Already wired -> stale allowlist entry.
    allowlist: {
      holt_forecast_series: "already wired",
      // No longer an export -> stale entry.
      removed_forecast_series: "removed",
      // Missing reason.
      backtest_forecast_series: "",
    },
  });
  const joined = problems.join("\n");
  assert.match(joined, /holt_forecast_series: allowlisted but already wired/);
  assert.match(joined, /removed_forecast_series: allowlisted but not a #\[wasm_bindgen\] export/);
  assert.match(joined, /backtest_forecast_series: allowlist entry needs a documented reason/);
});

test("an allowlisted export is not required in the pickers", () => {
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    exports: [...fixture.exports, "var_forecast_series"],
    allowlist: { var_forecast_series: "multivariate, picker is univariate" },
  });
  assert.deepEqual(problems, []);
});

test("site and demo mappings must agree in both directions", () => {
  const fixture = wiredFixture();
  const joined = checkManualForecastCoverage({
    ...fixture,
    demoKeys: ["holt", "ses", "theta"],
    demoOptions: ["holt", "ses", "theta"],
  }).join("\n");
  assert.match(joined, /theta: demo manual model key missing from FORECAST_MODEL_KEYS/);
  assert.match(joined, /theta: demo model has no <option>|theta: demo manual model key/);

  const missingDemo = checkManualForecastCoverage({
    ...fixture,
    demoKeys: ["holt"],
    demoOptions: ["holt"],
  }).join("\n");
  assert.match(missingDemo, /ses: site manual model key missing from FORECAST_MODELS/);

  const missingOption = checkManualForecastCoverage({
    ...fixture,
    demoOptions: ["holt"],
  }).join("\n");
  assert.match(missingOption, /ses: demo model has no <option>/);

  const extraOption = checkManualForecastCoverage({
    ...fixture,
    demoOptions: ["holt", "ses", "ghost"],
  }).join("\n");
  assert.match(extraOption, /ghost: demo <option> has no FORECAST_MODELS entry/);
});

test("manifest entries must name real exports and cover every key", () => {
  const fixture = wiredFixture();
  const joined = checkManualForecastCoverage({
    ...fixture,
    siteKeys: ["holt", "ses", "theta"],
    siteManifestKeys: ["holt", "ses", "ghost"],
    siteExports: ["holt_forecast_series", "ses_forecast_series", "ghost_forecast_series"],
    siteCalled: new Set(["holt_forecast_series", "ses_forecast_series"]),
  }).join("\n");
  assert.match(joined, /theta: FORECAST_MODEL_KEYS entry has no FORECAST_MODEL_EXPORTS mapping/);
  assert.match(joined, /ghost: FORECAST_MODEL_EXPORTS entry has no FORECAST_MODEL_KEYS entry/);
  assert.match(joined, /ghost_forecast_series: mapped in FORECAST_MODEL_EXPORTS but not exported/);
});

test("a mapped model the runner never calls fails", () => {
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    siteCalled: new Set(["holt_forecast_series"]),
  });
  assert.match(problems.join("\n"), /ses_forecast_series: not dispatched by the site manual runner/);
});

test("a key whose own runner case dispatches another export fails", () => {
  // The manifest says ses -> ses_forecast_series and both exports are
  // called somewhere in the file, but the ses case actually runs holt:
  // the old export-name-set check passed this, the key-tied check must not.
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    siteDispatch: {
      holt: ["holt_forecast_series"],
      ses: ["holt_forecast_series"],
    },
  });
  assert.match(
    problems.join("\n"),
    /ses: FORECAST_MODEL_EXPORTS maps to ses_forecast_series but its runForecastModel case dispatches holt_forecast_series/,
  );
});

test("a model key with no runner case fails", () => {
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    siteDispatch: { holt: ["holt_forecast_series"] },
  });
  assert.match(
    problems.join("\n"),
    /ses: no runForecastModel switch case/,
  );
});

test("a demo key whose entry dispatches another export fails", () => {
  // Swapping two runners keeps the union of wasm calls complete (both
  // exports are still called somewhere in FORECAST_MODELS), so the
  // old union-only check passed; each key must be tied to its export.
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    demoDispatch: {
      holt: ["ses_forecast_series"],
      ses: ["holt_forecast_series"],
    },
  });
  const joined = problems.join("\n");
  assert.match(
    joined,
    /holt: FORECAST_MODEL_EXPORTS maps to holt_forecast_series but its FORECAST_MODELS entry in demo\/demo\.js dispatches ses_forecast_series/,
  );
  assert.match(
    joined,
    /ses: FORECAST_MODEL_EXPORTS maps to ses_forecast_series but its FORECAST_MODELS entry in demo\/demo\.js dispatches holt_forecast_series/,
  );
});

test("a demo entry that calls no wasm export fails", () => {
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    demoDispatch: { holt: [], ses: ["ses_forecast_series"] },
  });
  assert.match(
    problems.join("\n"),
    /holt: FORECAST_MODEL_EXPORTS maps to holt_forecast_series but its FORECAST_MODELS entry in demo\/demo\.js dispatches no wasm export/,
  );
});

test("a runner case for an unknown model key fails", () => {
  const fixture = wiredFixture();
  const problems = checkManualForecastCoverage({
    ...fixture,
    siteDispatch: {
      ...fixture.siteDispatch,
      ghost: ["holt_forecast_series"],
    },
  });
  assert.match(
    problems.join("\n"),
    /ghost: runForecastModel switch case has no FORECAST_MODEL_KEYS entry/,
  );
});

test("the runner dispatch parser ties each case to its export, helpers resolved", () => {
  const pipeline = `
export function arForecastWithFallback(wasm, t, v, order, horizon) {
  return wasm.ar_forecast_series(t, v, order, horizon);
}
export function runForecastModel(wasm, model, timestamps, values, period) {
  const makeFit = (vals) => {
    switch (model) {
      case "ar":
        return arForecastWithFallback(wasm, timestamps, vals, 3, 12);
      case "holt-winters-additive":
        return wasm.holt_winters_forecast_series(timestamps, vals, period, 12, "additive");
      case "holt-winters-multiplicative": {
        // A string that mentions wasm.fake_forecast_series( must not count.
        const label = "wasm.fake_forecast_series(";
        void label;
        return wasm.holt_winters_forecast_series(timestamps, vals, period, 12, "multiplicative");
      }
      default:
        throw new Error("unknown");
    }
  };
  return makeFit(values);
}
`;
  assert.deepEqual(parseForecastRunnerDispatch(pipeline), {
    cases: {
      ar: ["ar_forecast_series"],
      "holt-winters-additive": ["holt_winters_forecast_series"],
      "holt-winters-multiplicative": ["holt_winters_forecast_series"],
    },
    defaultCase: true,
  });
});

test("the site selector must render the key list", () => {
  const problems = checkManualForecastCoverage({
    ...wiredFixture(),
    siteSelectorUsesKeys: false,
  });
  assert.match(problems.join("\n"), /site selector does not render FORECAST_MODEL_KEYS/);
});

test("a commented-out site selector does not count as rendering the key list", () => {
  const live =
    "<SelectContent>{FORECAST_MODEL_KEYS.map((key) => (<SelectItem key={key} value={key} />))}</SelectContent>";
  assert.equal(siteSelectorRendersKeys(live), true);
  // The regression: commenting the map out leaves the raw text intact,
  // so a raw-text check passes even though the UI renders no options.
  const blockCommented =
    "<SelectContent>{/* FORECAST_MODEL_KEYS.map((key) => (<SelectItem key={key} value={key} />)) */}</SelectContent>";
  assert.equal(siteSelectorRendersKeys(blockCommented), false);
  const lineCommented = "// FORECAST_MODEL_KEYS.map((key) => key)\n";
  assert.equal(siteSelectorRendersKeys(lineCommented), false);
  const inString = 'const hint = "FORECAST_MODEL_KEYS.map(";\n';
  assert.equal(siteSelectorRendersKeys(inString), false);
});

test("parsers read the key list, manifest, demo registry and options", () => {
  const pipeline = `
// FORECAST_MODEL_KEYS = ["commented"] as const;
export const FORECAST_MODEL_KEYS = [
  "holt-winters-additive",
  "ar",
] as const;
export const FORECAST_MODEL_EXPORTS: Record<ForecastModelKey, string> = {
  "holt-winters-additive": "holt_winters_forecast_series",
  ar: "ar_forecast_series",
};
`;
  assert.deepEqual(parseForecastModelKeys(pipeline), [
    "holt-winters-additive",
    "ar",
  ]);
  assert.deepEqual(parseForecastModelExports(pipeline), [
    ["holt-winters-additive", "holt_winters_forecast_series"],
    ["ar", "ar_forecast_series"],
  ]);

  const demo = `
export const FORECAST_MODELS = {
  ar: {
    label: "AR (mentions wasm.fake_forecast_series( in a string)",
    run: (wasm, t, v, h) => wasm.ar_forecast_series(t, v, 3, h),
  },
  "holt-winters-additive": {
    label: "HW",
    run: (wasm, t, v, h) => wasm.holt_winters_forecast_series(t, v, 12, h, "additive"),
  },
};
`;
  const parsed = parseDemoForecastModels(demo);
  assert.deepEqual(parsed.keys, ["ar", "holt-winters-additive"]);
  assert.deepEqual(parsed.dispatch, {
    ar: ["ar_forecast_series"],
    "holt-winters-additive": ["holt_winters_forecast_series"],
  });
  assert.deepEqual(
    [...parsed.called].sort(),
    ["ar_forecast_series", "holt_winters_forecast_series"],
  );

  const html = `
<select id="prediction-model" name="prediction-model">
  <option value="ar">AR</option>
  <!-- <option value="commented">Commented out: not rendered</option> -->
  <option value="ses" selected>SES</option>
</select>
<select id="feature-method"><option value="pearson">P</option></select>
`;
  assert.deepEqual(parseDemoForecastOptions(html), ["ar", "ses"]);
});

test("the real repository is fully covered", () => {
  const root = new URL("../..", import.meta.url).pathname;
  const { problems, forecastExportCount, allowlistedCount } = runCheck(root);
  assert.deepEqual(problems, []);
  // Pin the allowlist deliberately: growing it (e.g. allowlisting a new
  // forecast model instead of wiring it into both pickers) must fail
  // this test until the change is reviewed and recorded here.
  assert.deepEqual(
    Object.keys(NON_PICKER_FORECAST_EXPORTS).sort(),
    [
      "ar_forecast_options_series",
      "forecast_backtest_series",
      "holt_forecast_options_series",
      "holt_winters_forecast_options_series",
      "seasonal_naive_forecast_options_series",
      "simple_exponential_smoothing_forecast_options_series",
      "var_forecast_series",
      "varmax_forecast_series",
      "vecm_forecast_series",
    ],
  );
  assert.equal(allowlistedCount, 9);
  assert.ok(forecastExportCount > allowlistedCount);
});
