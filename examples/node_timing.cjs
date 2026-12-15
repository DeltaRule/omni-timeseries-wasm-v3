// Manual Node WASM timing audit for the work-budgeted exports.
//
// This is the committed Node script behind the Node WASM column in
// docs/api-reference.md section 2.6 and the recorded baseline in
// docs/timing-baseline.json (see docs/timing-report.md). It is a
// manual-only command in the same spirit as the Rust coverage
// audits: it is deliberately not part of the fast/pre-push hooks,
// there is no CI/CD bench service (owner non-goal), and timing
// itself stays opt-in -- nothing in the fast suite sleeps or times
// anything.
//
// Prerequisite: build the release Node-target package first (the
// `--target web` package used by the Docker image needs `init()` and
// is not require()-able):
//
//   wasm-pack build --release --locked --target nodejs --out-dir pkg
//   node examples/node_timing.cjs
//   node examples/node_timing.cjs --repetitions=3 --json-out=/tmp/node-timings.json
//
// `python3 verification/timing_audit.py` drives this script (with
// `--pkg` pointing at the built package and `--json-out` at its
// workdir) together with the native release shapes from the ignored
// Rust `scale_timing_report` test, then records/compares the merged
// median-of-k baseline. Used on its own, this script prints one
// human line per shape and, with `--json-out`, writes the
// machine-readable per-shape results it measured.
//
// Shapes mirror `scale_timing_report` in src/wasm_tests.rs,
// including its deterministic series generator
// (10 + sin(t*0.017) + (i % 97)*0.01 + (i % 7)*0.001 on a 1000 ms
// cadence), restricted to the subset tabulated in the Node WASM
// column of docs/api-reference.md section 2.6: dominant FFT at
// n=8,000 and n=100,007 (tabulated rounded as @100,000), rolling
// features at n=4,000 full window and n=100,000 with ~100-sample
// windows, mutual information at 1,600x2 and 4,000x2, and
// Holt-Winters at n=444 and n=2,000 (period 12, horizon 4). Each
// shape runs once untimed (warmup) and then `--repetitions` times
// (default 5) under performance.now(); the median of those runs is
// the recorded statistic, never a single run.
"use strict";

const fs = require("node:fs");
const path = require("node:path");

const DEFAULT_REPETITIONS = 5;
const NATIVE_TARGET = "node_wasm";

function usage() {
  return [
    "Usage: node examples/node_timing.cjs [--repetitions=N] [--json-out=PATH] [--pkg=PATH]",
    "",
    "Prerequisite: wasm-pack build --release --locked --target nodejs --out-dir pkg",
    "Defaults: --repetitions=5 --pkg=<repo>/pkg/time_series_wasm_v3.js",
  ].join("\n");
}

function parseArgs(argv) {
  const options = {
    repetitions: DEFAULT_REPETITIONS,
    jsonOut: null,
    pkg: path.join(__dirname, "..", "pkg", "time_series_wasm_v3.js"),
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      return { help: true, options };
    }
    const match = arg.match(/^--([a-z-]+)(?:=(.*))?$/);
    if (!match) {
      throw new Error(`unknown argument: ${arg}\n${usage()}`);
    }
    const [, name, inlineValue] = match;
    let value = inlineValue;
    if (value === undefined) {
      i += 1;
      if (i >= argv.length) {
        throw new Error(`missing value for --${name}\n${usage()}`);
      }
      value = argv[i];
    }
    if (name === "repetitions") {
      const parsed = Number(value);
      if (!Number.isInteger(parsed) || parsed < 1) {
        throw new Error(
          `--repetitions must be a positive integer (got ${value})\n${usage()}`,
        );
      }
      options.repetitions = parsed;
    } else if (name === "json-out") {
      options.jsonOut = value;
    } else if (name === "pkg") {
      options.pkg = path.resolve(value);
    } else {
      throw new Error(`unknown argument: --${name}\n${usage()}`);
    }
  }
  return { help: false, options };
}

// The deterministic generator of `series()` in the Rust
// `scale_timing_report` test (src/wasm_tests.rs): timestamps on a
// 1000 ms cadence, values 10 + sin(t*0.017) + (i % 97)*0.01 +
// (i % 7)*0.001. Keep the two in step; the Python timing-audit
// tests pin these constants in both files.
function series(n) {
  const timestamps = new Array(n);
  const values = new Array(n);
  for (let i = 0; i < n; i += 1) {
    timestamps[i] = BigInt(i * 1000);
    values[i] =
      10.0 + Math.sin(i * 0.017) + (i % 97) * 0.01 + (i % 7) * 0.001;
  }
  return { timestamps, values };
}

function round6(value) {
  return Math.round(value * 1e6) / 1e6;
}

function medianMs(runsMs) {
  const sorted = [...runsMs].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return round6(sorted[middle]);
  }
  return round6((sorted[middle - 1] + sorted[middle]) / 2);
}

// The Node subset currently tabulated in docs/api-reference.md
// section 2.6. `run` performs exactly one call; timing, warmup and
// repetition are uniform across shapes. Labels match the native
// `scale_timing_report` labels for the shared shapes.
function buildShapes(wasm) {
  const shapes = [];
  for (const n of [8000, 100007]) {
    const { timestamps, values } = series(n);
    shapes.push({
      label: `dominant_fft_series n=${n}`,
      run: () => wasm.dominant_fft_series(timestamps, values),
    });
  }
  {
    const { timestamps, values } = series(4000);
    shapes.push({
      label: "rolling_features_series n=4000 full-length window",
      // i64::MAX / 2, as in the Rust report.
      run: () => wasm.rolling_features_series(timestamps, values, 4611686018427387903n),
    });
  }
  {
    const { timestamps, values } = series(100000);
    shapes.push({
      label: "rolling_features_series n=100000 window=100 samples (16M budget)",
      run: () => wasm.rolling_features_series(timestamps, values, 100000n),
    });
  }
  for (const rows of [1600, 4000]) {
    const { values: target } = series(rows);
    const features = new Array(rows * 2);
    for (let i = 0; i < rows; i += 1) {
      features[i * 2] = Math.sin(i * 0.031) + i * 0.0001;
      features[i * 2 + 1] = (i % 89) * 0.02 + Math.cos(i * 0.007);
    }
    shapes.push({
      label: `feature_selection_series mutual_info rows=${rows} cols=2`,
      run: () =>
        wasm.feature_selection_series(features, target, 2, "mutual_info"),
    });
  }
  for (const n of [444, 2000]) {
    const { timestamps, values } = series(n);
    shapes.push({
      label: `holt_winters_forecast n=${n} period=12`,
      run: () =>
        wasm.holt_winters_forecast_series(timestamps, values, 12, 4, "additive"),
    });
  }
  return shapes;
}

function measureShape(shape, repetitions) {
  // One untimed warmup call: first-call effects (lazy WASM glue,
  // allocator growth) must not become the recorded statistic.
  try {
    shape.run();
  } catch {
    // A warmup failure is recorded by the timed runs below; it must
    // not abort the remaining shapes.
  }
  const runsMs = [];
  let firstError = null;
  for (let i = 0; i < repetitions; i += 1) {
    const start = performance.now();
    try {
      shape.run();
    } catch (error) {
      if (firstError === null) {
        firstError = String(error);
      }
    } finally {
      runsMs.push(round6(performance.now() - start));
    }
  }
  return {
    target: NATIVE_TARGET,
    label: shape.label,
    outcome: firstError === null ? "ok" : "err",
    error: firstError,
    repetitions,
    runs_ms: runsMs,
    median_ms: medianMs(runsMs),
  };
}

function main(argv) {
  let parsed;
  try {
    parsed = parseArgs(argv);
  } catch (error) {
    console.error(String(error && error.message ? error.message : error));
    return 2;
  }
  if (parsed.help) {
    console.log(usage());
    return 0;
  }
  const { options } = parsed;
  if (!fs.existsSync(options.pkg)) {
    console.error(
      `Node WASM package not found at ${options.pkg}; build it first with:\n` +
        "  wasm-pack build --release --locked --target nodejs --out-dir pkg",
    );
    return 1;
  }
  const wasm = require(options.pkg);
  const results = buildShapes(wasm).map((shape) =>
    measureShape(shape, options.repetitions),
  );
  for (const result of results) {
    const status = result.outcome === "ok" ? "OK" : `ERR ${result.error}`;
    console.log(
      `node_timing ${result.label}: ${status} median ${result.median_ms.toFixed(6)} ms ` +
        `(median of ${result.repetitions} runs)`,
    );
  }
  if (options.jsonOut !== null) {
    const document = {
      target: NATIVE_TARGET,
      repetitions: options.repetitions,
      node_version: process.version.replace(/^v/, ""),
      results,
    };
    try {
      fs.mkdirSync(path.dirname(path.resolve(options.jsonOut)), {
        recursive: true,
      });
      fs.writeFileSync(options.jsonOut, `${JSON.stringify(document, null, 2)}\n`);
    } catch (error) {
      console.error(
        `could not write timing JSON to ${options.jsonOut}: ${
          error && error.message ? error.message : String(error)
        }`,
      );
      return 1;
    }
    console.log(`wrote ${options.jsonOut}`);
  }
  return 0;
}

if (require.main === module) {
  process.exitCode = main(process.argv.slice(2));
}
