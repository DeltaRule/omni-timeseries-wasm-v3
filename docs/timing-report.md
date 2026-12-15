# Timing-baseline audit — work-budgeted exports (native + Node WASM)

Manual, local-only timing baseline for the super-linear exports
bounded in `src/limits.rs`. **Generated** from
`docs/timing-baseline.json` (schema 1) by
`python3 verification/timing_audit.py --md-out docs/timing-report.md`
— do not hand-edit the tables; re-record the baseline and
regenerate this report in the same change.

This is **not** a gate: no timing is enforced by the fast or
pre-push hooks and there is no CI/CD bench service (owner
non-goals). `--compare` is a manual regression signal on the
machine that recorded the baseline (constants below); the fast
suite (`verification/test_timing_audit.py`) pins only this
script's offline logic and the baseline/report consistency,
never wall-clock time.

## Command

```sh
wasm-pack build --release --locked --target nodejs --out-dir pkg
python3 verification/timing_audit.py --compare docs/timing-baseline.json
```

Regenerate the recorded baseline and this report (after any
change that legitimately moves timings, in the same change):

```sh
python3 verification/timing_audit.py --json-out docs/timing-baseline.json --md-out docs/timing-report.md
```

## Method and scope

- Native shapes mirror the ignored Rust `scale_timing_report`
  test (`cargo test --release --locked scale_timing_report
  -- --ignored --nocapture`): its deterministic generator and
  every shape, including the two over-budget reject shapes
  (ADF `n=1201` lag 200; AR `n=300` order 100 horizon
  1,000,000) whose outcome must stay `err` (a `TooMuchWork`
  rejection in pre-check time, timed like every other shape).
- Node WASM shapes are the subset tabulated in
  `docs/api-reference.md` §2.6, run by the committed
  `examples/node_timing.cjs` script (`performance.now()` over
  the release `--target nodejs` package) with the same
  generator. The FFT shape is the native `n=100007`
  (tabulated rounded as @100,000).
- Statistic: median of 5 timed runs per shape
  (after one untimed warmup in the Node script), in
  milliseconds; every run is recorded in the baseline JSON,
  never a single run.
- Raw artifacts (native test output, the Node script's JSON)
  land in `target/timing-audit/` (gitignored).

## Regression thresholds (`--compare`)

- factor: 2x the baseline median, **and**
  absolute floor: more than 25 ms above
  the baseline median — both must be exceeded. Improvements are
  not regressions. An outcome flip (`ok` <-> `err`) or a
  missing/new shape always is.
- The baseline is machine-specific: `--compare` is meaningful
  on the recording machine. A different/slower machine is
  expected to trip it; re-record deliberately rather than
  loosening the thresholds.
- Recorded with: rustc `rustc 1.100.1 (20ddd0171 2026-11-25)`; Node
  `20.19.2`; repetitions 5.

## Native release timings

| Shape | Outcome | Median ms | Runs ms |
| --- | --- | --- | --- |
| `ar_forecast_series n=1200 order=100 horizon=100 (QR in budget)` | ok | 8.959616 | 9.117968, 9.198658, 8.928736, 8.786345, 8.959616 |
| `ar_forecast_series n=300 order=100 horizon=1000000 (over budget)` | err | 0.000330 | 0.000390, 0.000340, 0.000330, 0.000320, 0.000320 |
| `augmented_dickey_fuller_series n=1201 lag=200 (QR over budget)` | err | 0.001800 | 0.001950, 0.001810, 0.001800, 0.001800, 0.001790 |
| `augmented_dickey_fuller_series n=2000 lag=100 (QR in budget)` | ok | 15.863763 | 15.863763, 15.847902, 16.378868, 15.819302, 15.892213 |
| `autocorrelation_series n=100000 lag=1000 (FFT path)` | ok | 14.150806 | 14.198677, 13.605671, 13.618581, 16.918593, 14.150806 |
| `dominant_fft_series n=1000` | ok | 13.665372 | 12.099316, 16.007954, 13.595661, 13.665372, 15.319857 |
| `dominant_fft_series n=100007` | ok | 40.876603 | 44.718871, 43.464938, 40.876603, 37.303609, 37.107807 |
| `dominant_fft_series n=262144` | ok | 95.619790 | 99.475247, 95.619790, 98.383457, 94.213437, 93.896934 |
| `dominant_fft_series n=8000` | ok | 2.355003 | 3.018149, 2.383873, 2.355003, 2.335702, 2.350513 |
| `feature_selection_series mutual_info rows=1600 cols=2` | ok | 27.603786 | 27.433404, 27.434524, 27.662086, 27.603786, 28.070460 |
| `feature_selection_series mutual_info rows=4000 cols=2` | ok | 185.535386 | 178.054904, 184.593796, 185.535386, 192.368952, 208.352765 |
| `holt_forecast n=2000` | ok | 3.890928 | 3.908328, 3.897957, 3.890928, 3.880307, 3.889317 |
| `holt_forecast n=444` | ok | 0.974469 | 0.987770, 0.974469, 0.976569, 0.967700, 0.876528 |
| `holt_forecast n=5000` | ok | 9.949906 | 9.829445, 9.949906, 9.746434, 10.166328, 10.506051 |
| `holt_winters_forecast n=2000 period=12` | ok | 6.000037 | 6.236180, 6.337381, 6.000037, 5.984418, 5.975918 |
| `holt_winters_forecast n=444 period=12` | ok | 1.718766 | 1.749707, 1.708636, 1.704757, 1.754547, 1.718766 |
| `holt_winters_forecast n=5000 period=12` | ok | 16.308127 | 16.308127, 16.826752, 14.985494, 15.159826, 16.826062 |
| `partial_autocorrelation_series n=100000 lag=1000 (FFT path)` | ok | 14.883653 | 14.915544, 14.820143, 14.907353, 14.729232, 14.883653 |
| `rolling_features_series n=100000 window=100 samples (16M budget)` | ok | 228.122985 | 229.739281, 227.123306, 229.067234, 226.623032, 228.122985 |
| `rolling_features_series n=4000 full-length window` | ok | 167.253359 | 199.454619, 164.084760, 167.253359, 165.586634, 167.791745 |
| `rolling_mean_series n=100000 window=100 samples (16M budget)` | ok | 5.761295 | 5.705795, 5.761295, 5.723225, 6.067489, 6.115699 |
| `rolling_mean_series n=4000 full-length window` | ok | 6.172620 | 6.172620, 6.100439, 6.291010, 6.163280, 6.212200 |
| `rolling_std_series n=100000 window=100 samples (16M budget)` | ok | 51.345034 | 51.345034, 53.767258, 50.927410, 51.118312, 51.751748 |
| `rolling_std_series n=4000 full-length window` | ok | 45.572709 | 43.683130, 45.572709, 51.248023, 48.425886, 42.217786 |
| `seasonal_decompose_series n=20000 period=1000` | ok | 51.291553 | 51.051301, 50.905390, 51.459815, 51.368505, 51.291553 |
| `ses_forecast n=2000` | ok | 0.232172 | 0.232172, 0.231332, 0.233862, 0.233363, 0.228122 |
| `ses_forecast n=444` | ok | 0.069611 | 0.096271, 0.074461, 0.069611, 0.069030, 0.068981 |
| `ses_forecast n=5000` | ok | 0.574005 | 0.594196, 0.576636, 0.571845, 0.567346, 0.574005 |

## Node WASM timings (`--target nodejs`)

| Shape | Outcome | Median ms | Runs ms |
| --- | --- | --- | --- |
| `dominant_fft_series n=100007` | ok | 33.917626 | 33.917626, 33.387902, 34.782704, 34.707074, 32.966937 |
| `dominant_fft_series n=8000` | ok | 2.039480 | 2.972248, 2.327923, 2.035949, 2.039480, 1.976409 |
| `feature_selection_series mutual_info rows=1600 cols=2` | ok | 44.962493 | 43.205486, 45.338116, 44.962493, 46.726340, 40.442419 |
| `feature_selection_series mutual_info rows=4000 cols=2` | ok | 255.774712 | 255.774712, 253.742972, 290.832299, 273.581783, 238.977140 |
| `holt_winters_forecast n=2000 period=12` | ok | 6.133579 | 6.238380, 6.148029, 6.133579, 6.073879, 6.070898 |
| `holt_winters_forecast n=444 period=12` | ok | 1.922069 | 1.937988, 1.922069, 1.907998, 2.132331, 1.920408 |
| `rolling_features_series n=100000 window=100 samples (16M budget)` | ok | 314.479277 | 353.652773, 289.920730, 298.164330, 332.247808, 314.479277 |
| `rolling_features_series n=4000 full-length window` | ok | 204.511988 | 204.415007, 202.650510, 209.709558, 206.720579, 204.511988 |

## Reading the baseline

- `err` rows are the over-budget rejects: their medians time
  the pre-check only, so a jump there means a budget check
  silently stopped rejecting before the heavy computation.
- A constant-factor regression (e.g. per-window allocation
  creeping back into rolling/seasonal code) moves the affected
  `ok` rows past the factor-plus-floor thresholds above while
  golden tests stay green — that is the failure this audit
  exists to notice.
- The historical indicative single-run table in
  `docs/api-reference.md` §2.6 (2026-12-15) is kept for the
  pre/post-optimisation comparison; this baseline supersedes
  it as the reproducible record.
