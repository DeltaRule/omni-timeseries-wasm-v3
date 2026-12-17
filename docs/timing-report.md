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
| `ar_forecast_series n=1200 order=100 horizon=100 (QR in budget)` | ok | 9.684452 | 9.684452, 9.651241, 9.670752, 9.728512, 9.758993 |
| `ar_forecast_series n=300 order=100 horizon=1000000 (over budget)` | err | 0.000330 | 0.000380, 0.000330, 0.000330, 0.000330, 0.000330 |
| `augmented_dickey_fuller_series n=1201 lag=200 (QR over budget)` | err | 0.001810 | 0.002370, 0.001840, 0.001810, 0.001810, 0.001810 |
| `augmented_dickey_fuller_series n=2000 lag=100 (QR in budget)` | ok | 16.797339 | 16.797339, 16.818429, 16.773349, 16.774579, 16.927880 |
| `autocorrelation_series n=100000 lag=1000 (FFT path)` | ok | 13.737380 | 14.190714, 13.662669, 13.737380, 13.600459, 13.828461 |
| `dominant_fft_series n=1000` | ok | 11.106255 | 11.160685, 10.894373, 10.790273, 11.106255, 11.521159 |
| `dominant_fft_series n=100007` | ok | 33.146744 | 33.146744, 33.677159, 33.292745, 32.165635, 32.299766 |
| `dominant_fft_series n=262144` | ok | 76.206652 | 82.214879, 73.665067, 76.737267, 76.206652, 75.754838 |
| `dominant_fft_series n=8000` | ok | 1.892748 | 2.045479, 1.892748, 1.860238, 2.006849, 1.854578 |
| `feature_selection_series mutual_info rows=1600 cols=2` | ok | 22.755626 | 22.755626, 22.751975, 23.489633, 22.623394, 23.085279 |
| `feature_selection_series mutual_info rows=4000 cols=2` | ok | 147.844850 | 144.268706, 142.515560, 147.844850, 164.968503, 161.692611 |
| `holt_forecast n=2000` | ok | 4.137139 | 4.145130, 4.143569, 4.137139, 4.136939, 4.118739 |
| `holt_forecast n=444` | ok | 0.833818 | 0.839448, 0.836348, 0.832187, 0.828398, 0.833818 |
| `holt_forecast n=5000` | ok | 10.505449 | 10.505449, 10.477129, 10.443279, 49.376458, 22.809466 |
| `holt_winters_forecast n=2000 period=12` | ok | 9.755663 | 9.583051, 9.755663, 10.864512, 9.818423, 9.579041 |
| `holt_winters_forecast n=444 period=12` | ok | 2.738746 | 2.807917, 2.738746, 2.725606, 2.731485, 2.760847 |
| `holt_winters_forecast n=5000 period=12` | ok | 24.578863 | 25.964726, 24.578863, 31.991503, 24.247450, 23.705054 |
| `partial_autocorrelation_series n=100000 lag=1000 (FFT path)` | ok | 17.719558 | 18.228622, 17.719558, 17.626307, 19.112241, 17.598347 |
| `rolling_features_series n=100000 window=100 samples (16M budget)` | ok | 242.459396 | 362.435323, 242.459396, 238.134666, 241.986042, 242.553367 |
| `rolling_features_series n=4000 full-length window` | ok | 170.182143 | 167.282835, 172.062329, 170.182143, 167.693138, 296.244636 |
| `rolling_mean_series n=100000 window=100 samples (16M budget)` | ok | 5.707874 | 5.707565, 5.707874, 6.115788, 5.707384, 5.726024 |
| `rolling_mean_series n=4000 full-length window` | ok | 5.795685 | 5.827185, 5.802575, 5.794135, 5.795685, 5.784555 |
| `rolling_std_series n=100000 window=100 samples (16M budget)` | ok | 51.298656 | 51.211365, 53.184494, 51.298656, 51.351996, 51.119404 |
| `rolling_std_series n=4000 full-length window` | ok | 42.982617 | 49.472399, 41.089089, 42.982617, 41.569954, 43.120618 |
| `seasonal_decompose_series n=20000 period=1000` | ok | 51.504588 | 50.465138, 54.109113, 51.240215, 52.883481, 51.504588 |
| `ses_forecast n=2000` | ok | 0.229083 | 0.243992, 0.229083, 0.228912, 0.228822, 0.232812 |
| `ses_forecast n=444` | ok | 0.055241 | 0.078850, 0.056711, 0.055241, 0.055070, 0.055111 |
| `ses_forecast n=5000` | ok | 0.634266 | 0.575575, 0.565506, 2.029779, 0.656866, 0.634266 |
| `stl_decompose_series n=20000 period=1000` | ok | 2822.127150 | 2923.311979, 2915.893358, 2822.127150, 2756.272206, 2817.066152 |

## Node WASM timings (`--target nodejs`)

| Shape | Outcome | Median ms | Runs ms |
| --- | --- | --- | --- |
| `dominant_fft_series n=100007` | ok | 35.047112 | 32.834531, 37.175682, 35.961361, 31.962423, 35.047112 |
| `dominant_fft_series n=8000` | ok | 2.452923 | 2.780866, 2.452923, 2.424953, 2.422483, 2.457943 |
| `feature_selection_series mutual_info rows=1600 cols=2` | ok | 37.550405 | 38.244882, 37.646447, 37.481105, 37.550405, 37.506956 |
| `feature_selection_series mutual_info rows=4000 cols=2` | ok | 236.342988 | 235.755823, 239.869702, 237.202617, 236.342988, 236.220727 |
| `holt_winters_forecast n=2000 period=12` | ok | 9.562101 | 12.317616, 9.467620, 9.459570, 9.589280, 9.562101 |
| `holt_winters_forecast n=444 period=12` | ok | 3.566693 | 3.864157, 3.566693, 4.201560, 3.546984, 3.553973 |
| `rolling_features_series n=100000 window=100 samples (16M budget)` | ok | 281.926070 | 281.926070, 282.915070, 295.230057, 280.477806, 281.673538 |
| `rolling_features_series n=4000 full-length window` | ok | 198.068156 | 200.740242, 203.823620, 198.068156, 189.254213, 196.475811 |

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
