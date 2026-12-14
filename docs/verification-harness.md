# Python verification harness and golden fixtures

This document describes the local (explicitly **not** CI/CD) verification
harness that checks every exported Rust function against real Python
library computations on real datasets. It implements the foundation
requirement "verify every function against real Python library code on
real data": as later analytics pillars add exports, their golden cases
are added to the fixtures defined here, in the same change.

Chosen following the `automated-testing` skill (deterministic tests,
no network, fixed seeds, failures that explain themselves, wired into
the existing local commands) and the `timeseries-analysis` skill
(UTC epoch-ms axis, half-open windows, explicit gap policy, finite
outputs); see `docs/project-skills.md`.

## Layout

| Path | Role |
| --- | --- |
| `requirements-verification.txt` | Pinned Python environment (harness only; never a runtime dependency of the crate). Every direct and transitive package is `==`-pinned for CPython 3.13. Direct stack: NumPy, SciPy, pandas, scikit-learn, statsmodels (plus matplotlib/requests/pytest used by the Docker `verify` smoke check). |
| `verification/generate_fixtures.py` | Local, manual regeneration script. The **only** component that touches the network. Computes every `expected` value from the dataset CSVs it writes: NumPy explicit loops for the contract primitives, SciPy `stats` moments/correlations and FFT, scikit-learn `f_regression`/`mutual_info_regression`, and statsmodels `adfuller` where those libraries define the reference statistic. |
| `verification/fixtures/<id>.csv` | Dataset on the contract axis: `timestamp_ms,value` rows, period-start UTC epoch ms. |
| `verification/fixtures/<id>.json` | Provenance/licence manifest, CSV SHA-256, tolerances, and golden cases. |
| `src/golden_tests.rs` | Rust tests (`#[cfg(test)]`, native **and** `#[wasm_bindgen_test]`): embed the fixtures with `include_str!` and compare every case against the Rust implementations. |
| `verification/test_golden_fixtures.py` | Pytest integrity checks plus a fully independent recomputation of every case (pandas time-based rolling/`resample`, SciPy `interp1d`/`stats`, statsmodels `acf`/`pacf`/`adfuller`/`seasonal_decompose`, NumPy reductions). |

Three independent implementations must agree: the generator's explicit
NumPy reference, the pytest recomputation (different library paths:
pandas `rolling`/`resample` semantics and SciPy interpolation), and
Rust. A drift in any one fails loudly with the dataset and case id.

## Pinned environment (local)

```sh
python3 -m venv .venv-verification          # Python 3.13
.venv-verification/bin/pip install -r requirements-verification.txt
```

`.venv-verification/` is git-ignored. The same file pins the Docker
`verify` target (`DOCKER.md`), which is unchanged by this harness (it
remains the artefact + stack smoke check); bumping a version means
updating the file, rebuilding that target, and re-running
regeneration + tests.

## Regenerating fixtures

```sh
.venv-verification/bin/python verification/generate_fixtures.py
git diff verification/fixtures/             # review every change
```

Regeneration needs the network (AirPassengers via
statsmodels/Rdatasets, Mauna Loa directly from NOAA GML) and takes a
few seconds. **Test time never uses the network**: Rust embeds the
fixtures at compile time and the pytest suite reads only committed
files; a static check in `test_golden_fixtures.py` fails if network
APIs appear in the Rust golden tests.

Regeneration is deterministic for a given pinned stack except
`dataset.generated_on` (today's date) and any upstream data revision;
review the diff before committing, exactly like a golden-file update
anywhere else. Out-of-range or empty-bucket *success* cases are
impossible by construction: the generator raises instead of writing
them.

## Fixture format

`<id>.csv` — header `timestamp_ms,value`, one observation per line,
strictly increasing epoch-ms timestamps (period starts; month/year
lengths vary in ms, and the crate never infers a cadence). Values are
written exactly (integers plain, otherwise shortest round-trip repr).

`<id>.json` — `schema_version: 1` plus:

- `dataset`: `id`, `title`, `description`, `units`, `frequency`,
  `period`, `timestamp_rule`, `seed` (`null` for real data, `42` for
  the synthetic fixture), `source` (`name`/`url`/`citation`),
  `licence`, `retrieved_via`, `generated_by`, `generated_on`,
  `n_observations`, `sha256_csv` (over the exact CSV bytes).
- `tolerances`: `native` and `wasm`, each `{absolute, relative}` —
  always exactly `1e-8` and `1e-6` respectively; both test suites
  assert this so a regeneration cannot silently loosen them.
- `cases`: one object per check, discriminated by `operation`:
  `mean`, `summary` (`count/start_ms/end_ms/mean/min/max`),
  `count_in_window`, `largest_gap_ms`, `count_gaps_over_ms`,
  `rolling_mean`, `downsample` (with `expected_bucket_starts_ms`),
  `upsample_linear` (with `expected_grid_ms`),
  `descriptive_stats` (expected object
  `count/sum/min/max/mean/std/skew/kurtosis_excess`), `rolling_std`
  (with `window_ms`), `acf`/`pacf` (with `nlags`), `adf` (with
  `maxlag`/`regression`; expected object
  `statistic/p_value/critical_1pct/critical_5pct/critical_10pct/n_observations`),
  `seasonal_decompose` (with `period`/`model`; expected object
  `seasonal` (full length), `trend`/`resid` (valid slice only), and
  `trend_start_index`), `lag_features` (with `max_lag`; expected flat
  past-only matrix), `rolling_features` (with `window_ms`; expected
  flat `n × 7` rows), `differenced` (with `lag`), `dominant_fft`
  (expected object `period/power/bin/frequency`), and
  `feature_selection` (with `method`/`max_lag`; the candidate matrix
  is the past-only lag matrix and the target is the current value;
  expected object `scores`/`ranking`). Error paths carry
  `expect_error` instead of `expected` and must fail with an error
  containing that substring (empty bucket, extrapolation outside the
  observed range, gap exceeding `max_gap_ms`, ACF lag at/over the
  sample size, seasonal period without two complete cycles).
  Expected floats are stored at full `repr` precision — never rounded.

Comparison rule everywhere (Rust and pytest):  
`|actual - expected| <= absolute + relative * |expected|`, with
`1e-8` for native Rust, `1e-6` for the WASM Rust test, and `1e-9`
for the Python recomputation against the fixture (tighter, because
both sides are float64 Python). Integer-valued results (counts, gaps,
timestamps, bucket/grid starts) are compared exactly.

## Datasets, provenance and licence

| Fixture | Data | Source (as recorded in the JSON) | Licence |
| --- | --- | --- | --- |
| `air_passengers` | 144 monthly totals (thousands of international airline passengers), 1949-01-01..1960-12-01, timestamps at month starts | R `datasets::AirPassengers` via Rdatasets, fetched by statsmodels `get_rdataset`; Box, Jenkins & Reinsel (1976), series G | Rdatasets redistribution of the R data (repository licence GPL-3; Rdatasets records the underlying R data as believed free to redistribute) |
| `mauna_loa_co2` | 468 monthly mean CO2 values (ppm) at Mauna Loa, 1959-01-01..1997-12-01 (pinned range = classic monthly span), timestamps at month starts | NOAA Global Monitoring Laboratory monthly file `co2_mm_mlo.txt` (early data via C. D. Keeling, Scripps) | Free public use with attribution/citation per the NOAA GML data-use notice in the source header. NOAA flags a few source-interpolated months (e.g. 1975-12, 1984-04); those published averages are kept as-is |
| `sunspots` | 309 yearly sunspot numbers, 1700-01-01..2008-01-01, timestamps at 1 January (negative epoch ms before 1970) | National Geophysical Data Center, bundled with statsmodels (`datasets.sunspots`, loaded offline) | Public domain, per the statsmodels dataset metadata |
| `synthetic_seeded` | 23 irregular points, deliberately **not** observed data: exercises irregular spacing and the large-gap paths the regular real series cannot | Generated by `generate_fixtures.py`: `numpy.random.default_rng(42)` — `integers(400, 1601, size=25)` increments, then `normal(50, 10, size=26)` rounded to 4 dp; indices 11–13 dropped for the gap. Draw order is part of the pinned definition and is re-derived by pytest | Generated for this project; no external data |

Fixed-seed policy: the only stochastic element anywhere is the
synthetic fixture, pinned to seed `42` above. Real-data cases are
deterministic (no sampling), so their `seed` is recorded as `null`.

## Which Python libraries compute what

- Generator (NumPy): explicit searchsorted windows for rolling
  `(t - window, t]`, per-bucket aggregation, `numpy.interp` for
  upsampling, NumPy reductions for summary/counts/gaps.
- Pytest recomputation (independent paths): pandas time-based
  `rolling(window=Timedelta, min_periods=1)` — its closed-right
  semantics match the contract's `(t - window, t]` (verified during
  development) — pandas `resample(closed="left", label="left",
  origin=start)` for downsampling, SciPy `interp1d(kind="linear")`
  for upsampling. The downsample recomputation restricts the series
  to `[start, end)` first, because pandas resampling alone would let
  the final truncated bucket absorb samples at/after `end`.
- Generator (analytics): SciPy `stats.skew`/`kurtosis` (defaults) for
  descriptive moments; direct NumPy formulas for ACF
  (`adjusted=False`), rolling population std, and seasonal
  decomposition (explicit centred-filter convolution); a
  Levinson-Durbin recursion on adjusted autocovariances for PACF;
  statsmodels `adfuller(autolag=None)` for ADF (the MacKinnon
  surfaces are library-defined reference data).
- Generator (features): explicit NumPy loops for the past-only lag
  matrix, rolling feature rows (direct centred slope/autocorrelation
  formulas) and lagged differences; `numpy.fft.rfft` raw power for
  the dominant FFT case; SciPy `pearsonr`/`spearmanr` and
  scikit-learn `f_regression`/`mutual_info_regression`
  (`n_neighbors=3`, `random_state=42`) for selection scores over the
  lag matrix vs the current value, with the ranking derived by the
  documented criterion/tie-break rule.
- Pytest recomputation (independent paths, analytics): pandas
  `rolling(...).std(ddof=0)`; SciPy `stats.skew`/`kurtosis`; and
  statsmodels itself — `acf` (FFT path, against the generator's
  direct formula), `pacf` (default `ywadjusted` Yule-Walker solver,
  against the generator's Levinson-Durbin recursion), `adfuller`,
  and `seasonal_decompose` (whose NaN trend/resid edges are sliced
  to the contract's valid indices before comparison).
- Pytest recomputation (independent paths, features): column-sliced
  lag matrices (against the generator's explicit walks), pandas
  `diff` for differencing, pandas rolling aggregates +
  `numpy.polyfit` slopes + per-window statsmodels ACF for rolling
  feature rows, SciPy `rfft` (against the generator's `numpy.fft`)
  for the dominant FFT case, and SciPy/`sklearn` scores recomputed
  through fresh calls for selection. Rust is the third
  implementation: direct formulas, a Householder-QR ADF solve
  with ported MacKinnon tables, a normal CDF via the incomplete
  gamma function, a direct DFT, and a Kraskov MI estimator that
  replicates scikit-learn's `random_state=42` MT19937 jitter draws
  (legacy polar Gaussian, row-major then target order) — without
  the jitter the neighbour counts on quantised real series differ
  and MI moves by ~1e-2, far above the 1e-8 golden tolerance.
- statsmodels is used at generation time for the two dataset loaders
  (`get_rdataset`, bundled `sunspots`).

## Commands (expected runtime, local machine)

| Command | What it proves | Typical time |
| --- | --- | --- |
| `cargo test --locked` | Native golden cases at 1e-8 + provenance record | a few seconds after first build |
| `wasm-pack test --node` | WASM golden cases at 1e-6 (fixtures embedded, no network) | ~40 s first compile, seconds after |
| `python3 -m pytest verification/test_golden_fixtures.py -q` | Fixture integrity, provenance, seeded-series pin, independent recomputation | ~1 s |
| `python3 -m pytest verification/ -q` | Whole Python suite (includes the above) — the pre-push hook | a few seconds |
| `.venv-verification/bin/python verification/generate_fixtures.py` | Regenerate fixtures (network; review the diff) | a few seconds |

The fast `cargo-test` pre-commit hook already runs the native golden
tests; the pre-push `wasm-pack-test` and `verification-pytest` hooks
run the WASM and Python sides. No hook configuration change was
needed — there is intentionally no CI/CD anywhere in this repository.

## Adding a dataset or case

1. Add a loader in `generate_fixtures.py` with full provenance
   (source, citation, licence, retrieval method) and a `check_series`
   call; pin any range/seed constants in code.
2. Pick case parameters from the series itself (count windows inside
   the data, buckets that are non-empty, grids inside the observed
   range) and add the three generic error cases; the generator
   refuses success cases that would violate the contract.
3. Regenerate, review the fixture diff, and extend: the Rust dispatch
   in `src/golden_tests.rs` (only for a new `operation`), the pytest
   recomputation in `verification/test_golden_fixtures.py`, and the
   coverage assertions (`REQUIRED_OPERATIONS`, expected fixture ids).
4. Run all three suites above at their stated tolerances.
