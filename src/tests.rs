use super::*;
use crate::arima::*;
use crate::calendar::*;
use crate::error::*;
#[allow(unused_imports)]
use crate::ets::*;
use crate::features::*;
#[allow(unused_imports)]
use crate::forecast::*;
use crate::garch::*;
use crate::johansen::*;
use crate::limits::*;
use crate::resampling::*;
use crate::rolling::*;
use crate::special_functions::*;
use crate::statespace::*;
use crate::stats::*;
#[allow(unused_imports)]
use crate::uc::*;
use crate::validation::*;
use crate::var::*;
use crate::varmax::*;
use crate::vecm::*;

#[test]
fn crate_version_matches_package_version() {
    assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
    assert!(!crate_version().is_empty());
}

#[test]
fn parse_summary_mode_accepts_documented_options() {
    assert_eq!(parse_summary_mode(""), Ok(SummaryMode::Summary));
    assert_eq!(parse_summary_mode("summary"), Ok(SummaryMode::Summary));
    assert_eq!(parse_summary_mode(" mean "), Ok(SummaryMode::Mean));
}

#[test]
fn parse_summary_mode_rejects_unknown_option_with_context() {
    let error = parse_summary_mode("median").unwrap_err();
    assert_eq!(error, SeriesError::UnknownOption("median".to_owned()));
    assert!(error.to_string().contains("\"median\""));
}

#[test]
fn parse_aggregation_is_explicit_and_case_sensitive() {
    assert_eq!(parse_aggregation(" mean "), Ok(Aggregation::Mean));
    assert_eq!(parse_aggregation("sum"), Ok(Aggregation::Sum));
    assert_eq!(parse_aggregation("min"), Ok(Aggregation::Min));
    assert_eq!(parse_aggregation("max"), Ok(Aggregation::Max));
    assert_eq!(parse_aggregation("count"), Ok(Aggregation::Count));
    // No empty-string default, and no case folding.
    assert_eq!(
        parse_aggregation(""),
        Err(SeriesError::UnknownAggregation(String::new()))
    );
    assert_eq!(
        parse_aggregation("Mean"),
        Err(SeriesError::UnknownAggregation("Mean".to_owned()))
    );
    assert_eq!(
        parse_aggregation("median"),
        Err(SeriesError::UnknownAggregation("median".to_owned()))
    );
}

#[test]
fn compute_summary_happy_path() {
    let summary = compute_summary(&[1_000, 2_000, 3_000], &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(
        summary,
        SeriesSummary {
            count: 3,
            start_ms: 1_000,
            end_ms: 3_000,
            mean: 2.0,
            min: 1.0,
            max: 3.0,
        }
    );
}

#[test]
fn compute_summary_single_point() {
    let summary = compute_summary(&[1_700_000_000_000], &[42.5]).unwrap();
    assert_eq!(summary.count, 1);
    assert_eq!(summary.start_ms, summary.end_ms);
    assert_eq!(summary.mean, 42.5);
    assert_eq!(summary.min, summary.max);
}

#[test]
fn pre_epoch_timestamps_are_valid_epoch_ms() {
    // Negative epoch-ms (before 1970-01-01T00:00:00Z) is still a
    // valid strictly increasing axis.
    let summary = compute_summary(&[-2_000, -1_000], &[2.0, 4.0]).unwrap();
    assert_eq!(summary.start_ms, -2_000);
    assert_eq!(summary.mean, 3.0);
}

#[test]
fn compute_summary_rejects_empty_and_length_mismatch() {
    assert_eq!(compute_summary(&[], &[]), Err(SeriesError::EmptyInput));
    assert_eq!(
        compute_summary(&[1, 2], &[1.0]),
        Err(SeriesError::LengthMismatch {
            timestamps: 2,
            values: 1,
        })
    );
    // Length mismatch wins over emptiness (deterministic order).
    assert_eq!(
        compute_summary(&[], &[1.0]),
        Err(SeriesError::LengthMismatch {
            timestamps: 0,
            values: 1,
        })
    );
}

#[test]
fn duplicate_and_unsorted_timestamps_are_distinct_errors() {
    // Duplicate timestamp.
    assert_eq!(
        compute_summary(&[1_000, 1_000], &[1.0, 2.0]),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 1_000,
        })
    );
    // All-equal timestamps are duplicates from index 1 on.
    assert_eq!(
        compute_summary(&[7, 7, 7], &[1.0, 2.0, 3.0]),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 7,
        })
    );
    // Going backwards.
    assert_eq!(
        compute_summary(&[2_000, 1_000], &[1.0, 2.0]),
        Err(SeriesError::UnsortedTimestamp {
            index: 1,
            previous_ms: 2_000,
            current_ms: 1_000,
        })
    );
}

#[test]
fn compute_summary_rejects_non_finite_values_and_overflow() {
    assert_eq!(
        compute_summary(&[1, 2], &[1.0, f64::NAN]),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        compute_summary(&[1, 2], &[1.0, f64::INFINITY]),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    // Finite inputs whose sum overflows must be an error, not inf.
    assert_eq!(
        compute_summary(&[1, 2], &[1.0e308, 1.0e308]),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn compute_mean_happy_and_failure_paths() {
    assert_eq!(compute_mean(&[1.0, 2.0, 3.0, 4.0]), Ok(2.5));
    assert_eq!(compute_mean(&[]), Err(SeriesError::EmptyInput));
    assert_eq!(
        compute_mean(&[f64::NEG_INFINITY]),
        Err(SeriesError::NonFiniteValue { index: 0 })
    );
    assert_eq!(
        compute_mean(&[1.0e308, 1.0e308]),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn mean_from_sum_guards_division_by_zero() {
    assert_eq!(mean_from_sum(10.0, 0), Err(SeriesError::ZeroDivisor));
    assert_eq!(mean_from_sum(10.0, 4), Ok(2.5));
    assert_eq!(
        mean_from_sum(f64::INFINITY, 4),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn count_in_window_is_half_open() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    // [1000, 3000) includes 1000 and 2000, excludes exactly-end 3000.
    assert_eq!(count_in_window(&timestamps, 1_000, 3_000), Ok(2));
    // Window covering everything except the final instant.
    assert_eq!(count_in_window(&timestamps, 0, 3_001), Ok(4));
    // Window after the last sample (but still start < end) is zero:
    // counting over an empty window of a valid series is defined.
    assert_eq!(count_in_window(&timestamps, 4_000, 5_000), Ok(0));
    // Start inclusive: a window starting exactly at a sample counts it.
    assert_eq!(count_in_window(&timestamps, 2_000, 2_001), Ok(1));
}

#[test]
fn count_in_window_rejects_invalid_inputs() {
    assert_eq!(count_in_window(&[], 0, 1), Err(SeriesError::EmptyInput));
    assert_eq!(
        count_in_window(&[1, 1], 0, 2),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 1,
        })
    );
    assert_eq!(
        count_in_window(&[1, 2], 2, 2),
        Err(SeriesError::InvalidWindow {
            start_ms: 2,
            end_ms: 2,
        })
    );
    assert_eq!(
        count_in_window(&[1, 2], 3, 2),
        Err(SeriesError::InvalidWindow {
            start_ms: 3,
            end_ms: 2,
        })
    );
}

#[test]
fn largest_gap_reports_intervals_and_single_point_zero() {
    assert_eq!(compute_largest_gap_ms(&[]), Err(SeriesError::EmptyInput));
    assert_eq!(compute_largest_gap_ms(&[42]), Ok(0));
    assert_eq!(compute_largest_gap_ms(&[0, 1_000, 5_000]), Ok(4_000));
    // Large gaps are reported, not errors and not filled.
    assert_eq!(
        compute_largest_gap_ms(&[0, 1_000, 1_000_000_000]),
        Ok(999_999_000)
    );
    assert_eq!(
        compute_largest_gap_ms(&[1, 1]),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 1,
        })
    );
    // A gap wider than i64::MAX cannot be represented: checked error.
    assert_eq!(
        compute_largest_gap_ms(&[i64::MIN, i64::MAX]),
        Err(SeriesError::ArithmeticOverflow)
    );
}

#[test]
fn gap_count_over_threshold_is_strict() {
    assert_eq!(compute_gap_count_over(&[42], 0), Ok(0));
    // Gaps are 1000 and 4000; threshold 1000 counts only the 4000 one
    // (strictly greater), threshold 4000 counts none.
    assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 1_000), Ok(1));
    assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 4_000), Ok(0));
    assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 0), Ok(2));
    assert_eq!(
        compute_gap_count_over(&[0, 1_000], -1),
        Err(SeriesError::InvalidGapThreshold { threshold_ms: -1 })
    );
    assert_eq!(compute_gap_count_over(&[], 0), Err(SeriesError::EmptyInput));
}

#[test]
fn rolling_mean_trailing_window_excludes_exact_lower_bound() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    // Window (t-2000, t]: at t=2000 the sample at 0 is exactly
    // window_ms away and excluded -> (2+3)/2; at t=1000 both fit.
    assert_eq!(
        compute_rolling_mean(&timestamps, &values, 2_000),
        Ok(vec![1.0, 1.5, 2.5, 3.5])
    );
    // A window covering everything so far.
    assert_eq!(
        compute_rolling_mean(&timestamps, &values, 10_000),
        Ok(vec![1.0, 1.5, 2.0, 2.5])
    );
}

#[test]
fn rolling_mean_single_point_large_gap_and_failures() {
    assert_eq!(compute_rolling_mean(&[5], &[42.0], 1_000), Ok(vec![42.0]));
    // Across a large gap the window holds only its anchor sample:
    // nothing is filled or carried across the gap.
    assert_eq!(
        compute_rolling_mean(&[0, 100_000], &[10.0, 20.0], 1_000),
        Ok(vec![10.0, 20.0])
    );
    assert_eq!(
        compute_rolling_mean(&[0], &[1.0], 0),
        Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
    );
    assert_eq!(
        compute_rolling_mean(&[0], &[1.0], -5),
        Err(SeriesError::InvalidRollingWindow { window_ms: -5 })
    );
    assert_eq!(
        compute_rolling_mean(&[], &[], 1_000),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_rolling_mean(&[0, 1], &[1.0e308, 1.0e308], 10),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_rolling_mean(&[0, 0], &[1.0, 2.0], 10),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
}

#[test]
fn downsample_aggregates_per_half_open_bucket() {
    let timestamps = [0, 500, 1_000, 1_500, 2_000];
    let values = [1.0, 3.0, 10.0, 20.0, 100.0];
    // Buckets [0,1000), [1000,2000), [2000,3000): the boundary sample
    // at 1000 starts the second bucket, not the first.
    let mean = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "mean").unwrap();
    assert_eq!(mean.timestamps_ms, vec![0, 1_000, 2_000]);
    assert_eq!(mean.values, vec![2.0, 15.0, 100.0]);
    let sum = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "sum").unwrap();
    assert_eq!(sum.values, vec![4.0, 30.0, 100.0]);
    let min = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "min").unwrap();
    assert_eq!(min.values, vec![1.0, 10.0, 100.0]);
    let max = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "max").unwrap();
    assert_eq!(max.values, vec![3.0, 20.0, 100.0]);
    let count = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "count").unwrap();
    assert_eq!(count.values, vec![2.0, 2.0, 1.0]);
}

#[test]
fn downsample_partial_last_bucket_and_single_point() {
    // [2000, 2500) is a partial final bucket holding the 2100 sample.
    let result = compute_downsample(
        &[0, 1_500, 2_100],
        &[2.0, 4.0, 8.0],
        0,
        2_500,
        1_000,
        "mean",
    )
    .unwrap();
    assert_eq!(result.timestamps_ms, vec![0, 1_000, 2_000]);
    assert_eq!(result.values, vec![2.0, 4.0, 8.0]);
    // Single point lands in exactly one bucket.
    let single = compute_downsample(&[1_700], &[42.0], 1_000, 2_000, 1_000, "mean").unwrap();
    assert_eq!(single.timestamps_ms, vec![1_000]);
    assert_eq!(single.values, vec![42.0]);
}

#[test]
fn downsample_empty_bucket_is_atomic_error_not_nan() {
    // Bucket [1000, 2000) is empty across the gap: whole call fails,
    // naming the bucket, instead of emitting NaN for it.
    assert_eq!(
        compute_downsample(&[0, 3_000], &[1.0, 4.0], 0, 4_000, 1_000, "mean"),
        Err(SeriesError::EmptyBucket {
            index: 1,
            start_ms: 1_000,
            end_ms: 2_000,
        })
    );
    // A range extending beyond the data hits empty buckets too.
    assert_eq!(
        compute_downsample(&[0], &[1.0], 0, 2_000, 1_000, "count"),
        Err(SeriesError::EmptyBucket {
            index: 1,
            start_ms: 1_000,
            end_ms: 2_000,
        })
    );
}

#[test]
fn downsample_rejects_invalid_parameters() {
    let timestamps = [0, 1_000];
    let values = [1.0, 2.0];
    assert_eq!(
        compute_downsample(&timestamps, &values, 1_000, 1_000, 1_000, "mean"),
        Err(SeriesError::InvalidWindow {
            start_ms: 1_000,
            end_ms: 1_000,
        })
    );
    assert_eq!(
        compute_downsample(&timestamps, &values, 0, 2_000, 0, "mean"),
        Err(SeriesError::InvalidBucketWidth { bucket_ms: 0 })
    );
    assert_eq!(
        compute_downsample(&timestamps, &values, 0, 2_000, -1, "mean"),
        Err(SeriesError::InvalidBucketWidth { bucket_ms: -1 })
    );
    assert_eq!(
        compute_downsample(&[], &[], 0, 1_000, 500, "mean"),
        Err(SeriesError::EmptyInput)
    );
    // Validation order: series structure beats an unknown aggregation.
    assert_eq!(
        compute_downsample(&[], &[], 0, 1_000, 500, "median"),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_downsample(&timestamps, &values, 0, 2_000, 1_000, "median"),
        Err(SeriesError::UnknownAggregation("median".to_owned()))
    );
    // Overflowing sum errors for mean/sum, but "min" only needs the
    // (finite) extremum, so it succeeds on the same bucket.
    assert_eq!(
        compute_downsample(&[0, 1], &[1.0e308, 1.0e308], 0, 2, 2, "sum"),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_downsample(&[0, 1], &[1.0e308, 1.0e308], 0, 2, 2, "min").map(|r| r.values),
        Ok(vec![1.0e308])
    );
    // An absurd bucket count is rejected before any allocation.
    assert_eq!(
        compute_downsample(&[0], &[1.0], 0, 2_000_000, 1, "mean"),
        Err(SeriesError::TooManyPoints {
            count: 2_000_000,
            limit: MAX_RESAMPLED_POINTS,
        })
    );
}

#[test]
fn upsample_interpolates_only_between_samples() {
    let timestamps = [0, 2_000];
    let values = [0.0, 4.0];
    let result = compute_upsample_linear(&timestamps, &values, 0, 2_001, 500, 2_000).unwrap();
    assert_eq!(result.timestamps_ms, vec![0, 500, 1_000, 1_500, 2_000]);
    assert_eq!(result.values, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    // Grid points exactly on samples return observed values.
    let exact = compute_upsample_linear(&timestamps, &values, 0, 2_001, 2_000, 0).unwrap();
    assert_eq!(exact.values, vec![0.0, 4.0]);
}

#[test]
fn upsample_never_extrapolates_and_never_bridges_large_gaps() {
    let timestamps = [1_000, 3_000];
    let values = [1.0, 3.0];
    // Before the first sample.
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 0, 2_000, 500, 5_000),
        Err(SeriesError::GridPointOutOfRange {
            timestamp_ms: 0,
            first_ms: 1_000,
            last_ms: 3_000,
        })
    );
    // After the last sample: grid points above 3000 (3500 here)
    // would be extrapolation. Note 3000 itself is a valid grid
    // point because the grid end is exclusive.
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 1_000, 4_000, 500, 5_000),
        Err(SeriesError::GridPointOutOfRange {
            timestamp_ms: 3_500,
            first_ms: 1_000,
            last_ms: 3_000,
        })
    );
}

#[test]
fn upsample_gap_gate_and_single_point() {
    let timestamps = [0, 10_000];
    let values = [0.0, 10.0];
    // Midpoint would bridge a 10_000 ms gap the caller capped at 9_999.
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 0, 10_001, 5_000, 9_999),
        Err(SeriesError::GapTooLarge {
            index: 1,
            gap_ms: 10_000,
            max_gap_ms: 9_999,
        })
    );
    // Explicitly allowing the full gap interpolates the midpoint.
    let allowed = compute_upsample_linear(&timestamps, &values, 0, 10_001, 5_000, 10_000).unwrap();
    assert_eq!(allowed.values, vec![0.0, 5.0, 10.0]);
    // Single point: a grid containing exactly that point works
    // (the next grid point is the exclusive end, so not included).
    let single = compute_upsample_linear(&[1_700], &[42.0], 1_700, 2_700, 1_000, 0).unwrap();
    assert_eq!(single.values, vec![42.0]);
    // Any other grid point would be extrapolation.
    assert!(compute_upsample_linear(&[1_700], &[42.0], 1_700, 2_701, 1_000, 0).is_err());
}

#[test]
fn upsample_opposite_extremes_stay_finite() {
    // Weighted interpolation: midpoint of -1e308 and 1e308 is 0.
    let result =
        compute_upsample_linear(&[0, 2_000], &[-1.0e308, 1.0e308], 0, 2_001, 1_000, 2_000).unwrap();
    assert_eq!(result.values, vec![-1.0e308, 0.0, 1.0e308]);
    assert!(result.values.iter().all(|v| v.is_finite()));
    // Constant interval returns the constant exactly.
    let constant =
        compute_upsample_linear(&[0, 2_000], &[7.5, 7.5], 0, 2_001, 1_000, 2_000).unwrap();
    assert_eq!(constant.values, vec![7.5, 7.5, 7.5]);
}

#[test]
fn upsample_rejects_invalid_parameters() {
    let timestamps = [0, 1_000];
    let values = [1.0, 2.0];
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 0, 1_000, 0, 1_000),
        Err(SeriesError::InvalidStep { step_ms: 0 })
    );
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 0, 1_000, -1, 1_000),
        Err(SeriesError::InvalidStep { step_ms: -1 })
    );
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 0, 1_000, 500, -1),
        Err(SeriesError::InvalidMaxGap { max_gap_ms: -1 })
    );
    assert_eq!(
        compute_upsample_linear(&timestamps, &values, 1_000, 1_000, 500, 1_000),
        Err(SeriesError::InvalidWindow {
            start_ms: 1_000,
            end_ms: 1_000,
        })
    );
    assert_eq!(
        compute_upsample_linear(&[], &[], 0, 1_000, 500, 1_000),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_upsample_linear(&[0, 0], &[1.0, 2.0], 0, 1, 1, 1_000),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
    assert_eq!(
        compute_upsample_linear(&[0], &[1.0], 0, 2_000_000, 1, 0),
        Err(SeriesError::TooManyPoints {
            count: 2_000_000,
            limit: MAX_RESAMPLED_POINTS,
        })
    );
}

#[test]
fn errors_carry_actionable_context() {
    assert!(SeriesError::LengthMismatch {
        timestamps: 2,
        values: 1,
    }
    .to_string()
    .contains("length mismatch"));
    assert!(SeriesError::NonFiniteValue { index: 7 }
        .to_string()
        .contains("index 7"));
    assert!(SeriesError::InvalidWindow {
        start_ms: 5,
        end_ms: 5,
    }
    .to_string()
    .contains("[5, 5)"));
    assert!(SeriesError::DuplicateTimestamp {
        index: 1,
        timestamp_ms: 9,
    }
    .to_string()
    .contains("duplicate timestamp 9"));
    assert!(SeriesError::UnsortedTimestamp {
        index: 2,
        previous_ms: 9,
        current_ms: 1,
    }
    .to_string()
    .contains("9 -> 1"));
    assert!(SeriesError::EmptyBucket {
        index: 3,
        start_ms: 10,
        end_ms: 20,
    }
    .to_string()
    .contains("empty bucket 3 [10, 20)"));
    assert!(SeriesError::UnknownAggregation("median".to_owned())
        .to_string()
        .contains("\"median\""));
    // Variants the coverage audit found unreachable through the
    // public boundary (defensive guards): pin their Display text
    // directly so a wording regression is still caught.
    assert!(SeriesError::EmptyWindow {
        start_ms: 10,
        end_ms: 20,
    }
    .to_string()
    .contains("empty window [10, 20)"));
    assert!(SeriesError::ZeroDivisor
        .to_string()
        .contains("division by zero"));
    assert!(SeriesError::ZeroDuration
        .to_string()
        .contains("zero duration"));
    assert!(SeriesError::CountOutOfRange { count: 5 }
        .to_string()
        .contains("count 5 does not fit in u32"));
    assert!(SeriesError::DesignTooLarge {
        entries: 2_000_000,
        limit: MAX_DESIGN_ENTRIES,
    }
    .to_string()
    .contains("design too large: 2000000 entries"));
    assert!(SeriesError::TooManyFeatures {
        count: 11,
        limit: 10,
    }
    .to_string()
    .contains("too many feature entries: 11 requested, limit is 10"));
}

#[test]
fn every_variant_has_a_unique_stable_code_with_verbatim_message() {
    // One representative per SeriesError variant, with its stable
    // code (docs/api-reference.md §1.1). Adding a variant without
    // a code() arm fails to compile; adding one without a row here
    // (and in the docs table) fails this count/uniqueness check
    // together with the static guard in
    // verification/test_wasm_boundary.py.
    let cases: &[(SeriesError, &str)] = &[
        (SeriesError::EmptyInput, "EMPTY_INPUT"),
        (
            SeriesError::LengthMismatch {
                timestamps: 2,
                values: 1,
            },
            "LENGTH_MISMATCH",
        ),
        (SeriesError::NonFiniteValue { index: 7 }, "NON_FINITE_VALUE"),
        (SeriesError::NonFiniteResult, "NON_FINITE_RESULT"),
        (
            SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 9,
            },
            "DUPLICATE_TIMESTAMP",
        ),
        (
            SeriesError::UnsortedTimestamp {
                index: 2,
                previous_ms: 9,
                current_ms: 1,
            },
            "UNSORTED_TIMESTAMP",
        ),
        (
            SeriesError::UnknownOption("median".to_owned()),
            "UNKNOWN_OPTION",
        ),
        (
            SeriesError::UnknownAggregation("median".to_owned()),
            "UNKNOWN_AGGREGATION",
        ),
        (
            SeriesError::InvalidWindow {
                start_ms: 5,
                end_ms: 5,
            },
            "INVALID_WINDOW",
        ),
        (
            SeriesError::InvalidBucketWidth { bucket_ms: 0 },
            "INVALID_BUCKET_WIDTH",
        ),
        (SeriesError::InvalidStep { step_ms: 0 }, "INVALID_STEP"),
        (
            SeriesError::InvalidFoldStep { step: 0 },
            "INVALID_FOLD_STEP",
        ),
        (
            SeriesError::InvalidMaxGap { max_gap_ms: -1 },
            "INVALID_MAX_GAP",
        ),
        (
            SeriesError::InvalidRollingWindow { window_ms: 0 },
            "INVALID_ROLLING_WINDOW",
        ),
        (
            SeriesError::InvalidGapThreshold { threshold_ms: -1 },
            "INVALID_GAP_THRESHOLD",
        ),
        (
            SeriesError::EmptyWindow {
                start_ms: 10,
                end_ms: 20,
            },
            "EMPTY_WINDOW",
        ),
        (
            SeriesError::EmptyBucket {
                index: 3,
                start_ms: 10,
                end_ms: 20,
            },
            "EMPTY_BUCKET",
        ),
        (
            SeriesError::GridPointOutOfRange {
                timestamp_ms: 30,
                first_ms: 10,
                last_ms: 20,
            },
            "GRID_POINT_OUT_OF_RANGE",
        ),
        (
            SeriesError::GapTooLarge {
                index: 2,
                gap_ms: 5_000,
                max_gap_ms: 1_000,
            },
            "GAP_TOO_LARGE",
        ),
        (SeriesError::ZeroDivisor, "ZERO_DIVISOR"),
        (SeriesError::ZeroDuration, "ZERO_DURATION"),
        (SeriesError::ArithmeticOverflow, "ARITHMETIC_OVERFLOW"),
        (
            SeriesError::TooManyPoints {
                count: 2_000_000,
                limit: MAX_RESAMPLED_POINTS,
            },
            "TOO_MANY_POINTS",
        ),
        (
            SeriesError::CountOutOfRange { count: 5 },
            "COUNT_OUT_OF_RANGE",
        ),
        (
            SeriesError::UnknownRegression("C".to_owned()),
            "UNKNOWN_REGRESSION",
        ),
        (
            SeriesError::UnknownSeasonalModel("geometric".to_owned()),
            "UNKNOWN_SEASONAL_MODEL",
        ),
        (SeriesError::ZeroVariance, "ZERO_VARIANCE"),
        (
            SeriesError::LagTooLarge {
                max_lag: 10,
                max_allowed: 9,
            },
            "LAG_TOO_LARGE",
        ),
        (
            SeriesError::InvalidPeriod {
                period: 6,
                observations: 10,
            },
            "INVALID_PERIOD",
        ),
        (
            SeriesError::InsufficientObservations {
                observations: 2,
                parameters: 5,
            },
            "INSUFFICIENT_OBSERVATIONS",
        ),
        (SeriesError::SingularDesign, "SINGULAR_DESIGN"),
        (SeriesError::ZeroResidualVariance, "ZERO_RESIDUAL_VARIANCE"),
        (
            SeriesError::NonPositiveValue { index: 3 },
            "NON_POSITIVE_VALUE",
        ),
        (
            SeriesError::DesignTooLarge {
                entries: 2_000_000,
                limit: MAX_DESIGN_ENTRIES,
            },
            "DESIGN_TOO_LARGE",
        ),
        (SeriesError::InvalidLag { lag: 0 }, "INVALID_LAG"),
        (
            SeriesError::UnknownSelectionMethod("kendall".to_owned()),
            "UNKNOWN_SELECTION_METHOD",
        ),
        (
            SeriesError::InvalidSelectionThreshold {
                threshold: f64::NAN,
            },
            "INVALID_SELECTION_THRESHOLD",
        ),
        (
            SeriesError::UnknownSelectionThresholdMode("above".to_owned()),
            "UNKNOWN_SELECTION_THRESHOLD_MODE",
        ),
        (
            SeriesError::UnknownMutualInfoMode("categorical".to_owned()),
            "UNKNOWN_MUTUAL_INFO_MODE",
        ),
        (
            SeriesError::InvalidFeatureShape {
                entries: 2,
                rows: 3,
                n_features: 2,
            },
            "INVALID_FEATURE_SHAPE",
        ),
        (
            SeriesError::InsufficientSamples {
                required: 2,
                actual: 1,
            },
            "INSUFFICIENT_SAMPLES",
        ),
        (
            SeriesError::NoRepeatedLabel {
                rows: 4,
                distinct_labels: 4,
            },
            "NO_REPEATED_LABEL",
        ),
        (
            SeriesError::TooManyFeatures {
                count: 11,
                limit: 10,
            },
            "TOO_MANY_FEATURES",
        ),
        (
            SeriesError::InvalidHorizon { horizon: 0 },
            "INVALID_HORIZON",
        ),
        (
            SeriesError::TooManyForecasts {
                horizon: 2_000_000,
                limit: MAX_FORECAST_POINTS,
            },
            "TOO_MANY_FORECASTS",
        ),
        (SeriesError::InvalidOrder { order: 0 }, "INVALID_ORDER"),
        (
            SeriesError::InvalidForecastPeriod {
                period: 0,
                observations: 10,
            },
            "INVALID_FORECAST_PERIOD",
        ),
        (
            SeriesError::ZeroActualValue { index: 4 },
            "ZERO_ACTUAL_VALUE",
        ),
        (
            SeriesError::TooMuchWork {
                operation: "rolling_mean_series",
                work: 18_003_000,
                limit: MAX_ROLLING_WINDOW_SAMPLES,
            },
            "TOO_MUCH_WORK",
        ),
        (
            SeriesError::UnknownAutolagMethod("aic".to_owned()),
            "UNKNOWN_AUTOLAG_METHOD",
        ),
        (
            SeriesError::InvalidExogShape {
                entries: 3,
                observations: 10,
                n_exog: 2,
            },
            "INVALID_EXOG_SHAPE",
        ),
        (
            SeriesError::UnknownKpssRegression("n".to_owned()),
            "UNKNOWN_KPSS_REGRESSION",
        ),
        (
            SeriesError::UnknownKpssLagsMode("fixed".to_owned()),
            "UNKNOWN_KPSS_LAGS_MODE",
        ),
        (
            SeriesError::UnknownExtrapolateTrend("all".to_owned()),
            "UNKNOWN_EXTRAPOLATE_TREND",
        ),
        (
            SeriesError::FrequencyPeriodUnknown {
                label: "15min".to_owned(),
            },
            "FREQUENCY_PERIOD_UNKNOWN",
        ),
        (
            SeriesError::UnknownCalendarPeriod("hour".to_owned()),
            "UNKNOWN_CALENDAR_PERIOD",
        ),
        (SeriesError::TooFewSeries { n_series: 1 }, "TOO_FEW_SERIES"),
        (
            SeriesError::InvalidTargetIndex {
                target_index: 3,
                n_series: 3,
            },
            "INVALID_TARGET_INDEX",
        ),
        (
            SeriesError::UnknownForecastCriterion("aic".to_owned()),
            "UNKNOWN_FORECAST_CRITERION",
        ),
        (
            SeriesError::UnknownForecastTransform("sqrt".to_owned()),
            "UNKNOWN_FORECAST_TRANSFORM",
        ),
        (
            SeriesError::UnknownForecastScale("robust".to_owned()),
            "UNKNOWN_FORECAST_SCALE",
        ),
        (
            SeriesError::InvalidBoxCoxLambda {
                lambda: f64::INFINITY,
            },
            "INVALID_BOX_COX_LAMBDA",
        ),
        (
            SeriesError::NonPositiveTransformValue { index: 3 },
            "NON_POSITIVE_TRANSFORM_VALUE",
        ),
        (
            SeriesError::EmptyCandidateSelection,
            "EMPTY_CANDIDATE_SELECTION",
        ),
        (
            SeriesError::DuplicatePeriodCandidate { period: 12 },
            "DUPLICATE_PERIOD_CANDIDATE",
        ),
        (
            SeriesError::InvalidMaxOrder { max_order: 0 },
            "INVALID_MAX_ORDER",
        ),
        (
            SeriesError::NonPositiveVariance { index: 4 },
            "NON_POSITIVE_VARIANCE",
        ),
        (SeriesError::GarchNonConvergence, "GARCH_NON_CONVERGENCE"),
    ];
    assert_eq!(cases.len(), 68, "one row per SeriesError variant");
    let mut codes: Vec<&str> = cases.iter().map(|(_, code)| *code).collect();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes.len(), cases.len(), "error codes must be unique");
    for (error, expected_code) in cases {
        assert_eq!(error.code(), *expected_code, "{error}");
        // The boundary message is `[CODE] ` + the Display text
        // verbatim, so substring matching on the prose (existing
        // tests, the Node example, golden expect_error cases)
        // keeps working unchanged.
        assert_eq!(
            error.boundary_message(),
            format!("[{expected_code}] {error}"),
            "{error}"
        );
        assert!(
            error.boundary_message().contains(&error.to_string()),
            "{error}"
        );
    }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
    let allowed = tolerance + tolerance * expected.abs();
    assert!(
        (actual - expected).abs() <= allowed,
        "{context}: actual {actual} differs from expected {expected} \
         by more than {tolerance}"
    );
}

fn assert_close_slice(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected).enumerate() {
        assert_close(
            *actual_value,
            *expected_value,
            tolerance,
            &format!("{context}[{index}]"),
        );
    }
}

/// Reference SSE over a collecting runner's fitted slice (test
/// only): the streaming objectives must reproduce this exactly.
fn sse_of_fitted(values: &[f64], fitted: &[f64]) -> f64 {
    if values.len() != fitted.len() {
        return f64::INFINITY;
    }
    let mut total = 0.0_f64;
    for (&actual, &prediction) in values.iter().zip(fitted) {
        let error = actual - prediction;
        if !error.is_finite() {
            return f64::INFINITY;
        }
        total += error * error;
        if !total.is_finite() {
            return f64::INFINITY;
        }
    }
    total
}

#[test]
fn descriptive_stats_match_scipy_population_moments() {
    // scipy.stats.skew([1,2,3,10]) = 1.0182337649086284,
    // kurtosis(fisher=True) = -0.7696, population std = 3.5355339059327378.
    let stats =
        compute_descriptive_stats(&[0, 1_000, 2_000, 3_000], &[1.0, 2.0, 3.0, 10.0], 0, false)
            .unwrap();
    assert_eq!(stats.count, 4);
    assert_eq!(stats.sum, 16.0);
    assert_eq!(stats.min, 1.0);
    assert_eq!(stats.max, 10.0);
    assert_eq!(stats.mean, 4.0);
    assert_close(stats.std, 3.535_533_905_932_737_8, 1e-12, "std");
    assert_close(stats.skew, 1.018_233_764_908_628_4, 1e-12, "skew");
    assert_close(
        stats.kurtosis_excess,
        -0.769_600_000_000_000_1,
        1e-12,
        "kurtosis",
    );
    // Symmetric [1,2,3,4]: skew 0, excess kurtosis -1.36 exactly in
    // exact arithmetic (m2 = 1.25, m4 = 2.5625).
    let symmetric =
        compute_descriptive_stats(&[0, 1, 2, 3], &[1.0, 2.0, 3.0, 4.0], 0, false).unwrap();
    assert_close(symmetric.std, 1.118_033_988_749_895, 1e-12, "symmetric std");
    assert_close(symmetric.skew, 0.0, 1e-12, "symmetric skew");
    assert_close(
        symmetric.kurtosis_excess,
        -1.36,
        1e-12,
        "symmetric kurtosis",
    );
}

#[test]
fn descriptive_stats_reject_constant_single_and_invalid() {
    // Constant and single-point series: skew/kurtosis undefined
    // (SciPy returns NaN); the contract errors with ZeroVariance.
    assert_eq!(
        compute_descriptive_stats(&[0, 1, 2], &[7.0, 7.0, 7.0], 0, false),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_descriptive_stats(&[1_700], &[42.0], 0, false),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_descriptive_stats(&[0, 1], &[1.0e308, 1.0e308], 0, false),
        Err(SeriesError::ZeroVariance)
    );
    // Non-constant, so the moments pass; the raw sum then overflows
    // in finite_sum (the scaled moments above stay finite).
    assert_eq!(
        compute_descriptive_stats(&[0, 1, 2], &[1.0e308, 1.0e308, 0.0], 0, false),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_descriptive_stats(&[], &[], 0, false),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_descriptive_stats(&[0, 0], &[1.0, 2.0], 0, false),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
    assert_eq!(
        compute_descriptive_stats(&[0, 1], &[1.0, f64::NAN], 0, false),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
}

#[test]
fn parse_adf_regression_and_seasonal_model_are_explicit() {
    assert_eq!(parse_adf_regression("n"), Ok(AdfRegression::None));
    assert_eq!(parse_adf_regression(" c "), Ok(AdfRegression::Constant));
    assert_eq!(parse_adf_regression("ct"), Ok(AdfRegression::ConstantTrend));
    assert_eq!(
        parse_adf_regression("ctt"),
        Ok(AdfRegression::ConstantTrendQuadratic)
    );
    assert_eq!(
        parse_adf_regression("C"),
        Err(SeriesError::UnknownRegression("C".to_owned()))
    );
    assert_eq!(
        parse_adf_regression(""),
        Err(SeriesError::UnknownRegression(String::new()))
    );
    assert_eq!(
        parse_seasonal_model("additive"),
        Ok(SeasonalModel::Additive)
    );
    assert_eq!(
        parse_seasonal_model(" multiplicative "),
        Ok(SeasonalModel::Multiplicative)
    );
    assert_eq!(
        parse_seasonal_model(""),
        Err(SeriesError::UnknownSeasonalModel(String::new()))
    );
    assert_eq!(
        parse_seasonal_model("Additive"),
        Err(SeriesError::UnknownSeasonalModel("Additive".to_owned()))
    );
}

#[test]
fn rolling_std_is_population_std_over_trailing_window() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    // (t-2000, t]: [1]->0, [1,2]->0.5, [2,3]->0.5, [3,4]->0.5.
    assert_eq!(
        compute_rolling_std(&timestamps, &values, 2_000),
        Ok(vec![0.0, 0.5, 0.5, 0.5])
    );
    // Across a large gap the window holds only its anchor: std 0.
    assert_eq!(
        compute_rolling_std(&[0, 100_000], &[10.0, 20.0], 1_000),
        Ok(vec![0.0, 0.0])
    );
    assert_eq!(compute_rolling_std(&[5], &[42.0], 1_000), Ok(vec![0.0]));
    // Only the requested aggregate is computed: a constant window
    // of huge values has std 0 even though its sum would overflow.
    assert_eq!(
        compute_rolling_std(&[0, 1], &[1.0e308, 1.0e308], 10),
        Ok(vec![0.0, 0.0])
    );
    assert_eq!(
        compute_rolling_std(&timestamps, &values, 0),
        Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
    );
    assert_eq!(
        compute_rolling_std(&[], &[], 1_000),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_rolling_std(&[0, 0], &[1.0, 2.0], 10),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
}

#[test]
fn autocorrelation_matches_statsmodels_adjusted_false() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    let actual = compute_autocorrelation(&timestamps, &values, 5, false, false, 0.0, true).unwrap();
    assert_close_slice(
        &actual,
        &[
            1.0,
            0.7,
            0.412_121_212_121_212_05,
            0.148_484_848_484_848_47,
            -0.078_787_878_787_878_82,
            -0.257_575_757_575_757_6,
        ],
        1e-12,
        "acf",
    );
}

#[test]
fn autocorrelation_edge_cases_and_lag_domain() {
    // Lag 0 is defined ([1.0]) even for constant/single series.
    assert_eq!(
        compute_autocorrelation(&[0, 1, 2], &[5.0, 5.0, 5.0], 0, false, false, 0.0, true),
        Ok(vec![1.0])
    );
    assert_eq!(
        compute_autocorrelation(&[7], &[3.0], 0, false, false, 0.0, true),
        Ok(vec![1.0])
    );
    // Lag >= 1 needs lag < n: error, not statsmodels' silent clamp.
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(
        compute_autocorrelation(&timestamps, &values, 10, false, false, 0.0, true),
        Err(SeriesError::LagTooLarge {
            max_lag: 10,
            max_allowed: 9,
        })
    );
    assert_eq!(
        compute_autocorrelation(&[0, 1, 2], &[1.0, 1.0, 1.0], 1, false, false, 0.0, true),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_autocorrelation(&[], &[], 0, false, false, 0.0, true),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_autocorrelation(&[0, 0], &[1.0, 2.0], 1, false, false, 0.0, true),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
}

#[test]
fn pacf_matches_statsmodels_ywadjusted_default() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    let actual =
        compute_partial_autocorrelation(&timestamps, &values, 5, "ywadjusted", 0.0).unwrap();
    assert_close_slice(
        &actual,
        &[
            1.0,
            0.777_777_777_777_777_8,
            -0.227_272_727_272_727_51,
            -0.274_509_803_921_568_6,
            -0.360_706_860_706_860_75,
            -0.547_038_327_526_132_4,
        ],
        1e-12,
        "pacf",
    );
}

#[test]
fn pacf_edge_cases_and_lag_domain() {
    assert_eq!(
        compute_partial_autocorrelation(&[0, 1, 2], &[5.0, 5.0, 5.0], 0, "ywadjusted", 0.0),
        Ok(vec![1.0])
    );
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    // statsmodels domain: nlags <= n // 2.
    assert_eq!(
        compute_partial_autocorrelation(&timestamps, &values, 6, "ywadjusted", 0.0),
        Err(SeriesError::LagTooLarge {
            max_lag: 6,
            max_allowed: 5,
        })
    );
    assert_eq!(
        compute_partial_autocorrelation(&[0, 1, 2], &[1.0, 1.0, 1.0], 1, "ywadjusted", 0.0),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_partial_autocorrelation(&[7], &[3.0], 1, "ywadjusted", 0.0),
        Err(SeriesError::LagTooLarge {
            max_lag: 1,
            max_allowed: 0,
        })
    );
}

#[test]
fn descriptive_stats_sample_and_bias_corrected_match_scipy() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 10.0];
    // SciPy: std(ddof=1) = 4.08248290463863,
    // skew(bias=False) = 1.763632614803888,
    // kurtosis(bias=False) = 3.228 (Fisher excess).
    let both = compute_descriptive_stats(&timestamps, &values, 1, true).unwrap();
    assert_close(both.std, 4.082_482_904_638_63, 1e-12, "sample std");
    assert_close(both.skew, 1.763_632_614_803_888, 1e-12, "bias-free skew");
    assert_close(
        both.kurtosis_excess,
        3.228_000_000_000_001,
        1e-12,
        "bias-free kurtosis",
    );
    // The options are independent: ddof=1 alone keeps the biased
    // skew/kurtosis, bias correction alone keeps the population std.
    let sample_only = compute_descriptive_stats(&timestamps, &values, 1, false).unwrap();
    assert_close(
        sample_only.std,
        4.082_482_904_638_63,
        1e-12,
        "sample std only",
    );
    assert_close(
        sample_only.skew,
        1.018_233_764_908_628_4,
        1e-12,
        "biased skew",
    );
    assert_close(
        sample_only.kurtosis_excess,
        -0.769_600_000_000_000_1,
        1e-12,
        "biased kurtosis",
    );
    let bias_only = compute_descriptive_stats(&timestamps, &values, 0, true).unwrap();
    assert_close(
        bias_only.std,
        3.535_533_905_932_737_8,
        1e-12,
        "population std",
    );
    assert_close(
        bias_only.skew,
        1.763_632_614_803_888,
        1e-12,
        "bias-free skew",
    );
    // Symmetric series: bias-free kurtosis -1.2 (n=4 gate applies).
    let symmetric =
        compute_descriptive_stats(&[0, 1, 2, 3], &[1.0, 2.0, 3.0, 4.0], 1, true).unwrap();
    assert_close(
        symmetric.kurtosis_excess,
        -1.2,
        1e-12,
        "symmetric bias-free kurtosis",
    );
}

#[test]
fn descriptive_stats_bias_correction_small_sample_gates_match_scipy() {
    // SciPy gates: skew corrects only for n > 2 (here [0,0,1] biased
    // skew 0.7071... corrects to sqrt(6) * that = 1.7320508...),
    // kurtosis only for n > 3 (n=3 keeps the biased -1.5).
    let three = compute_descriptive_stats(&[0, 1, 2], &[0.0, 0.0, 1.0], 0, true).unwrap();
    assert_close(three.skew, 1.732_050_807_568_877_2, 1e-12, "n=3 skew");
    assert_close(three.kurtosis_excess, -1.5, 1e-12, "n=3 kurtosis gate");
    // n=2: neither correction applies (SciPy returns the biased
    // values 0 and -2).
    let two = compute_descriptive_stats(&[0, 1], &[1.0, 3.0], 1, true).unwrap();
    assert_close(two.std, core::f64::consts::SQRT_2, 1e-12, "n=2 sample std");
    assert_close(two.skew, 0.0, 1e-12, "n=2 skew gate");
    assert_close(two.kurtosis_excess, -2.0, 1e-12, "n=2 kurtosis gate");
}

#[test]
fn descriptive_stats_reject_invalid_ddof_and_single_sample_sample_std() {
    assert_eq!(
        compute_descriptive_stats(&[0, 1, 2], &[1.0, 2.0, 3.0], 2, false),
        Err(SeriesError::InvalidDdof { ddof: 2 })
    );
    // n=1 under ddof=1: a defined error, never NaN (SciPy returns
    // NaN for the sample std of one sample).
    assert_eq!(
        compute_descriptive_stats(&[1_700], &[42.0], 1, false),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1
        })
    );
    assert_eq!(
        compute_descriptive_stats(&[1_700], &[42.0], 1, true),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1
        })
    );
    // Constant series under ddof=1 still reports zero variance.
    assert_eq!(
        compute_descriptive_stats(&[0, 1, 2], &[7.0, 7.0, 7.0], 1, true),
        Err(SeriesError::ZeroVariance)
    );
    // The stable code + message rendering for the new variants.
    assert!(
        compute_descriptive_stats(&[0, 1, 2], &[1.0, 2.0, 3.0], 2, false)
            .unwrap_err()
            .boundary_message()
            .starts_with("[INVALID_DDOF] invalid ddof 2")
    );
}

#[test]
fn autocorrelation_adjusted_and_fft_match_statsmodels() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    // statsmodels acf(adjusted=True, fft=False) on 1..=10.
    let adjusted =
        compute_autocorrelation(&timestamps, &values, 5, true, false, 0.0, true).unwrap();
    assert_close_slice(
        &adjusted,
        &[
            1.0,
            0.777_777_777_777_777_8,
            0.515_151_515_151_515_1,
            0.212_121_212_121_212_13,
            -0.131_313_131_313_131_33,
            -0.515_151_515_151_515_1,
        ],
        1e-12,
        "acf adjusted",
    );
    // fft=True computes the same sums via FFT: adjusted=False
    // values to FFT rounding.
    let via_fft = compute_autocorrelation(&timestamps, &values, 5, false, true, 0.0, true).unwrap();
    assert_close_slice(
        &via_fft,
        &[
            1.0,
            0.7,
            0.412_121_212_121_212_05,
            0.148_484_848_484_848_47,
            -0.078_787_878_787_878_82,
            -0.257_575_757_575_757_6,
        ],
        1e-12,
        "acf fft",
    );
    // fft=True with adjusted=True combines both options.
    let both = compute_autocorrelation(&timestamps, &values, 5, true, true, 0.0, true).unwrap();
    assert_close_slice(&both, &adjusted, 1e-12, "acf adjusted+fft");
}

#[test]
fn autocorrelation_confint_bands_match_statsmodels() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    // statsmodels acf(alpha=0.05, bartlett_confint=True): flat
    // [acf, lower, upper], bands centred on the ACF values.
    let bartlett =
        compute_autocorrelation(&timestamps, &values, 5, false, false, 0.05, true).unwrap();
    assert_eq!(bartlett.len(), 18);
    assert_close_slice(
        &bartlett[6..12],
        &[
            1.0,
            0.080_204_967_695_438_4,
            -0.460_007_704_093_264_1,
            -0.795_495_294_869_655_6,
            -1.031_697_956_374_823_6,
            -1.212_984_994_511_148_8,
        ],
        1e-9,
        "acf Bartlett lower",
    );
    assert_close_slice(
        &bartlett[12..18],
        &[
            1.0,
            1.319_795_032_304_561_5,
            1.284_250_128_335_688_2,
            1.092_464_991_839_352_5,
            0.874_122_198_799_066,
            0.697_833_479_359_633_7,
        ],
        1e-9,
        "acf Bartlett upper",
    );
    // White-noise (bartlett_confint=False): lag-0 band is
    // 1 +/- z/sqrt(n), statsmodels' scalar-variance behaviour.
    let white =
        compute_autocorrelation(&timestamps, &values, 5, false, false, 0.05, false).unwrap();
    assert_close(
        white[6],
        0.380_204_967_695_438_4,
        1e-9,
        "acf white lag0 lower",
    );
    assert_close(
        white[12],
        1.619_795_032_304_561_6,
        1e-9,
        "acf white lag0 upper",
    );
    assert_close(white[7], bartlett[7], 1e-12, "lag1 bands agree");
    // Lag 0 with bands: Bartlett degenerates to [1, 1]; white keeps
    // the 1 +/- z/sqrt(n) lag-0 band. Defined even for constant
    // series, like the bare lag-0 convention.
    assert_eq!(
        compute_autocorrelation(&[0, 1, 2], &[5.0, 5.0, 5.0], 0, false, false, 0.05, true),
        Ok(vec![1.0, 1.0, 1.0])
    );
    let lag0_white =
        compute_autocorrelation(&timestamps, &values, 0, false, false, 0.05, false).unwrap();
    assert_eq!(lag0_white.len(), 3);
    assert_close(
        lag0_white[1],
        0.380_204_967_695_438_4,
        1e-9,
        "lag0 white lower",
    );
    assert_close(
        lag0_white[2],
        1.619_795_032_304_561_6,
        1e-9,
        "lag0 white upper",
    );
}

#[test]
fn autocorrelation_rejects_invalid_alpha() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    for alpha in [1.0, 1.5, -0.05, f64::INFINITY] {
        assert_eq!(
            compute_autocorrelation(&timestamps, &values, 2, false, false, alpha, true),
            Err(SeriesError::InvalidConfintAlpha { alpha }),
            "alpha {alpha}"
        );
    }
    // NaN alpha carries no comparable payload: match on the variant.
    assert!(matches!(
        compute_autocorrelation(&timestamps, &values, 2, false, false, f64::NAN, true),
        Err(SeriesError::InvalidConfintAlpha { .. })
    ));
    // Invalid alpha is rejected even before the lag domain.
    assert!(matches!(
        compute_autocorrelation(&timestamps, &values, 10, false, false, 2.0, true),
        Err(SeriesError::InvalidConfintAlpha { .. })
    ));
    assert!(
        compute_autocorrelation(&timestamps, &values, 2, false, false, 1.0, true)
            .unwrap_err()
            .boundary_message()
            .starts_with("[INVALID_CONFINT_ALPHA] invalid confidence alpha 1")
    );
}

#[test]
fn pacf_ols_and_ld_match_statsmodels() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    // statsmodels pacf(method="ols") lag 1 on 1..=10 is an exact
    // linear-trend fit (coefficient 1.0); lag >= 2 on this series is
    // exactly collinear (x_{t-2} = x_{t-1} - 1), so the contract
    // errors SingularDesign where statsmodels' SVD solve returns a
    // minimum-norm coefficient (documented deviation).
    let ols1 = compute_partial_autocorrelation(&timestamps, &values, 1, "ols", 0.0).unwrap();
    assert_close_slice(&ols1, &[1.0, 1.0], 1e-12, "pacf ols lag1");
    assert_eq!(
        compute_partial_autocorrelation(&timestamps, &values, 3, "ols", 0.0),
        Err(SeriesError::SingularDesign)
    );
    // statsmodels pacf(method="ols") on a non-degenerate series.
    let sci_values = [2.0, 8.0, 0.0, 4.0, 1.0, 9.0, 9.0, 0.0];
    let sci_ts: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let sci_ols = compute_partial_autocorrelation(&sci_ts, &sci_values, 3, "ols", 0.0).unwrap();
    assert_close_slice(
        &sci_ols,
        &[
            1.0,
            -0.395_312_5,
            -0.283_840_066_638_901,
            -1.593_848_776_022_762_4,
        ],
        1e-9,
        "pacf ols series",
    );
    // "ld" and "ywadjusted" (and "" for the default) agree exactly:
    // same adjusted autocovariances, same recursion.
    let ld = compute_partial_autocorrelation(&timestamps, &values, 5, "ld", 0.0).unwrap();
    let yw = compute_partial_autocorrelation(&timestamps, &values, 5, "ywadjusted", 0.0).unwrap();
    let default = compute_partial_autocorrelation(&timestamps, &values, 5, "", 0.0).unwrap();
    assert_eq!(ld, yw);
    assert_eq!(default, yw);
}

#[test]
fn pacf_confint_bands_match_statsmodels() {
    let values = [2.0, 8.0, 0.0, 4.0, 1.0, 9.0, 9.0, 0.0];
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    // statsmodels pacf(method="ols", alpha=0.05): flat
    // [pacf, lower, upper], lag-0 band degenerate.
    let banded = compute_partial_autocorrelation(&timestamps, &values, 3, "ols", 0.05).unwrap();
    assert_eq!(banded.len(), 12);
    assert_close_slice(
        &banded[4..8],
        &[
            1.0,
            -1.088_264_412_174_839_3,
            -0.976_791_978_813_74,
            -2.286_800_688_197_601_5,
        ],
        1e-9,
        "pacf lower",
    );
    assert_close_slice(
        &banded[8..12],
        &[
            1.0,
            0.297_639_412_174_838_8,
            0.409_111_845_535_938,
            -0.900_896_863_847_923_4,
        ],
        1e-9,
        "pacf upper",
    );
    assert_eq!(
        compute_partial_autocorrelation(&[0, 1, 2], &[5.0, 5.0, 5.0], 0, "ols", 0.05),
        Ok(vec![1.0, 1.0, 1.0])
    );
}

#[test]
fn pacf_methods_reject_unknown_constant_and_short_ols() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(
        compute_partial_autocorrelation(&timestamps, &values, 2, "burg", 0.0),
        Err(SeriesError::UnknownPacfMethod("burg".to_owned()))
    );
    assert!(
        compute_partial_autocorrelation(&timestamps, &values, 2, "burg", 0.0)
            .unwrap_err()
            .boundary_message()
            .starts_with("[UNKNOWN_PACF_METHOD] unknown PACF method \"burg\"")
    );
    // Constant series: every method errors (never NaN).
    for method in ["ywadjusted", "ld", "ols"] {
        assert_eq!(
            compute_partial_autocorrelation(&[0, 1, 2, 3], &[4.0, 4.0, 4.0, 4.0], 1, method, 0.0),
            Err(SeriesError::ZeroVariance),
            "method {method}"
        );
    }
    // OLS short series: lag 5 on n=10 leaves 5 rows for 6 parameters.
    assert_eq!(
        compute_partial_autocorrelation(&timestamps, &values, 5, "ols", 0.0),
        Err(SeriesError::InsufficientObservations {
            observations: 5,
            parameters: 6
        })
    );
    // Invalid alpha under every method.
    assert!(matches!(
        compute_partial_autocorrelation(&timestamps, &values, 2, "ld", 1.0),
        Err(SeriesError::InvalidConfintAlpha { .. })
    ));
}

#[test]
fn normal_ppf_matches_scipy() {
    for (p, expected) in [
        (0.5, 0.0),
        (0.975, 1.959_963_984_540_054),
        (0.025, -1.959_963_984_540_054_5),
        (0.95, 1.644_853_626_951_472_2),
        (0.999, 3.090_232_306_167_813),
        (0.001, -3.090_232_306_167_813),
    ] {
        assert_close(normal_ppf(p), expected, 1e-12, "norm.ppf");
        assert_close(normal_cdf(normal_ppf(p)), p, 1e-12, "Phi(ppf(p))");
    }
}

#[test]
fn normal_cdf_matches_known_values() {
    for (z, expected) in [
        (0.0, 0.5),
        (1.0, 0.841_344_746_068_542_9),
        (-2.5, 0.006_209_665_325_776_132),
        (4.0, 0.999_968_328_758_166_9),
        (-4.0, 3.167_124_183_311_986e-05),
    ] {
        assert_close(normal_cdf(z), expected, 1e-12, "Phi(z)");
    }
}

#[test]
fn adf_matches_statsmodels_for_each_regression() {
    // Expected values from statsmodels adfuller(..., autolag=None)
    // on this literal series (see verification harness).
    let values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    // (regression, lag, statistic, p_value, [crit1, crit5, crit10], nobs)
    type AdfCase = (&'static str, u32, f64, f64, [f64; 3], usize);
    let cases: [AdfCase; 4] = [
        (
            "n",
            0,
            2.518_914_660_923_311,
            0.998_253_833_656_815_9,
            [
                -2.647_149_274_673_008,
                -1.952_983_049_735_536_5,
                -1.609_848_512_854_155_5,
            ],
            29,
        ),
        (
            "c",
            2,
            -1.971_481_883_985_314,
            0.299_215_551_062_605,
            [
                -3.699_607_973_886_094_3,
                -2.976_430_346_999_949_4,
                -2.627_601_001_371_742,
            ],
            27,
        ),
        (
            "ct",
            0,
            -7.223_567_155_103_84,
            4.384_706_328_140_125e-09,
            [
                -4.310_249_113_534_79,
                -3.574_487_884_292_098_6,
                -3.221_793_310_508_836,
            ],
            29,
        ),
        (
            "ctt",
            2,
            -3.916_671_135_252_108_6,
            0.039_819_226_012_778_98,
            [
                -4.866_428_369_151_044,
                -4.074_262_138_393_538,
                -3.699_290_503_480_16,
            ],
            27,
        ),
    ];
    for (regression, lag, statistic, p_value, critical, observations) in cases {
        let result = compute_augmented_dickey_fuller(&timestamps, &values, lag, regression)
            .unwrap_or_else(|error| panic!("ADF {regression}/{lag} failed: {error}"));
        let context = format!("adf {regression}/{lag}");
        assert_close(result.statistic, statistic, 1e-8, &context);
        assert_close(result.p_value, p_value, 1e-8, &context);
        assert_close(result.critical_1pct, critical[0], 1e-12, &context);
        assert_close(result.critical_5pct, critical[1], 1e-12, &context);
        assert_close(result.critical_10pct, critical[2], 1e-12, &context);
        assert_eq!(result.observations, observations, "{context}: nobs");
    }
}

#[test]
fn adf_rejects_constant_singular_perfect_and_invalid() {
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    // Constant series: statsmodels raises "x is constant".
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps[..10], &[4.0; 10], 0, "c"),
        Err(SeriesError::ZeroVariance)
    );
    // Perfect fit: Delta y is the constant 1 for a linear series.
    let linear: Vec<f64> = (1..=12).map(f64::from).collect();
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps, &linear, 0, "c"),
        Err(SeriesError::ZeroResidualVariance)
    );
    // Singular: for 2^t the level column is exactly twice the
    // lagged-difference column (regression "n", lag 1).
    let exponential: Vec<f64> = (0..12).map(|i| f64::from(1 << i)).collect();
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps, &exponential, 1, "n"),
        Err(SeriesError::SingularDesign)
    );
    // Unknown / mis-cased regression strings are errors.
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps, &linear, 0, "C"),
        Err(SeriesError::UnknownRegression("C".to_owned()))
    );
    // Lag domain: n=10, "c" (ntrend=1) allows lag <= 5 - 1 - 1 = 3.
    let timestamps10: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values10: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps10, &values10, 4, "c"),
        Err(SeriesError::LagTooLarge {
            max_lag: 4,
            max_allowed: 3,
        })
    );
    assert_eq!(
        compute_augmented_dickey_fuller(&[], &[], 0, "c"),
        Err(SeriesError::EmptyInput)
    );
}

#[test]
fn adf_autolag_matches_statsmodels_inferred_and_explicit_caps() {
    // Expected values from statsmodels adfuller(autolag=...) on this
    // literal series; max_lag=0 in autolag mode is the inferred cap
    // ceil(12 * (30/100)^(1/4)) = ceil(8.87..) = 9 (domain-capped
    // identically), and the search reruns at the used lag.
    let values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    // (autolag, max_lag, statistic, p_value, used_lag, observations)
    let cases: [(&str, u32, f64, f64, usize, usize); 6] = [
        (
            "AIC",
            0,
            -2.764_066_831_140_901_6,
            0.063_592_710_767_797_36,
            5,
            24,
        ),
        (
            "BIC",
            0,
            -1.971_481_883_985_312_5,
            0.299_215_551_062_605_67,
            2,
            27,
        ),
        (
            "t-stat",
            0,
            -2.764_066_831_140_901_6,
            0.063_592_710_767_797_36,
            5,
            24,
        ),
        (
            "AIC",
            4,
            -1.993_510_136_553_403_6,
            0.289_425_908_089_326_5,
            4,
            25,
        ),
        (
            "BIC",
            4,
            -1.971_481_883_985_312_5,
            0.299_215_551_062_605_67,
            2,
            27,
        ),
        (
            "t-stat",
            4,
            -1.993_510_136_553_403_6,
            0.289_425_908_089_326_5,
            4,
            25,
        ),
    ];
    for (autolag, max_lag, statistic, p_value, used_lag, observations) in cases {
        let result = compute_augmented_dickey_fuller_options(
            &timestamps,
            &values,
            max_lag,
            "c",
            autolag,
            &[],
            0,
        )
        .unwrap_or_else(|error| panic!("ADF autolag {autolag}/{max_lag} failed: {error}"));
        let context = format!("adf autolag {autolag}/{max_lag}");
        assert_close(result.statistic, statistic, 1e-8, &context);
        assert_close(result.p_value, p_value, 1e-8, &context);
        assert_eq!(result.used_lag, used_lag, "{context}: used lag");
        assert_eq!(result.observations, observations, "{context}: nobs");
        // The fencepost search result equals the explicit-lag fit at
        // the used lag exactly (same rerun design).
        let explicit =
            compute_augmented_dickey_fuller(&timestamps, &values, used_lag as u32, "c").unwrap();
        assert_close(result.statistic, explicit.statistic, 1e-12, &context);
    }
    // Explicit mode via the options entry point is the historical fit.
    let explicit =
        compute_augmented_dickey_fuller_options(&timestamps, &values, 2, "c", "none", &[], 0)
            .unwrap();
    assert_eq!(explicit.used_lag, 2);
    assert_close(
        explicit.statistic,
        -1.971_481_883_985_314,
        1e-8,
        "adf explicit none",
    );
    // Unknown / mis-cased autolag spellings are errors.
    assert_eq!(
        compute_augmented_dickey_fuller_options(&timestamps, &values, 2, "c", "aic", &[], 0),
        Err(SeriesError::UnknownAutolagMethod("aic".to_owned()))
    );
    // Autolag search cap outside the domain: n=30, "c" allows
    // lag <= 15 - 1 - 1 = 13.
    assert_eq!(
        compute_augmented_dickey_fuller_options(&timestamps, &values, 14, "c", "AIC", &[], 0),
        Err(SeriesError::LagTooLarge {
            max_lag: 14,
            max_allowed: 13,
        })
    );
    // Inferred cap below zero on a 3-point series: the Schwert rule
    // gives ceil(12 * (3/100)^(1/4)) = 5, the domain cap is -1.
    assert_eq!(
        compute_augmented_dickey_fuller_options(
            &[0, 1_000, 2_000],
            &[1.0, 3.0, 2.0],
            0,
            "c",
            "AIC",
            &[],
            0
        ),
        Err(SeriesError::LagTooLarge {
            max_lag: 5,
            max_allowed: -1,
        })
    );
    // Autolag design cap: n=3000 at search lag 1000 fits ~2e6 design
    // entries in the largest candidate, over the 1,000,000 cap
    // (checked from shape counts before any fit runs).
    let big_ts: Vec<i64> = (0..3_000).map(|i| i * 1_000).collect();
    let big_values: Vec<f64> = (0..3_000)
        .map(|i| (i as f64 * 0.01).sin() + i as f64 * 0.001)
        .collect();
    assert!(matches!(
        compute_augmented_dickey_fuller_options(&big_ts, &big_values, 1_000, "c", "AIC", &[], 0),
        Err(SeriesError::DesignTooLarge { .. })
    ));
    // Autolag QR-work budget: n=1201 at search lag 200 fits the
    // entry cap per candidate but the summed search work exceeds
    // MAX_QR_WORK before any fit runs.
    let work_ts: Vec<i64> = (0..1_201).map(|i| i * 1_000).collect();
    let work_values: Vec<f64> = (0..1_201).map(|i| (i as f64 * 0.01).sin()).collect();
    assert!(matches!(
        compute_augmented_dickey_fuller_options(&work_ts, &work_values, 200, "c", "AIC", &[], 0),
        Err(SeriesError::TooMuchWork { .. })
    ));
    // A singular search candidate errors the whole autolag call
    // (2^t at lag 1 under regression "n": level = 2 * lagged diff).
    let exp_ts: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let exp_values: Vec<f64> = (0..12).map(|i| f64::from(1 << i)).collect();
    assert_eq!(
        compute_augmented_dickey_fuller_options(&exp_ts, &exp_values, 2, "n", "AIC", &[], 0),
        Err(SeriesError::SingularDesign)
    );
}

#[test]
fn adf_exog_matches_documented_design_and_rejects_bad_shapes() {
    // Documented exog extension (statsmodels 0.15 adfuller has no
    // exog parameter): one column exog[t] = (t % 5) * 0.3 - 0.5,
    // appended after the constant; expected statistic/p-value from
    // an independent NumPy lstsq on that design with statsmodels'
    // MacKinnon surface (regression-only tables, nobs = 28).
    let values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    let exog: Vec<f64> = (0..values.len())
        .map(|t| (t % 5) as f64 * 0.3 - 0.5)
        .collect();
    let result =
        compute_augmented_dickey_fuller_options(&timestamps, &values, 1, "c", "", &exog, 1)
            .unwrap();
    assert_close(
        result.statistic,
        -0.857_267_299_905_382_8,
        1e-8,
        "adf exog statistic",
    );
    assert_close(
        result.p_value,
        0.801_719_127_016_547_4,
        1e-8,
        "adf exog p_value",
    );
    assert_eq!(result.used_lag, 1);
    assert_eq!(result.observations, 28);
    // Shape: entries must be exactly n * n_exog.
    assert_eq!(
        compute_augmented_dickey_fuller_options(&timestamps, &values, 1, "c", "", &[1.0, 2.0], 1),
        Err(SeriesError::InvalidExogShape {
            entries: 2,
            observations: 30,
            n_exog: 1,
        })
    );
    // Non-empty exog with n_exog = 0 is a shape error too.
    assert!(matches!(
        compute_augmented_dickey_fuller_options(&timestamps, &values, 1, "c", "", &[1.0], 0),
        Err(SeriesError::InvalidExogShape { .. })
    ));
    // Non-finite exog entries are errors (flat index).
    let mut bad = exog.clone();
    bad[7] = f64::NAN;
    assert_eq!(
        compute_augmented_dickey_fuller_options(&timestamps, &values, 1, "c", "", &bad, 1),
        Err(SeriesError::NonFiniteValue { index: 7 })
    );
    // The exog column count tightens the domain: n=30, "c" + 1 exog
    // allows lag <= 15 - 2 - 1 = 12.
    assert_eq!(
        compute_augmented_dickey_fuller_options(&timestamps, &values, 13, "c", "", &exog, 1),
        Err(SeriesError::LagTooLarge {
            max_lag: 13,
            max_allowed: 12,
        })
    );
    // Autolag with exog on the same search sample runs and reports a
    // lag within the cap.
    let auto =
        compute_augmented_dickey_fuller_options(&timestamps, &values, 4, "c", "BIC", &exog, 1)
            .unwrap();
    assert!(auto.used_lag <= 4);
    assert!(auto.statistic.is_finite() && auto.p_value.is_finite());
}

#[test]
fn zivot_andrews_matches_statsmodels_surfaces_and_autolag() {
    // Expected values from statsmodels zivot_andrews(...) on this
    // literal series (the ADF test series): explicit lags on all three
    // break surfaces plus the BIC-selected lag on "ct".
    let values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    // (regression, autolag, max_lag, statistic, p_value, critical,
    //  used_lag, break_index)
    type ZaCase = (
        &'static str,
        &'static str,
        u32,
        f64,
        f64,
        [f64; 3],
        usize,
        usize,
    );
    let cases: [ZaCase; 4] = [
        (
            "c",
            "",
            2,
            -3.537_232_764_018_652_3,
            0.655_540_116_387_317_4,
            [-5.276_44, -4.810_67, -4.566_18],
            2,
            7,
        ),
        (
            "t",
            "",
            1,
            -6.054_024_699_751_12,
            0.003_378_499_881_898_078,
            [-5.034_21, -4.405_8, -4.136_78],
            1,
            13,
        ),
        (
            "ct",
            "",
            2,
            -4.065_888_563_855_877,
            0.459_761_405_600_928_43,
            [-5.575_56, -5.073_32, -4.826_68],
            2,
            9,
        ),
        (
            "ct",
            "BIC",
            4,
            -10.850_620_111_755_704,
            0.000_862_180_229_375_308_2,
            [-5.575_56, -5.073_32, -4.826_68],
            0,
            9,
        ),
    ];
    for (regression, autolag, max_lag, statistic, p_value, critical, used_lag, break_index) in cases
    {
        let result =
            compute_zivot_andrews(&timestamps, &values, max_lag, regression, autolag, 0.15)
                .unwrap_or_else(|error| panic!("ZA {regression}/{autolag} failed: {error}"));
        let context = format!("za {regression}/{autolag}/{max_lag}");
        assert_close(result.statistic, statistic, 1e-8, &context);
        assert_close(result.p_value, p_value, 1e-8, &context);
        assert_eq!(result.critical_1pct, critical[0], "{context}: crit 1%");
        assert_eq!(result.critical_5pct, critical[1], "{context}: crit 5%");
        assert_eq!(result.critical_10pct, critical[2], "{context}: crit 10%");
        assert_eq!(result.used_lag, used_lag, "{context}: used lag");
        assert_eq!(result.break_index, break_index, "{context}: break index");
    }
    // Table interpolation: the percentile column clamps at both ends,
    // and the 1/5/10% critical values are exact table knots.
    assert_close(
        za_p_value(-100.0, ZaRegression::Constant),
        0.000_01,
        1e-15,
        "za p-value low clamp",
    );
    assert_close(
        za_p_value(0.0, ZaRegression::Constant),
        0.999,
        1e-12,
        "za p-value high clamp",
    );
    assert_eq!(
        za_critical_values(ZaRegression::Constant),
        [-5.276_44, -4.810_67, -4.566_18]
    );
    assert_eq!(
        za_critical_values(ZaRegression::ConstantTrend),
        [-5.575_56, -5.073_32, -4.826_68]
    );
}

#[test]
fn zivot_andrews_zero_max_lag_is_the_inferred_sentinel() {
    // The flat boundary has no `None`, so `max_lag = 0` is the documented
    // inferred-cap sentinel in autolag modes (shared with the ADF export).
    // statsmodels' explicit `maxlag=0` would instead search only lag 0;
    // this sentinel reproduces its `maxlag=None` default. The series is a
    // seeded AR(1) path whose inferred-cap ADF search selects lag 2;
    // expected values from statsmodels zivot_andrews(maxlag=None,
    // regression="c", autolag="AIC") (its explicit maxlag=0 gives lag 0,
    // statistic -4.217447192136749, break index 16).
    let values: Vec<f64> = vec![
        0.0, 0.628_133, 1.347_662, 1.447_189, 1.664_151, 0.845_587, -0.256_166, 0.426_649,
        -1.719_514, -0.463_538, 0.204_337, -0.445_965, -0.123_48, -0.845_308, -1.524_953,
        -0.112_41, 0.112_107, 2.057_232, 4.046_03, 3.515_73, 2.763_676, 3.628_296, 0.833_722,
        -0.575_514, -0.537_701, 0.014_137, 0.176_801, 0.308_262, 1.023_49, 0.789_402, 1.191_369,
        1.163_604, 0.317_419, -0.531_876, -1.315_72, -0.436_252, -0.422_15, 1.606_25, 1.362_502,
        2.950_404, 1.072_019, 0.947_213, -0.473_596, -0.331_15, 0.794_179, 0.399_327, 0.247_95,
        0.823_391, 2.731_22, 1.301_595, 0.155_791, -0.237_365, -0.019_128, -0.492_838, 0.213_783,
        1.174_458, -0.103_753, 1.790_237, 0.119_349, 0.694_022,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    let sentinel = compute_zivot_andrews(&timestamps, &values, 0, "c", "AIC", 0.15)
        .unwrap_or_else(|error| panic!("ZA inferred-cap sentinel failed: {error}"));
    assert_close(
        sentinel.statistic,
        -5.083_879_339_869_728,
        1e-8,
        "ZA sentinel statistic",
    );
    assert_close(
        sentinel.p_value,
        0.021_884_504_204_880_174,
        1e-8,
        "ZA sentinel p-value",
    );
    assert_eq!(sentinel.used_lag, 2, "ZA sentinel used lag");
    assert_eq!(sentinel.break_index, 16, "ZA sentinel break index");
    // The sentinel resolves to ceil(12 * (60/100)^(1/4)) = 11 here, so
    // the explicit cap runs the same search and produces the same result.
    let explicit = compute_zivot_andrews(&timestamps, &values, 11, "c", "AIC", 0.15)
        .unwrap_or_else(|error| panic!("ZA explicit-cap search failed: {error}"));
    assert_eq!(explicit, sentinel);
}

#[test]
fn zivot_andrews_break_admissibility_checks_interior_candidates() {
    // A candidate is admissible when its break term leaves at least one
    // regression row on each side. The first/last trimmed candidate can
    // be inadmissible while interior ones are fine: those windows must
    // still run (an endpoint-only pre-check used to reject them whole).
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.5, 7.0, 6.5, 8.0];
    // Default trim, lag 2: the first candidate is still too early for the
    // break dummy to have a pre-break row.
    let default_trim = compute_zivot_andrews(&timestamps, &values, 2, "c", "", 0.15)
        .unwrap_or_else(|error| panic!("interior break should be admissible: {error}"));
    assert!(default_trim.break_index < values.len() - 1);
    // trim = 0 makes the first candidate's break dummy all ones and the
    // last one's all zeros; both endpoints are inadmissible.
    let constant = compute_zivot_andrews(&timestamps, &values, 2, "c", "", 0.0)
        .unwrap_or_else(|error| panic!("trim=0 window should have interior breaks: {error}"));
    assert!(constant.break_index < values.len() - 1);
    // Trend-only: the first candidate's kink starts before the regression
    // sample. Its first admissible kink row is then structurally collinear
    // with the constant and trend, so it is the documented typed
    // `SingularDesign` rather than a silent pseudo-inverse.
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "t", "", 0.15),
        Err(SeriesError::SingularDesign)
    );
}

#[test]
fn zivot_andrews_rejects_invalid_domains_and_windows() {
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..30)
        .map(|i| (i as f64 * 0.7).sin() + 0.1 * i as f64)
        .collect();
    // Trim must be finite and in [0, 1/3] (statsmodels' accepted range).
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "c", "", -0.1),
        Err(SeriesError::InvalidZaTrim { trim: -0.1 })
    );
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "c", "", 0.5),
        Err(SeriesError::InvalidZaTrim { trim: 0.5 })
    );
    assert!(matches!(
        compute_zivot_andrews(&timestamps, &values, 2, "c", "", f64::NAN),
        Err(SeriesError::InvalidZaTrim { .. })
    ));
    assert!(matches!(
        compute_zivot_andrews(&timestamps, &values, 2, "c", "", f64::INFINITY),
        Err(SeriesError::InvalidZaTrim { .. })
    ));
    // Break surface and autolag spellings are trimmed but
    // case-sensitive.
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "C", "", 0.15),
        Err(SeriesError::UnknownZaRegression("C".to_owned()))
    );
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "n", "", 0.15),
        Err(SeriesError::UnknownZaRegression("n".to_owned()))
    );
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "c", "aic", 0.15),
        Err(SeriesError::UnknownAutolagMethod("aic".to_owned()))
    );
    // A non-finite series value is the shared series error.
    let mut bad = values.clone();
    bad[3] = f64::NAN;
    assert_eq!(
        compute_zivot_andrews(&timestamps, &bad, 2, "c", "", 0.15),
        Err(SeriesError::NonFiniteValue { index: 3 })
    );
    // An oversized explicit lag leaves no regression rows.
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 29, "c", "", 0.15),
        Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: 33,
        })
    );
    // No candidate leaves an observation before the break: the window has
    // no admissible break instead of a rank-deficient regression.
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 25, "c", "", 0.15),
        Err(SeriesError::NoAdmissibleBreak {
            trim: 0.15,
            observations: 30,
        })
    );
    // An admissible break can still leave too few rows for the parameters:
    // n=7, trim=1/3 -> candidates 3..=5, lag 1 -> 5 rows for 5 parameters.
    let short_ts: Vec<i64> = (0..7).map(|i| i * 1_000).collect();
    let short_values = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.5];
    assert_eq!(
        compute_zivot_andrews(&short_ts, &short_values, 1, "c", "", 1.0 / 3.0),
        Err(SeriesError::InsufficientObservations {
            observations: 5,
            parameters: 5,
        })
    );
    // The up-front ADF search keeps its own lag domain: n=30 under "ct"
    // allows at most 30/2 - 2 - 1 = 12.
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 14, "ct", "AIC", 0.15),
        Err(SeriesError::LagTooLarge {
            max_lag: 14,
            max_allowed: 12,
        })
    );
    // Constant and perfectly affine series are typed errors, never NaN.
    let constant = [4.0_f64; 30];
    assert_eq!(
        compute_zivot_andrews(&timestamps, &constant, 2, "c", "", 0.15),
        Err(SeriesError::ZeroVariance)
    );
    // An exactly affine series makes level and trend collinear.
    let linear: Vec<f64> = (1..=30).map(f64::from).collect();
    assert_eq!(
        compute_zivot_andrews(&timestamps, &linear, 2, "ct", "", 0.15),
        Err(SeriesError::SingularDesign)
    );
    // An exact AR(2) path is fitted perfectly by level + one lag:
    // Delta y_t = -0.2 * y_{t-1} - 0.3 * Delta y_{t-1} when
    // y_t = 0.5 * y_{t-1} + 0.3 * y_{t-2}.
    let mut ar2 = vec![1.0_f64, 2.0];
    for index in 2..30 {
        ar2.push(0.5 * ar2[index - 1] + 0.3 * ar2[index - 2]);
    }
    assert_eq!(
        compute_zivot_andrews(&timestamps, &ar2, 1, "c", "", 0.15),
        Err(SeriesError::ZeroResidualVariance)
    );
}

#[test]
fn zivot_andrews_rejects_break_loop_work_and_design_budgets() {
    // n=3,000, lag 2, "c", trim 0.15: 2,100 candidates x 2,997 rows x
    // 6 parameters^2 = 226,573,200 QR units > MAX_ZA_WORK. The design
    // (2,997 x 6 = 17,982 entries) is small, so the work guard is the
    // one that rejects, before any break design is allocated.
    let n = 3_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 2, "c", "", 0.15),
        Err(SeriesError::TooMuchWork {
            operation: "zivot_andrews_test_series",
            work: 226_573_200,
            limit: MAX_ZA_WORK,
        })
    );
    // n=3,000, lag 1,000, "c": 1,999 rows x 1,004 parameters =
    // 2,006,996 design entries > MAX_DESIGN_ENTRIES. The entry cap is
    // checked before the (much larger) work product, so this rejects
    // with DesignTooLarge rather than TooMuchWork.
    assert_eq!(
        compute_zivot_andrews(&timestamps, &values, 1_000, "c", "", 0.15),
        Err(SeriesError::DesignTooLarge {
            entries: 2_006_996,
            limit: MAX_DESIGN_ENTRIES,
        })
    );
}

#[test]
fn zivot_andrews_error_messages_and_codes_are_stable() {
    for (error, code) in [
        (
            SeriesError::UnknownZaRegression("n".to_owned()),
            "UNKNOWN_ZA_REGRESSION",
        ),
        (
            SeriesError::InvalidZaTrim { trim: f64::NAN },
            "INVALID_ZA_TRIM",
        ),
        (
            SeriesError::NoAdmissibleBreak {
                trim: 0.15,
                observations: 30,
            },
            "NO_ADMISSIBLE_BREAK",
        ),
    ] {
        assert_eq!(error.code(), code);
        assert!(error.boundary_message().starts_with(&format!("[{code}] ")));
        assert!(!error.to_string().is_empty());
    }
}

#[test]
fn kpss_matches_statsmodels_level_trend_and_lag_modes() {
    // Expected values from statsmodels kpss(...) on this series.
    let values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    // (regression, mode, nlags, statistic, p_value, lags)
    let cases: [(&str, &str, u32, f64, f64, usize); 6] = [
        ("c", "auto", 0, 0.855_996_666_486_670_6, 0.01, 3),
        (
            "c",
            "legacy",
            0,
            0.443_879_336_353_792_73,
            0.058_241_665_364_744_524,
            9,
        ),
        ("c", "explicit", 3, 0.855_996_666_486_670_6, 0.01, 3),
        (
            "ct",
            "",
            0,
            0.194_680_192_584_813_84,
            0.017_994_927_780_694_808,
            2,
        ),
        (
            "ct",
            "legacy",
            0,
            0.145_086_891_196_830_94,
            0.051_690_942_228_090_84,
            9,
        ),
        (
            "ct",
            "explicit",
            3,
            0.178_073_509_643_098_93,
            0.024_222_433_883_837_9,
            3,
        ),
    ];
    for (regression, mode, nlags, statistic, p_value, lags) in cases {
        let result = compute_kpss_test(&timestamps, &values, regression, mode, nlags)
            .unwrap_or_else(|error| panic!("kpss {regression}/{mode} failed: {error}"));
        let context = format!("kpss {regression}/{mode}");
        assert_close(result.statistic, statistic, 1e-8, &context);
        assert_close(result.p_value, p_value, 1e-8, &context);
        assert_eq!(result.lags, lags, "{context}: lags");
        let expected_crit: [f64; 4] = if regression == "c" {
            [0.347, 0.463, 0.574, 0.739]
        } else {
            [0.119, 0.146, 0.176, 0.216]
        };
        assert_eq!(result.critical_values, expected_crit, "{context}: crit");
    }
    // Explicit lag must be < n.
    assert_eq!(
        compute_kpss_test(&timestamps, &values, "c", "explicit", 30),
        Err(SeriesError::LagTooLarge {
            max_lag: 30,
            max_allowed: 29,
        })
    );
    // Unknown regression / mode spellings are errors.
    assert_eq!(
        compute_kpss_test(&timestamps, &values, "n", "auto", 0),
        Err(SeriesError::UnknownKpssRegression("n".to_owned()))
    );
    assert_eq!(
        compute_kpss_test(&timestamps, &values, "c", "fixed", 0),
        Err(SeriesError::UnknownKpssLagsMode("fixed".to_owned()))
    );
    // Constant series: residuals vanish (statsmodels NaN; here an error).
    assert_eq!(
        compute_kpss_test(&timestamps[..10], &[4.0; 10], "c", "auto", 0),
        Err(SeriesError::ZeroVariance)
    );
    // Perfectly linear series under "ct": zero trend residuals.
    let linear: Vec<f64> = (1..=12).map(f64::from).collect();
    let linear_ts: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_kpss_test(&linear_ts, &linear, "ct", "explicit", 2),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_kpss_test(&[], &[], "c", "auto", 0),
        Err(SeriesError::EmptyInput)
    );
    // Sigma-estimator work budget: explicit lags near n on a
    // 10,000-point series charge ~50M pair visits before the loop.
    let big_ts: Vec<i64> = (0..10_000).map(|i| i * 1_000).collect();
    let big_values: Vec<f64> = (0..10_000).map(|i| (i as f64 * 0.01).sin() + 2.0).collect();
    assert!(matches!(
        compute_kpss_test(&big_ts, &big_values, "c", "explicit", 9_999),
        Err(SeriesError::TooMuchWork { .. })
    ));
    // Automatic-lag scan budget: at n=2,000,000 the Hobijn scan
    // (`covlags ~ n^(2/9)` lags of pair visits) exceeds the same
    // cap before any autocovariance product is formed.
    let huge_ts: Vec<i64> = (0..2_000_000).map(|i| i * 1_000).collect();
    let huge_values: Vec<f64> = (0..2_000_000).map(|i| (i % 7) as f64).collect();
    assert!(matches!(
        compute_kpss_test(&huge_ts, &huge_values, "c", "auto", 0),
        Err(SeriesError::TooMuchWork { .. })
    ));
}

#[test]
fn phillips_perron_matches_arch_constant_trend_and_lag_modes() {
    // Expected values from arch.unitroot.PhillipsPerron (9.0.0) on this
    // series, with the auto/legacy lags resolved by the documented
    // rules and passed explicitly to arch; 2.5% is the 0.025 crossing
    // of arch's adf-t p-value surface.
    let values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
    // (regression, mode, lags, statistic, alpha_statistic, p_value,
    //  resolved lags, critical_10pct, critical_5pct, critical_2p5pct,
    //  critical_1pct)
    type PpCase = (
        &'static str,
        &'static str,
        u32,
        f64,
        f64,
        f64,
        usize,
        f64,
        f64,
        f64,
        f64,
    );
    let cases: [PpCase; 6] = [
        (
            "c",
            "auto",
            0,
            -0.559_162_619_003_033_7,
            -0.257_393_317_145_082_96,
            0.877_271_285_505_869_3,
            11,
            -2.622_923_454_016_155,
            -2.967_859_043_011_193_5,
            -3.122_115_726_278_236_6,
            -3.679_122_669_236_131,
        ),
        (
            "c",
            "legacy",
            0,
            -0.551_793_631_690_932,
            -0.266_461_510_780_395_7,
            0.878_812_409_682_660_2,
            9,
            -2.622_923_454_016_155,
            -2.967_859_043_011_193_5,
            -3.122_115_726_278_236_6,
            -3.679_122_669_236_131,
        ),
        (
            "c",
            "explicit",
            3,
            -0.537_427_037_501_347_5,
            -0.325_927_740_678_566_8,
            0.881_773_319_553_274_9,
            3,
            -2.622_923_454_016_155,
            -2.967_859_043_011_193_5,
            -3.122_115_726_278_236_6,
            -3.679_122_669_236_131,
        ),
        (
            "ct",
            "auto",
            0,
            -6.941_563_399_261_772_5,
            -44.030_876_943_302_324,
            2.853_966_619_736_716_7e-09,
            3,
            -3.221_773_412_194_022,
            -3.574_432_424_043_626_3,
            -3.661_324_116_519_047_3,
            -4.309_732_289_146_746,
        ),
        (
            "ct",
            "legacy",
            0,
            -6.884_035_300_115_846,
            -49.192_967_426_598_27,
            4.280_984_912_607_65e-09,
            9,
            -3.221_773_412_194_022,
            -3.574_432_424_043_626_3,
            -3.661_324_116_519_047_3,
            -4.309_732_289_146_746,
        ),
        (
            "ct",
            "explicit",
            3,
            -6.941_563_399_261_772_5,
            -44.030_876_943_302_324,
            2.853_966_619_736_716_7e-09,
            3,
            -3.221_773_412_194_022,
            -3.574_432_424_043_626_3,
            -3.661_324_116_519_047_3,
            -4.309_732_289_146_746,
        ),
    ];
    for (
        regression,
        mode,
        lags,
        statistic,
        alpha_statistic,
        p_value,
        used_lags,
        c10,
        c5,
        c25,
        c1,
    ) in cases
    {
        let result = compute_phillips_perron(&timestamps, &values, regression, mode, lags)
            .unwrap_or_else(|error| panic!("pp {regression}/{mode} failed: {error}"));
        let context = format!("pp {regression}/{mode}");
        assert_close(result.statistic, statistic, 1e-8, &context);
        assert_close(
            result.alpha_statistic,
            alpha_statistic,
            1e-8,
            &format!("{context} Z-alpha"),
        );
        assert_close(result.p_value, p_value, 1e-8, &context);
        assert_eq!(result.lags, used_lags, "{context}: lags");
        for (actual, expected, label) in [
            (result.critical_values[0], c10, "critical_10pct"),
            (result.critical_values[1], c5, "critical_5pct"),
            (result.critical_values[2], c25, "critical_2p5pct"),
            (result.critical_values[3], c1, "critical_1pct"),
        ] {
            assert_close(actual, expected, 1e-8, &format!("{context} {label}"));
        }
    }
    // Explicit lag must be < n.
    assert_eq!(
        compute_phillips_perron(&timestamps, &values, "c", "explicit", 30),
        Err(SeriesError::LagTooLarge {
            max_lag: 30,
            max_allowed: 29,
        })
    );
    // Unknown regression / mode spellings are errors.
    assert_eq!(
        compute_phillips_perron(&timestamps, &values, "n", "auto", 0),
        Err(SeriesError::UnknownPpRegression("n".to_owned()))
    );
    assert_eq!(
        compute_phillips_perron(&timestamps, &values, "c", "fixed", 0),
        Err(SeriesError::UnknownPpLagsMode("fixed".to_owned()))
    );
    // Constant series: no variation (arch InfeasibleTestException).
    assert_eq!(
        compute_phillips_perron(&timestamps[..10], &[4.0; 10], "c", "auto", 0),
        Err(SeriesError::ZeroVariance)
    );
    // Perfectly linear series under "ct": exact trend regression.
    let linear: Vec<f64> = (1..=12).map(f64::from).collect();
    let linear_ts: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_phillips_perron(&linear_ts, &linear, "ct", "explicit", 2),
        Err(SeriesError::ZeroVariance)
    );
    // ... but under "c" the regression also fits a linear series exactly
    // (delta y is constant and the design holds a constant), so it errors
    // too -- matching arch's InfeasibleTestException for an exact fit.
    assert!(matches!(
        compute_phillips_perron(&linear_ts, &linear, "c", "explicit", 2),
        Err(SeriesError::ZeroResidualVariance)
    ));
    assert_eq!(
        compute_phillips_perron(&[], &[], "c", "auto", 0),
        Err(SeriesError::EmptyInput)
    );
    // Too few observations for the regression (n = 3 under "ct").
    assert!(matches!(
        compute_phillips_perron(&timestamps[..3], &values[..3], "ct", "auto", 0),
        Err(SeriesError::InsufficientObservations { .. })
    ));
    // Newey-West estimator work budget: explicit lags near n on a
    // 10,000-point series charge ~50M pair visits before the loop.
    let big_ts: Vec<i64> = (0..10_000).map(|i| i * 1_000).collect();
    let big_values: Vec<f64> = (0..10_000).map(|i| (i as f64 * 0.01).sin() + 2.0).collect();
    assert!(matches!(
        compute_phillips_perron(&big_ts, &big_values, "c", "explicit", 9_999),
        Err(SeriesError::TooMuchWork { .. })
    ));
    // Automatic-bandwidth scan budget: at n = 1,500,000 the scan
    // (`~4 * (n/100)^(2/9)` lags of pair visits) exceeds the same
    // cap before any autocovariance product is formed.
    let huge_ts: Vec<i64> = (0..1_500_000).map(|i| i * 1_000).collect();
    let huge_values: Vec<f64> = (0..1_500_000).map(|i| (i % 7) as f64).collect();
    assert!(matches!(
        compute_phillips_perron(&huge_ts, &huge_values, "c", "auto", 0),
        Err(SeriesError::TooMuchWork { .. })
    ));
}

#[test]
fn phillips_perron_2p5_critical_value_is_bracketed_for_short_series() {
    // The adf-t p-value surface is sample-size independent, so on short
    // series the finite-sample 1% and 5% PP critical values can both lie
    // below the 0.025 crossing (n = 10 under "c", n = 15 under "ct"):
    // the search must widen its bracket instead of returning the 5%
    // value unchanged, and it finds the same fixed crossing as a long
    // series.
    for (n, regression, pp_regression, expected) in [
        (
            10_usize,
            "c",
            PpRegression::Constant,
            -3.122_115_726_278_236_6,
        ),
        (
            15_usize,
            "ct",
            PpRegression::Trend,
            -3.661_324_116_519_047_3,
        ),
    ] {
        let context = format!("pp {regression} n={n}");
        let [critical_1, critical_5, _] =
            pp_mackinnon_critical_values(n - 1, pp_regression).unwrap();
        assert!(
            pp_mackinnon_p_value(critical_1, pp_regression) < 0.025
                && pp_mackinnon_p_value(critical_5, pp_regression) < 0.025,
            "{context}: both finite-sample seeds must lie below the target"
        );
        let crossing = pp_mackinnon_critical_2p5(n - 1, pp_regression).unwrap();
        assert_close(crossing, expected, 1e-8, &format!("{context} crossing"));
        assert_close(
            pp_mackinnon_p_value(crossing, pp_regression),
            0.025,
            1e-8,
            &format!("{context} p(crossing)"),
        );
        let values: Vec<f64> = (0..n).map(|i| 2.0 + (i as f64 * 0.7).sin()).collect();
        let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
        let result = compute_phillips_perron(&timestamps, &values, regression, "explicit", 1)
            .unwrap_or_else(|error| panic!("{context} failed: {error}"));
        assert_close(
            result.critical_values[2],
            expected,
            1e-8,
            &format!("{context} critical_2p5pct"),
        );
    }
}

#[test]
fn granger_matches_statsmodels_per_lag_statistics() {
    // statsmodels grangercausalitytests(np.column_stack([y, x]), 3)
    // on the deterministic integer-modulation series below; every
    // reported statistic and p-value is pinned at the global 1e-8.
    let n = 30_usize;
    let y: Vec<f64> = (0..n)
        .map(|t| ((t * 7) % 13) as f64 + 0.1 * t as f64)
        .collect();
    let x: Vec<f64> = (0..n)
        .map(|t| ((t * 5) % 11) as f64 - 0.05 * t as f64)
        .collect();
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let results = compute_granger_causality(&timestamps, &y, &x, 3).unwrap();
    assert_eq!(results.len(), 3);
    // [lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p,
    //  params_f, params_f_p] per lag, from statsmodels.
    let expected: [[f64; 9]; 3] = [
        [
            1.0,
            1.936_396_505_255_914_2,
            0.175_852_652_677_124_94,
            2.159_826_871_246_981,
            0.141_660_650_624_553,
            2.083_181_211_488_408_7,
            0.148_929_510_538_544_6,
            1.936_396_505_255_923_8,
            0.175_852_652_677_124_08,
        ],
        [
            2.0,
            1.800_057_929_066_999_6,
            0.187_806_033_153_384_07,
            4.382_749_740_337_043,
            0.111_762_983_346_160_6,
            4.071_797_951_703_019,
            0.130_563_056_695_381_7,
            1.800_057_929_067_002_7,
            0.187_806_033_153_383_5,
        ],
        [
            3.0,
            4.456_598_791_942_676,
            0.014_909_028_021_774_724,
            18.049_225_107_367_84,
            0.000_429_686_123_772_663_27,
            13.821_810_763_798_68,
            0.003_158_010_802_203_632_7,
            4.456_598_791_942_702,
            0.014_909_028_021_774_37,
        ],
    ];
    for (result, row) in results.iter().zip(expected) {
        let context = format!("granger lag {row:?}");
        let actual = [
            result.lag as f64,
            result.ssr_f,
            result.ssr_f_p,
            result.ssr_chi2,
            result.ssr_chi2_p,
            result.lr,
            result.lr_p,
            result.params_f,
            result.params_f_p,
        ];
        for (index, (actual_value, expected_value)) in actual.iter().zip(row.iter()).enumerate() {
            assert_close(
                *actual_value,
                *expected_value,
                1e-8,
                &format!("{context} index {index}"),
            );
        }
    }
}

#[test]
fn granger_detects_a_leading_indicator() {
    // x drives y with one lag: every lag-1 p-value is small.
    let n = 80_usize;
    let x: Vec<f64> = (0..n).map(|t| ((t * 11) % 17) as f64 * 0.1).collect();
    let mut y = vec![0.0_f64; n];
    for t in 2..n {
        y[t] = 0.4 * y[t - 1] + 0.8 * x[t - 1] + 0.01 * ((t * 5) % 7) as f64;
    }
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let lag_one = compute_granger_causality(&timestamps, &y, &x, 1).unwrap();
    let first = &lag_one[0];
    for p_value in [
        first.ssr_f_p,
        first.ssr_chi2_p,
        first.lr_p,
        first.params_f_p,
    ] {
        assert!(
            p_value < 0.01,
            "expected a small lag-1 p-value, got {p_value}"
        );
    }
    // Determinism: the same call repeats bit-for-bit.
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &x, 3).unwrap(),
        compute_granger_causality(&timestamps, &y, &x, 3).unwrap()
    );
}

#[test]
fn granger_rejects_invalid_inputs_with_stable_codes() {
    let n = 30_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let y: Vec<f64> = (0..n).map(|t| (t as f64 * 0.3).sin()).collect();
    let x: Vec<f64> = (0..n).map(|t| (t as f64 * 0.2).cos()).collect();
    // y/x length mismatch.
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &x[..n - 1], 2),
        Err(SeriesError::GrangerLengthMismatch { y: n, x: n - 1 })
    );
    // Non-finite candidate values.
    let mut bad_x = x.clone();
    bad_x[5] = f64::NAN;
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &bad_x, 2),
        Err(SeriesError::NonFiniteValue { index: 5 })
    );
    // Lag domain: zero, and no residual degrees of freedom.
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &x, 0),
        Err(SeriesError::InvalidGrangerLag {
            max_lag: 0,
            observations: n,
        })
    );
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &x, 10),
        Err(SeriesError::InvalidGrangerLag {
            max_lag: 10,
            observations: n,
        })
    );
    // Constant target or candidate.
    assert_eq!(
        compute_granger_causality(&timestamps, &[3.0; 30], &x, 2),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &[3.0; 30], 2),
        Err(SeriesError::ZeroVariance)
    );
    // Exactly collinear candidate: the joint design is singular.
    let collinear: Vec<f64> = y.iter().map(|value| 2.0 * value + 1.0).collect();
    assert_eq!(
        compute_granger_causality(&timestamps, &y, &collinear, 1),
        Err(SeriesError::SingularDesign)
    );
    // Perfect own-lag fit: zero residual variance in the joint model.
    let mut exact = vec![0.0_f64; n];
    exact[0] = 1.0;
    for t in 1..n {
        exact[t] = 2.0 * exact[t - 1] + 1.0;
    }
    assert_eq!(
        compute_granger_causality(&timestamps, &exact, &x, 1),
        Err(SeriesError::ZeroResidualVariance)
    );
    // QR work budget: n=5,000 with max_lag=100 is far over 40M units.
    let big_n = 5_000_usize;
    let big_timestamps: Vec<i64> = (0..big_n as i64).map(|i| i * 1_000).collect();
    let big_y: Vec<f64> = (0..big_n)
        .map(|t| (t % 13) as f64 + 0.001 * t as f64)
        .collect();
    let big_x: Vec<f64> = (0..big_n)
        .map(|t| (t % 7) as f64 - 0.002 * t as f64)
        .collect();
    assert!(matches!(
        compute_granger_causality(&big_timestamps, &big_y, &big_x, 100),
        Err(SeriesError::TooMuchWork { .. })
    ));
    // Budget is checked before the lag loop: a huge max_lag on a
    // small-but-valid series still errors instead of allocating.
    let small_n = 400_usize;
    let small_timestamps: Vec<i64> = (0..small_n as i64).map(|i| i * 1_000).collect();
    let small_y: Vec<f64> = (0..small_n).map(|t| (t % 5) as f64).collect();
    let small_x: Vec<f64> = (0..small_n).map(|t| (t % 3) as f64).collect();
    assert!(matches!(
        compute_granger_causality(&small_timestamps, &small_y, &small_x, 100),
        Err(SeriesError::TooMuchWork { .. })
    ));
    // Design-entry cap: a valid lag domain whose largest joint design
    // is over 1,000,000 entries errors before allocating it.
    let wide_n = 2_000_usize;
    let wide_timestamps: Vec<i64> = (0..wide_n as i64).map(|i| i * 1_000).collect();
    let wide_y: Vec<f64> = (0..wide_n)
        .map(|t| (t % 17) as f64 + 0.001 * t as f64)
        .collect();
    let wide_x: Vec<f64> = (0..wide_n)
        .map(|t| (t % 11) as f64 - 0.002 * t as f64)
        .collect();
    assert!(matches!(
        compute_granger_causality(&wide_timestamps, &wide_y, &wide_x, 600),
        Err(SeriesError::DesignTooLarge { .. })
    ));
}

#[test]
fn granger_error_codes_and_messages_are_stable() {
    for (error, code) in [
        (
            SeriesError::GrangerLengthMismatch { y: 30, x: 29 },
            "GRANGER_LENGTH_MISMATCH",
        ),
        (
            SeriesError::InvalidGrangerLag {
                max_lag: 10,
                observations: 30,
            },
            "INVALID_GRANGER_LAG",
        ),
    ] {
        assert_eq!(error.code(), code);
        assert_eq!(error.boundary_message(), format!("[{code}] {error}"));
        assert!(!error.to_string().is_empty());
    }
}

#[test]
fn survival_functions_match_reference_values_and_boundaries() {
    // Boundary branches return the exact natural values.
    assert_eq!(beta_i(2.0, 3.0, 0.0), 0.0);
    assert_eq!(beta_i(2.0, 3.0, 1.0), 1.0);
    assert_eq!(chi2_sf(0.0, 3.0), 1.0);
    assert_eq!(f_sf(0.0, 2.0, 5.0), 1.0);
    // Interior values from SciPy (betainc / f.sf / chi2.sf).
    assert_close(beta_i(2.0, 3.0, 0.5), 0.687_5, 1e-12, "beta_i");
    assert_close(
        f_sf(3.0, 2.0, 10.0),
        0.095_367_431_640_624_97,
        1e-12,
        "f_sf",
    );
    assert_close(
        f_sf(0.5, 1.0, 1.0),
        0.608_173_447_969_392_8,
        1e-12,
        "f_sf 1,1",
    );
    assert_close(
        chi2_sf(3.84, 2.0),
        0.146_606_962_130_350_13,
        1e-12,
        "chi2_sf",
    );
    assert_close(
        chi2_sf(0.5, 1.0),
        0.479_500_122_186_953_37,
        1e-12,
        "chi2_sf 1",
    );
}

#[test]
fn inferred_period_maps_every_freq_to_period_arm() {
    // statsmodels freq_to_period table over the §10.4 patterns:
    // yearly 1, quarterly 4, monthly 12, weekly 52, daily 7,
    // business-day 5, hourly 24; every other complete pattern errors.
    let day = 86_400_000_i64;
    let monthly = |months: &[(i64, u32)]| -> Vec<i64> {
        months
            .iter()
            .map(|&(year, month)| {
                (days_from_civil(i128::from(year), month, 1) * i128::from(day)) as i64
            })
            .collect()
    };
    // Quarterly month-begin (step 3) and yearly month-begin (step 12).
    assert_eq!(
        compute_inferred_period(
            &monthly(&[(2020, 1), (2020, 4), (2020, 7), (2020, 10)]),
            "UTC"
        ),
        Ok(4)
    );
    assert_eq!(
        compute_inferred_period(&monthly(&[(2020, 1), (2021, 1), (2022, 1)]), "UTC"),
        Ok(1)
    );
    // Two-month steps have no statsmodels mapping.
    assert!(matches!(
        compute_inferred_period(&monthly(&[(2020, 1), (2020, 3), (2020, 5)]), "UTC"),
        Err(SeriesError::FrequencyPeriodUnknown { .. })
    ));
    // Business-day grid (Mon-Fri midnights, UTC).
    let business =
        compute_business_day_grid(epoch_of("2024-03-04"), epoch_of("2024-03-15"), "UTC").unwrap();
    assert!(business.len() >= 3);
    assert_eq!(compute_inferred_period(&business, "UTC"), Ok(5));
    // Calendar-daily step 1 -> 7, step 7 (weekly) -> 52, step 2 -> error.
    let daily: Vec<i64> = (0..10).map(|i| i * day).collect();
    assert_eq!(compute_inferred_period(&daily, "UTC"), Ok(7));
    let weekly: Vec<i64> = (0..6).map(|i| i * 7 * day).collect();
    assert_eq!(compute_inferred_period(&weekly, "UTC"), Ok(52));
    let two_daily: Vec<i64> = (0..6).map(|i| i * 2 * day).collect();
    assert!(matches!(
        compute_inferred_period(&two_daily, "UTC"),
        Err(SeriesError::FrequencyPeriodUnknown { .. })
    ));
    // Two-business-day spacing (Mon/Wed/Fri/Tue midnights) has no
    // statsmodels mapping either (only step-1 `B` maps to 5).
    let two_business: Vec<i64> = ["2024-03-04", "2024-03-06", "2024-03-08", "2024-03-12"]
        .iter()
        .map(|day| epoch_of(day))
        .collect();
    assert!(matches!(
        compute_inferred_period(&two_business, "UTC"),
        Err(SeriesError::FrequencyPeriodUnknown { .. })
    ));
    // Fixed-ms hourly steps -> 24; 15-minute steps have no mapping.
    let hourly: Vec<i64> = (0..30).map(|i| i * 3_600_000).collect();
    assert_eq!(compute_inferred_period(&hourly, "UTC"), Ok(24));
    let quarter_hourly: Vec<i64> = (0..10).map(|i| i * 900_000).collect();
    assert!(matches!(
        compute_inferred_period(&quarter_hourly, "UTC"),
        Err(SeriesError::FrequencyPeriodUnknown { .. })
    ));
    // Fixed-ms daily steps across a DST transition (local time of
    // day shifts, so no calendar-daily pattern): epoch_ms at a
    // fixed UTC time of day, 2024-03-08T12:00Z + k days in New York.
    let fixed_daily: Vec<i64> = (0..5)
        .map(|k| epoch_of("2024-03-08") + 43_200_000 + k * day)
        .collect();
    assert_eq!(
        compute_inferred_period(&fixed_daily, "America/New_York"),
        Ok(7)
    );
}

#[test]
fn seasonal_options_one_sided_extrapolate_and_inferred_period() {
    // The exactly trend+seasonal fixture series: the centred trend
    // is 14.875 + 0.25 * (i - 2) over its defined window, the
    // one-sided filter sees the same windows ending later, and the
    // least-squares edge lines are the same arithmetic progression.
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let values = [
        12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0, 17.0,
        21.0,
    ];
    let centred = compute_seasonal_decomposition_options(
        &timestamps,
        &values,
        4,
        "additive",
        true,
        "0",
        "UTC",
    )
    .unwrap();
    assert_eq!(centred.trend_start_index, 2);
    // One-sided: defined from index filter_len - 1 = 4, same values.
    let one_sided = compute_seasonal_decomposition_options(
        &timestamps,
        &values,
        4,
        "additive",
        false,
        "0",
        "UTC",
    )
    .unwrap();
    assert_eq!(one_sided.trend_start_index, 4);
    // Same windows, later anchors: the one-sided trend values are
    // the centred trend values in the same order.
    assert_close_slice(&one_sided.trend, &centred.trend, 1e-12, "one-sided trend");
    assert_close_slice(
        &one_sided.seasonal[..4],
        &[-2.375, 0.375, -0.875, 2.875],
        1e-12,
        "one-sided seasonal",
    );
    // Extrapolation fills both edges: full-length trend continuing
    // the 0.25-per-step line, trend_start_index 0.
    for mode in ["1", "period", "freq"] {
        let filled = compute_seasonal_decomposition_options(
            &timestamps,
            &values,
            4,
            "additive",
            true,
            mode,
            "UTC",
        )
        .unwrap_or_else(|error| panic!("extrapolate {mode} failed: {error}"));
        assert_eq!(filled.trend_start_index, 0, "extrapolate {mode}");
        assert_eq!(filled.trend.len(), 16, "extrapolate {mode}");
        assert_close_slice(
            &filled.trend,
            &[
                14.375, 14.625, 14.875, 15.125, 15.375, 15.625, 15.875, 16.125, 16.375, 16.625,
                16.875, 17.125, 17.375, 17.625, 17.875, 18.125,
            ],
            1e-12,
            "extrapolated trend",
        );
        assert_close_slice(&filled.resid, &[0.0; 16], 1e-12, "extrapolated resid");
    }
    // One-sided + extrapolation from the back edge only needs the
    // leading edge filled (the defined trend already reaches n-1);
    // count "2" uses 3 closest points.
    let one_filled = compute_seasonal_decomposition_options(
        &timestamps,
        &values,
        4,
        "additive",
        false,
        "2",
        "UTC",
    )
    .unwrap();
    assert_eq!(one_filled.trend_start_index, 0);
    assert_close_slice(
        &one_filled.trend[..4],
        &[13.875, 14.125, 14.375, 14.625],
        1e-12,
        "one-sided extrapolated leading edge",
    );
    assert_close_slice(
        &one_filled.trend[4..],
        &one_sided.trend,
        1e-12,
        "defined part",
    );
    // Unknown extrapolate_trend values are errors.
    for bad in ["all", "-1", "1.5", "999999999999999999999"] {
        assert_eq!(
            compute_seasonal_decomposition_options(
                &timestamps,
                &values,
                4,
                "additive",
                true,
                bad,
                "UTC",
            ),
            Err(SeriesError::UnknownExtrapolateTrend(bad.to_owned())),
            "extrapolate {bad}"
        );
    }
    // Period inference: a monthly UTC axis (period starts) infers
    // MS -> period 12; 24 samples of a repeating 12-pattern decompose.
    let monthly: Vec<i64> = (0..24)
        .map(|month| {
            let year = 2020 + i64::from(month) / 12;
            let mon = 1 + i64::from(month) % 12;
            (crate::calendar::days_from_civil(i128::from(year), mon as u32, 1) * 86_400_000) as i64
        })
        .collect();
    let pattern: Vec<f64> = (0..24).map(|i| 10.0 + (i % 12) as f64).collect();
    let inferred =
        compute_seasonal_decomposition_options(&monthly, &pattern, 0, "additive", true, "0", "UTC")
            .unwrap();
    let explicit = compute_seasonal_decomposition_options(
        &monthly, &pattern, 12, "additive", true, "0", "UTC",
    )
    .unwrap();
    assert_eq!(inferred.trend_start_index, explicit.trend_start_index);
    assert_close_slice(&inferred.trend, &explicit.trend, 1e-12, "inferred trend");
    assert_close_slice(
        &inferred.seasonal,
        &explicit.seasonal,
        1e-12,
        "inferred seasonal",
    );
    // Irregular axis with period 0: inference errors, never guesses.
    let mut irregular = monthly.clone();
    irregular[5] += 1_000;
    assert!(matches!(
        compute_seasonal_decomposition_options(
            &irregular, &pattern, 0, "additive", true, "0", "UTC",
        ),
        Err(SeriesError::IrregularFrequency { .. })
    ));
    // Unknown zone errors even when the period is explicit.
    assert_eq!(
        compute_seasonal_decomposition_options(
            &timestamps,
            &values,
            4,
            "additive",
            true,
            "0",
            "Mars/Olympus",
        ),
        Err(SeriesError::UnknownTimeZone("Mars/Olympus".to_owned()))
    );
    // One-point extrapolation segment: n=4, period 2, one-sided.
    // The defined trend holds 2 points, so both segment fits see a
    // single point and use statsmodels' minimum-norm lstsq line
    // (verified against statsmodels seasonal_decompose).
    let tiny = compute_seasonal_decomposition_options(
        &[0, 1_000, 2_000, 3_000],
        &[10.0, 20.0, 30.0, 40.0],
        2,
        "additive",
        false,
        "period",
        "UTC",
    )
    .unwrap();
    assert_eq!(tiny.trend_start_index, 0);
    assert_close_slice(
        &tiny.trend,
        &[4.0, 12.0, 20.0, 30.0],
        1e-12,
        "one-point segment trend",
    );
    assert_close_slice(
        &tiny.seasonal,
        &[-0.5, 0.5, -0.5, 0.5],
        1e-12,
        "one-point segment seasonal",
    );
    assert_close_slice(
        &tiny.resid,
        &[6.5, 7.5, 10.5, 9.5],
        1e-12,
        "one-point segment resid",
    );
    // Extreme trend magnitudes: the defined trend is finite (a
    // convex combination), but the front segment's mean overflows
    // in the extrapolation line fit, so the whole call errors
    // instead of emitting a non-finite extrapolated trend.
    let huge_ts: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_seasonal_decomposition_options(
            &huge_ts,
            &[1.0e308; 16],
            4,
            "additive",
            true,
            "1",
            "UTC",
        ),
        Err(SeriesError::NonFiniteResult)
    );
    // The trend filter itself finite-checks each weighted window
    // sum: at f64::MAX the sequential weighted sum overflows.
    // A late jump to f64::MAX makes the back extrapolation segment
    // line overflow its intercept, so the call errors instead of
    // emitting a non-finite extrapolated trend.
    let mut jump = vec![0.0_f64; 16];
    jump[12] = f64::MAX;
    jump[13] = f64::MAX;
    jump[14] = f64::MAX;
    jump[15] = f64::MAX;
    assert_eq!(
        compute_seasonal_decomposition_options(&huge_ts, &jump, 4, "additive", true, "1", "UTC",),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn seasonal_decomposition_additive_matches_statsmodels() {
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let values = [
        12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0, 17.0,
        21.0,
    ];
    let result = compute_seasonal_decomposition(&timestamps, &values, 4, "additive").unwrap();
    assert_eq!(result.trend_start_index, 2);
    assert_eq!(result.seasonal.len(), 16);
    assert_close_slice(
        &result.seasonal[..4],
        &[-2.375, 0.375, -0.875, 2.875],
        1e-12,
        "additive seasonal phases",
    );
    assert_close_slice(
        &result.trend,
        &[
            14.875, 15.125, 15.375, 15.625, 15.875, 16.125, 16.375, 16.625, 16.875, 17.125, 17.375,
            17.625,
        ],
        1e-12,
        "additive trend",
    );
    // This fixture series is exactly trend+seasonal, so resid = 0.
    assert_close_slice(&result.resid, &[0.0; 12], 1e-12, "additive resid");
    // Seasonal component tiles by phase.
    assert_close(result.seasonal[9], 0.375, 1e-12, "seasonal tiling");
}

#[test]
fn seasonal_decomposition_multiplicative_matches_statsmodels() {
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let values = [
        12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0, 17.0,
        21.0,
    ];
    let result = compute_seasonal_decomposition(&timestamps, &values, 4, "multiplicative").unwrap();
    assert_eq!(result.trend_start_index, 2);
    assert_close_slice(
        &result.seasonal[..4],
        &[
            0.854_450_382_108_913,
            1.022_432_107_015_390_3,
            0.944_570_237_279_682_6,
            1.178_547_273_596_014_7,
        ],
        1e-12,
        "multiplicative seasonal phases",
    );
    assert_close_slice(
        &result.resid,
        &[
            0.996_407_078_523_645_6,
            1.009_787_788_144_371_5,
            0.989_558_285_640_484_5,
            1.001_533_493_494_435,
            1.000_329_941_037_518_2,
            0.999_785_583_524_509,
            1.000_598_571_857_260_3,
            1.000_121_557_178_418_3,
            1.003_787_871_697_895,
            0.990_951_519_590_177_9,
            1.010_368_033_761_313_7,
            0.998_869_840_586_205_2,
        ],
        1e-12,
        "multiplicative resid",
    );
    // Odd period: trend starts at period/2 with period-length filter.
    let odd =
        compute_seasonal_decomposition(&timestamps[..15], &values[..15], 5, "additive").unwrap();
    assert_eq!(odd.trend_start_index, 2);
    assert_eq!(odd.trend.len(), 11);
    assert_eq!(odd.seasonal.len(), 15);
}

#[test]
fn seasonal_decomposition_rejects_invalid_period_model_and_values() {
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=12).map(f64::from).collect();
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &values, 1, "additive"),
        Err(SeriesError::InvalidPeriod {
            period: 1,
            observations: 12,
        })
    );
    // Fewer than two complete cycles (statsmodels requirement).
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &values, 7, "additive"),
        Err(SeriesError::InvalidPeriod {
            period: 7,
            observations: 12,
        })
    );
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &values, 4, "geometric"),
        Err(SeriesError::UnknownSeasonalModel("geometric".to_owned()))
    );
    let mut with_zero = values.clone();
    with_zero[3] = 0.0;
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &with_zero, 4, "multiplicative"),
        Err(SeriesError::NonPositiveValue { index: 3 })
    );
    // The same zero is fine additively.
    assert!(compute_seasonal_decomposition(&timestamps, &with_zero, 4, "additive").is_ok());
    assert_eq!(
        compute_seasonal_decomposition(&[], &[], 4, "additive"),
        Err(SeriesError::EmptyInput)
    );
}

#[test]
fn stl_decompose_matches_statsmodels_components() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    // Deterministic noisy seasonal-plus-trend series with one outlier
    // at index 10 (a real-data-like case: the robust median deviation
    // is O(1), so the robust weights are numerically stable).
    let values = [
        12.0, 15.2, 14.4, 18.1, 13.3, 16.0, 15.2, 19.4, 14.1, 17.3, 30.0, 20.2, 15.4, 18.1, 17.3,
        21.0, 16.2, 19.4, 18.1, 22.3, 17.0, 20.2, 19.4, 23.1,
    ];
    // statsmodels STL(values, period=4).fit() (all defaults).
    let plain = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 4,
            seasonal: 0,
            trend: 0,
            low_pass: 0,
            robust: false,
            inner_iter: 0,
            outer_iter: 0,
        },
    )
    .unwrap();
    assert_eq!(plain.seasonal.len(), 24);
    assert_eq!(plain.trend.len(), 24);
    assert_eq!(plain.resid.len(), 24);
    assert_close_slice(
        &plain.seasonal[..4],
        &[
            -2.362_764_747_483_067_8,
            0.196_107_034_121_036_14,
            0.063_040_896_088_134_82,
            2.440_199_479_446_397,
        ],
        1e-8,
        "stl default seasonal",
    );
    assert_close(
        plain.trend[0],
        14.461_463_379_384_414,
        1e-8,
        "stl default trend",
    );
    assert_close(
        plain.trend[10],
        20.208_245_682_368_513,
        1e-8,
        "stl default trend",
    );
    assert_close(
        plain.resid[10],
        7.633_105_440_758_278,
        1e-8,
        "stl default resid",
    );
    // Every component is full-length and reconstructs the observed
    // series exactly (additive identity).
    for (index, &value) in values.iter().enumerate() {
        assert_close(
            value,
            plain.seasonal[index] + plain.trend[index] + plain.resid[index],
            1e-8,
            "stl reconstruction",
        );
    }
    // statsmodels STL(values, period=4, robust=True).fit().
    let robust = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 4,
            seasonal: 0,
            trend: 0,
            low_pass: 0,
            robust: true,
            inner_iter: 0,
            outer_iter: 0,
        },
    )
    .unwrap();
    assert_close_slice(
        &robust.seasonal[..4],
        &[
            -2.500_660_317_870_108_3,
            0.315_368_129_638_676_9,
            -0.726_444_379_208_726_1,
            2.876_250_735_917_423,
        ],
        1e-8,
        "stl robust seasonal",
    );
    assert_close(
        robust.trend[10],
        17.143_889_226_812_778,
        1e-8,
        "stl robust trend",
    );
    assert_close(
        robust.resid[10],
        13.677_091_092_855_3,
        1e-8,
        "stl robust resid",
    );
    // Robust weighting downweights the outlier, so the trend there
    // differs from the unweighted fit.
    assert!((robust.trend[10] - plain.trend[10]).abs() > 1e-6);
}

#[test]
fn stl_zero_sentinels_select_statsmodels_defaults() {
    let timestamps: Vec<i64> = (0..48).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..48)
        .map(|i| 10.0 + (i % 7) as f64 + (i / 7) as f64 * 0.5)
        .collect();
    let sentinel = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 0,
            trend: 0,
            low_pass: 0,
            robust: false,
            inner_iter: 0,
            outer_iter: 0,
        },
    )
    .unwrap();
    // statsmodels defaults for period 12: seasonal 7, trend 23
    // (ceil(1.5*12/(1-1.5/7)) = 23, already odd), low_pass 13,
    // inner 5, outer 0.
    let explicit = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 7,
            trend: 23,
            low_pass: 13,
            robust: false,
            inner_iter: 5,
            outer_iter: 0,
        },
    )
    .unwrap();
    assert_eq!(sentinel, explicit);
    // Robust zero sentinels select inner 2 and outer 15.
    let robust_sentinel = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 0,
            trend: 0,
            low_pass: 0,
            robust: true,
            inner_iter: 0,
            outer_iter: 0,
        },
    )
    .unwrap();
    let robust_explicit = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 7,
            trend: 23,
            low_pass: 13,
            robust: true,
            inner_iter: 2,
            outer_iter: 15,
        },
    )
    .unwrap();
    assert_eq!(robust_sentinel, robust_explicit);
    // The trend default follows the seasonal window, not only the
    // period: with seasonal 13 the default trend becomes
    // ceil(1.5*12/(1-1.5/13)) = 21.
    let wider_seasonal = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 13,
            trend: 0,
            low_pass: 0,
            robust: false,
            inner_iter: 5,
            outer_iter: 0,
        },
    )
    .unwrap();
    let wider_explicit = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 13,
            trend: 21,
            low_pass: 13,
            robust: false,
            inner_iter: 5,
            outer_iter: 0,
        },
    )
    .unwrap();
    assert_eq!(wider_seasonal, wider_explicit);
}

#[test]
fn stl_rejects_invalid_period_windows_and_short_series() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24).map(|i| ((i * 7) % 11) as f64 + 1.0).collect();
    let base = StlOptions {
        period: 4,
        seasonal: 0,
        trend: 0,
        low_pass: 0,
        robust: false,
        inner_iter: 0,
        outer_iter: 0,
    };
    // Period under 2.
    assert_eq!(
        compute_stl_decomposition(&timestamps, &values, StlOptions { period: 1, ..base }),
        Err(SeriesError::InvalidPeriod {
            period: 1,
            observations: 24,
        })
    );
    // Fewer than two complete cycles (13 > 24 / 2).
    assert_eq!(
        compute_stl_decomposition(&timestamps, &values, StlOptions { period: 13, ..base }),
        Err(SeriesError::InvalidPeriod {
            period: 13,
            observations: 24,
        })
    );
    for (seasonal, trend, low_pass, window) in [
        (2_u32, 0_u32, 0_u32, 2_u32),
        (1, 0, 0, 1),
        (8, 0, 0, 8),
        (0, 3, 0, 3),
        (0, 4, 0, 4),
        (0, 0, 3, 3),
        (0, 0, 6, 6),
    ] {
        let error = compute_stl_decomposition(
            &timestamps,
            &values,
            StlOptions {
                seasonal,
                trend,
                low_pass,
                ..base
            },
        )
        .unwrap_err();
        assert_eq!(
            error,
            SeriesError::InvalidStlWindow {
                parameter: if seasonal != 0 {
                    "seasonal"
                } else if trend != 0 {
                    "trend"
                } else {
                    "low_pass"
                },
                window,
                period: 4,
            }
        );
        // The Display text (and therefore the JS boundary message) names
        // the offending window and the domain.
        assert!(error.to_string().starts_with("invalid STL "));
        assert!(error.to_string().contains(&window.to_string()));
    }
}

#[test]
fn stl_rejects_non_finite_and_structurally_invalid_series() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24).map(|i| (i % 5) as f64).collect();
    let base = StlOptions {
        period: 4,
        seasonal: 0,
        trend: 0,
        low_pass: 0,
        robust: false,
        inner_iter: 0,
        outer_iter: 0,
    };
    let mut with_nan = values.clone();
    with_nan[7] = f64::NAN;
    assert_eq!(
        compute_stl_decomposition(&timestamps, &with_nan, base),
        Err(SeriesError::NonFiniteValue { index: 7 })
    );
    let mut with_inf = values.clone();
    with_inf[3] = f64::INFINITY;
    assert_eq!(
        compute_stl_decomposition(&timestamps, &with_inf, base),
        Err(SeriesError::NonFiniteValue { index: 3 })
    );
    assert_eq!(
        compute_stl_decomposition(&[], &[], base),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_stl_decomposition(&timestamps, &values[..10], base),
        Err(SeriesError::LengthMismatch {
            timestamps: 24,
            values: 10,
        })
    );
}

#[test]
fn stl_rejects_loess_visits_over_budget() {
    // n=10,000, period=5,000 (exactly two cycles), all windows 5,001,
    // robust defaults: passes = (15 + 1) * 2 = 32 and
    // per pass = (10,000 + 10,000) * (5,001 + 3)
    //          + 10,000 * (5,001 + 5,001) = 200,100,000,
    // so 6,403,200,000 visits exceed the 400,000,000 budget.
    let n = 10_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 13) as f64).collect();
    assert_eq!(
        compute_stl_decomposition(
            &timestamps,
            &values,
            StlOptions {
                period: 5_000,
                seasonal: 5_001,
                trend: 5_001,
                low_pass: 5_001,
                robust: true,
                inner_iter: 0,
                outer_iter: 0,
            }
        ),
        Err(SeriesError::TooMuchWork {
            operation: "stl_decompose_series",
            work: 6_403_200_000,
            limit: MAX_STL_VISITS,
        })
    );
}

#[test]
fn mstl_matches_statsmodels_components() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values = [
        12.0, 15.2, 14.4, 18.1, 13.3, 16.0, 15.2, 19.4, 14.1, 17.3, 30.0, 20.2, 15.4, 18.1, 17.3,
        21.0, 16.2, 19.4, 18.1, 22.3, 17.0, 20.2, 19.4, 23.1,
    ];
    let options = MstlOptions {
        periods: vec![4, 6],
        seasonal: Vec::new(),
        trend: 0,
        low_pass: 0,
        iterate: 0,
        inner_iter: 0,
        outer_iter: 0,
    };
    let result = compute_mstl_decomposition(&timestamps, &values, options).unwrap();
    // Statsmodels MSTL(values, periods=(4, 6)).fit() with the defaults
    // (iterate 2, seasonal windows 11/15).
    assert_eq!(result.seasonal.len(), 2);
    for component in &result.seasonal {
        assert_eq!(component.len(), 24);
    }
    assert_eq!(result.trend.len(), 24);
    assert_eq!(result.resid.len(), 24);
    assert_close(result.trend[0], 16.146_720_669_607_31, 1e-8, "mstl trend");
    assert_close(result.trend[10], 19.642_168_809_461_186, 1e-8, "mstl trend");
    assert_close_slice(
        &result.seasonal[0][..4],
        &[
            -4.345_188_212_451_769,
            -0.690_246_954_779_722,
            2.280_133_870_147_657_2,
            2.534_054_394_594_942,
        ],
        1e-8,
        "mstl seasonal 1",
    );
    assert_close_slice(
        &result.seasonal[1][..4],
        &[
            -0.896_953_568_699_356_5,
            -0.291_829_543_720_080_9,
            -3.053_405_508_765_277_6,
            -0.669_032_320_738_899_1,
        ],
        1e-8,
        "mstl seasonal 2",
    );
    assert_close(
        result.resid[10],
        5.219_411_609_147_492_5,
        1e-8,
        "mstl resid",
    );
    // Additive identity across every component.
    for (index, &value) in values.iter().enumerate() {
        let reconstructed = result.trend[index]
            + result.seasonal[0][index]
            + result.seasonal[1][index]
            + result.resid[index];
        assert_close(value, reconstructed, 1e-8, "mstl reconstruction");
    }
    // Explicit per-period windows plus shared trend/low-pass and three
    // refinement iterations:
    // statsmodels MSTL(values, periods=(4, 6), windows=(7, 9),
    // iterate=3, stl_kwargs={"trend": 13, "low_pass": 9}).fit().
    let explicit = compute_mstl_decomposition(
        &timestamps,
        &values,
        MstlOptions {
            periods: vec![4, 6],
            seasonal: vec![7, 9],
            trend: 13,
            low_pass: 9,
            iterate: 3,
            inner_iter: 0,
            outer_iter: 0,
        },
    )
    .unwrap();
    assert_close(
        explicit.trend[0],
        14.758_877_503_800_319,
        1e-8,
        "mstl explicit trend",
    );
    assert_close_slice(
        &explicit.seasonal[0][..4],
        &[
            -3.197_578_442_606_398_2,
            0.306_416_644_449_459_1,
            0.809_653_200_657_993_6,
            2.290_570_931_396_46,
        ],
        1e-8,
        "mstl explicit seasonal 1",
    );
    assert_close_slice(
        &explicit.seasonal[1][..4],
        &[
            -0.873_310_297_448_626_8,
            -0.317_007_389_098_549_53,
            -1.545_520_165_687_926,
            -0.238_979_120_459_049_04,
        ],
        1e-8,
        "mstl explicit seasonal 2",
    );
    assert_close(
        explicit.resid[10],
        5.409_389_237_912_801_5,
        1e-8,
        "mstl explicit resid",
    );
}

#[test]
fn mstl_zero_sentinels_and_single_period_defaults() {
    let timestamps: Vec<i64> = (0..48).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..48)
        .map(|i| 10.0 + (i % 7) as f64 + (i / 7) as f64 * 0.5)
        .collect();
    let base = MstlOptions {
        periods: vec![4, 6],
        seasonal: Vec::new(),
        trend: 0,
        low_pass: 0,
        iterate: 0,
        inner_iter: 0,
        outer_iter: 0,
    };
    let sentinel = compute_mstl_decomposition(&timestamps, &values, base.clone()).unwrap();
    let zero_windows = compute_mstl_decomposition(
        &timestamps,
        &values,
        MstlOptions {
            seasonal: vec![0, 0],
            ..base.clone()
        },
    )
    .unwrap();
    assert_eq!(sentinel, zero_windows);
    // One period: statsmodels forces iterate to 1 and the default
    // seasonal window is 11 (`7 + 4 * (i + 1)`, i = 0), so MSTL is
    // exactly one default STL fit with seasonal 11 at the same
    // iteration counts.
    let single_mstl = compute_mstl_decomposition(
        &timestamps,
        &values,
        MstlOptions {
            periods: vec![12],
            iterate: 5,
            ..base.clone()
        },
    )
    .unwrap();
    let single_stl = compute_stl_decomposition(
        &timestamps,
        &values,
        StlOptions {
            period: 12,
            seasonal: 11,
            trend: 0,
            low_pass: 0,
            robust: false,
            inner_iter: 0,
            outer_iter: 0,
        },
    )
    .unwrap();
    assert_eq!(single_mstl.trend, single_stl.trend);
    assert_eq!(single_mstl.seasonal, vec![single_stl.seasonal]);
    assert_eq!(single_mstl.resid, single_stl.resid);
    // Non-zero inner/outer iteration counts run the explicit branches
    // (outer robustness passes included) and still reconstruct.
    let iterated = compute_mstl_decomposition(
        &timestamps,
        &values,
        MstlOptions {
            periods: vec![4],
            iterate: 2,
            inner_iter: 1,
            outer_iter: 1,
            ..base.clone()
        },
    )
    .unwrap();
    for (index, &value) in values.iter().enumerate() {
        assert_close(
            value,
            iterated.trend[index] + iterated.seasonal[0][index] + iterated.resid[index],
            1e-8,
            "mstl iterated reconstruction",
        );
    }
}

#[test]
fn mstl_rejects_invalid_periods_windows_and_series() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24).map(|i| ((i * 7) % 11) as f64 + 1.0).collect();
    let base = MstlOptions {
        periods: vec![4],
        seasonal: Vec::new(),
        trend: 0,
        low_pass: 0,
        iterate: 0,
        inner_iter: 0,
        outer_iter: 0,
    };
    assert_eq!(
        compute_mstl_decomposition(
            &timestamps,
            &values,
            MstlOptions {
                periods: Vec::new(),
                ..base.clone()
            }
        ),
        Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: 24,
        })
    );
    for period in [1_u32, 13] {
        assert_eq!(
            compute_mstl_decomposition(
                &timestamps,
                &values,
                MstlOptions {
                    periods: vec![period],
                    ..base.clone()
                }
            ),
            Err(SeriesError::InvalidPeriod {
                period,
                observations: 24,
            })
        );
    }
    assert_eq!(
        compute_mstl_decomposition(
            &timestamps,
            &values,
            MstlOptions {
                periods: vec![4, 4],
                ..base.clone()
            }
        ),
        Err(SeriesError::DuplicatePeriod {
            index: 1,
            period: 4,
        })
    );
    assert_eq!(
        compute_mstl_decomposition(
            &timestamps,
            &values,
            MstlOptions {
                periods: vec![6, 4],
                ..base.clone()
            }
        ),
        Err(SeriesError::UnsortedPeriod {
            index: 1,
            previous: 6,
            current: 4,
        })
    );
    assert_eq!(
        compute_mstl_decomposition(
            &timestamps,
            &values,
            MstlOptions {
                periods: vec![4, 6],
                seasonal: vec![7],
                ..base.clone()
            }
        ),
        Err(SeriesError::MstlWindowCountMismatch {
            periods: 2,
            windows: 1,
        })
    );
    for (seasonal, trend, low_pass, parameter, window) in [
        (vec![8_u32], 0_u32, 0_u32, "seasonal", 8_u32),
        (Vec::new(), 4, 0, "trend", 4),
        (Vec::new(), 0, 3, "low_pass", 3),
    ] {
        let error = compute_mstl_decomposition(
            &timestamps,
            &values,
            MstlOptions {
                seasonal,
                trend,
                low_pass,
                ..base.clone()
            },
        )
        .unwrap_err();
        assert_eq!(
            error,
            SeriesError::InvalidStlWindow {
                parameter,
                window,
                period: 4,
            }
        );
        assert!(error.to_string().starts_with("invalid STL "));
    }
    let mut with_nan = values.clone();
    with_nan[7] = f64::NAN;
    assert_eq!(
        compute_mstl_decomposition(&timestamps, &with_nan, base.clone()),
        Err(SeriesError::NonFiniteValue { index: 7 })
    );
    assert_eq!(
        compute_mstl_decomposition(&[], &[], base.clone()),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_mstl_decomposition(&timestamps, &values[..10], base),
        Err(SeriesError::LengthMismatch {
            timestamps: 24,
            values: 10,
        })
    );
}

#[test]
fn mstl_rejects_loess_visits_over_budget() {
    // n=10,000, periods (4,000, 4,500), all windows 5,001, defaults:
    // passes = (0 + 1) * 5 * 2 iterations = 10 and per-period per-pass
    // visits (n + 2p) * 5,004 + n * 10,002:
    //   p=4,000: 18,000 * 5,004 + 10,000 * 10,002 = 180,092,000
    //   p=4,500: 19,000 * 5,004 + 10,000 * 10,002 = 195,096,000
    // summed and multiplied by the passes: 10 * 385,188,000 =
    // 3,851,880,000, far above the 400,000,000 budget.
    let n = 10_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 13) as f64).collect();
    assert_eq!(
        compute_mstl_decomposition(
            &timestamps,
            &values,
            MstlOptions {
                periods: vec![4_000, 4_500],
                seasonal: vec![5_001, 5_001],
                trend: 5_001,
                low_pass: 5_001,
                iterate: 0,
                inner_iter: 0,
                outer_iter: 0,
            }
        ),
        Err(SeriesError::TooMuchWork {
            operation: "mstl_decompose_series",
            work: 3_851_880_000,
            limit: MAX_STL_VISITS,
        })
    );
}

#[test]
fn lag_features_are_strictly_past_only() {
    let timestamps = [0, 1_000, 2_000, 3_000, 4_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0];
    // Rows align to targets x_2, x_3, x_4; every entry is from a
    // strictly earlier index than its row's target (x_t never used).
    assert_eq!(
        compute_lag_features(&timestamps, &values, 2),
        Ok(vec![20.0, 10.0, 30.0, 20.0, 40.0, 30.0])
    );
    assert_eq!(
        compute_lag_features(&timestamps, &values, 1),
        Ok(vec![10.0, 20.0, 30.0, 40.0])
    );
    assert_eq!(
        compute_lag_features(&timestamps, &values, 4),
        Ok(vec![40.0, 30.0, 20.0, 10.0])
    );
}

#[test]
fn lag_features_reject_invalid_lag_and_series() {
    let timestamps = [0, 1_000, 2_000];
    let values = [1.0, 2.0, 3.0];
    assert_eq!(
        compute_lag_features(&timestamps, &values, 0),
        Err(SeriesError::InvalidLag { lag: 0 })
    );
    assert_eq!(
        compute_lag_features(&timestamps, &values, 3),
        Err(SeriesError::LagTooLarge {
            max_lag: 3,
            max_allowed: 2,
        })
    );
    assert_eq!(
        compute_lag_features(&[], &[], 1),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_lag_features(&[0, 0], &[1.0, 2.0], 1),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
    // The entry cap is checked before allocating the matrix.
    let big_timestamps: Vec<i64> = (0..3_001).collect();
    let big_values = vec![1.0_f64; 3_001];
    assert_eq!(
        compute_lag_features(&big_timestamps, &big_values, 2_000),
        Err(SeriesError::TooManyFeatures {
            count: 2_002_000,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
}

#[test]
fn differenced_series_matches_definition_and_rejects_overflow() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 4.0, 9.0, 16.0];
    assert_eq!(
        compute_differenced(&timestamps, &values, 1),
        Ok(vec![3.0, 5.0, 7.0])
    );
    assert_eq!(
        compute_differenced(&timestamps, &values, 2),
        Ok(vec![8.0, 12.0])
    );
    assert_eq!(
        compute_differenced(&timestamps, &values, 0),
        Err(SeriesError::InvalidLag { lag: 0 })
    );
    assert_eq!(
        compute_differenced(&timestamps, &values, 4),
        Err(SeriesError::LagTooLarge {
            max_lag: 4,
            max_allowed: 3,
        })
    );
    // Opposite extremes: the difference overflows f64 -> error.
    assert_eq!(
        compute_differenced(&[0, 1_000], &[-1.0e308, 1.0e308], 1),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_differenced(&[0, 0], &[1.0, 2.0], 1),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
}

#[test]
fn rolling_features_match_definition_over_trailing_window() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    // Window (t-2000, t], columns [mean, std, min, max, median,
    // slope, autocorr_lag1]; two-sample windows have slope
    // 1/1000 per ms and lag-1 autocorrelation -1/2.
    let actual = compute_rolling_features(&timestamps, &values, 2_000).unwrap();
    assert_close_slice(
        &actual,
        &[
            1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.5, 0.5, 1.0, 2.0, 1.5, 0.001, -0.5, 2.5, 0.5, 2.0,
            3.0, 2.5, 0.001, -0.5, 3.5, 0.5, 3.0, 4.0, 3.5, 0.001, -0.5,
        ],
        1e-12,
        "rolling features [1,2,3,4]",
    );
    // Odd-size median/slope/autocorr on a three-sample window.
    let odd = compute_rolling_features(&[0, 1_000, 2_000], &[3.0, 1.0, 2.0], 10_000).unwrap();
    assert_close_slice(
        &odd[14..],
        &[2.0, 0.816_496_580_927_726, 1.0, 3.0, 2.0, -0.000_5, -0.5],
        1e-12,
        "rolling features odd window last row",
    );
}

#[test]
fn rolling_features_fallbacks_and_invalid_inputs() {
    // Constant windows: slope/autocorr fall back to the defined 0.
    assert_eq!(
        compute_rolling_features(&[0, 1_000, 2_000], &[5.0, 5.0, 5.0], 10_000),
        Ok(vec![
            5.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 5.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 5.0, 0.0, 5.0,
            5.0, 5.0, 0.0, 0.0,
        ])
    );
    // Across a large gap each window holds only its anchor.
    assert_eq!(
        compute_rolling_features(&[0, 100_000], &[10.0, 20.0], 1_000),
        Ok(vec![
            10.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 20.0, 0.0, 20.0, 20.0, 20.0, 0.0, 0.0,
        ])
    );
    assert_eq!(
        compute_rolling_features(&[0], &[1.0], 0),
        Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
    );
    assert_eq!(
        compute_rolling_features(&[], &[], 1_000),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_rolling_features(&[0, 0], &[1.0, 2.0], 1_000),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
    // The mean column inherits rolling-mean overflow atomicity.
    assert_eq!(
        compute_rolling_features(&[0, 1], &[1.0e308, 1.0e308], 10),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn dominant_fft_matches_rfft_reference_cases() {
    // Period-4 cosine sampled 16 times: bin 4, raw power (n/2)^2.
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let mut cosine = Vec::with_capacity(16);
    for _ in 0..4 {
        cosine.extend([1.0, 0.0, -1.0, 0.0]);
    }
    let dominant = compute_dominant_fft(&timestamps, &cosine).unwrap();
    assert_eq!(dominant.bin_index, 4);
    assert_close(dominant.period_samples, 4.0, 1e-12, "fft period");
    assert_close(dominant.power, 64.0, 1e-12, "fft power");
    assert_close(dominant.frequency, 0.25, 1e-12, "fft frequency");
    // n = 2: the single non-DC bin is the Nyquist bin.
    let two = compute_dominant_fft(&[0, 1_000], &[0.0, 2.0]).unwrap();
    assert_eq!(two.bin_index, 1);
    assert_close(two.period_samples, 2.0, 1e-12, "fft n=2 period");
    assert_close(two.power, 4.0, 1e-12, "fft n=2 power");
    // Irregular literal series (NumPy rfft reference values).
    let timestamps8: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let dominant8 =
        compute_dominant_fft(&timestamps8, &[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]).unwrap();
    assert_eq!(dominant8.bin_index, 3);
    assert_close(
        dominant8.period_samples,
        2.666_666_666_666_666_5,
        1e-12,
        "fft period n=8",
    );
    assert_close(
        dominant8.power,
        125.284_271_247_461_87,
        1e-12,
        "fft power n=8",
    );
    assert_close(dominant8.frequency, 0.375, 1e-12, "fft frequency n=8");
}

#[test]
fn dominant_fft_rejects_constant_single_and_invalid() {
    assert_eq!(
        compute_dominant_fft(&[0, 1, 2], &[7.0, 7.0, 7.0]),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_dominant_fft(&[1_700], &[42.0]),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1,
        })
    );
    assert_eq!(compute_dominant_fft(&[], &[]), Err(SeriesError::EmptyInput));
    assert_eq!(
        compute_dominant_fft(&[0, 0], &[1.0, 2.0]),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0,
        })
    );
    assert_eq!(
        compute_dominant_fft(&[0, 1], &[1.0, f64::NAN]),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
}

#[test]
fn fft_spectrum_matches_direct_dft_for_arbitrary_lengths() {
    // Bluestein path vs the direct DFT definition, across
    // prime/composite/odd lengths (the FFT path is only used
    // above FFT_DIRECT_MAX_POINTS in production, but the
    // spectrum helper itself must be correct for every n).
    for n in [2_usize, 3, 4, 5, 17, 100, 101, 257] {
        let centred: Vec<f64> = (0..n)
            .map(|i| (((i * 37) % 11) as f64) - 5.0 + (i as f64) * 0.001)
            .collect();
        let spectrum = fft_power_spectrum(&centred).unwrap();
        assert_eq!(spectrum.len(), n, "spectrum length n={n}");
        for (bin, entry) in spectrum.iter().enumerate() {
            let count = n as f64;
            let (mut real, mut imag) = (0.0_f64, 0.0_f64);
            for (t, &value) in centred.iter().enumerate() {
                let steps = (bin as u128 * t as u128) % n as u128;
                #[allow(clippy::cast_precision_loss)]
                let angle = 2.0 * core::f64::consts::PI * steps as f64 / count;
                let (sin, cos) = angle.sin_cos();
                real += value * cos;
                imag -= value * sin;
            }
            assert_close(entry.re, real, 1e-9, "fft real part");
            assert_close(entry.im, imag, 1e-9, "fft imag part");
        }
    }
}

#[test]
fn dominant_fft_large_inputs_use_fft_path_with_known_bins() {
    // n = 10,000 (composite, FFT path): period-4 pattern, bin
    // 2500, raw power (n/2)^2 for unit-amplitude cosine.
    let n = 10_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let pattern = [1.0, 0.0, -1.0, 0.0];
    let cosine: Vec<f64> = (0..n).map(|i| pattern[i % 4]).collect();
    let dominant = compute_dominant_fft(&timestamps, &cosine).unwrap();
    assert_eq!(dominant.bin_index, 2_500);
    assert_close(dominant.period_samples, 4.0, 1e-9, "fft period n=10000");
    assert_close(dominant.power, 25_000_000.0, 1e-9, "fft power n=10000");
    // n = 10,007 (prime, FFT path): 137 whole cycles, bin 137.
    let n = 10_007_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    #[allow(clippy::cast_precision_loss)]
    let count = n as f64;
    let wave: Vec<f64> = (0..n)
        .map(|t| (2.0 * core::f64::consts::PI * 137.0 * t as f64 / count).cos())
        .collect();
    let dominant = compute_dominant_fft(&timestamps, &wave).unwrap();
    assert_eq!(dominant.bin_index, 137);
    assert_close(
        dominant.power,
        (count / 2.0) * (count / 2.0),
        1e-6,
        "fft power prime",
    );
}

#[test]
fn dominant_fft_large_tie_breaks_to_smallest_bin() {
    // Two equal-amplitude components (bins 1000 and 2000 at
    // n=10,000) tie mathematically; the FFT path must keep the
    // smallest bin despite convolution rounding noise.
    let n = 10_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    #[allow(clippy::cast_precision_loss)]
    let count = n as f64;
    let wave: Vec<f64> = (0..n)
        .map(|t| {
            #[allow(clippy::cast_precision_loss)]
            let step = t as f64;
            (2.0 * core::f64::consts::PI * 1_000.0 * step / count).cos()
                + (2.0 * core::f64::consts::PI * 2_000.0 * step / count).cos()
        })
        .collect();
    let dominant = compute_dominant_fft(&timestamps, &wave).unwrap();
    assert_eq!(dominant.bin_index, 1_000);
    assert_close(dominant.period_samples, 10.0, 1e-9, "fft tie period");
    assert_close(dominant.power, 25_000_000.0, 1e-6, "fft tie power");
}

#[test]
fn dominant_fft_rejects_inputs_over_point_cap() {
    let n = MAX_FFT_POINTS + 1;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let error = compute_dominant_fft(&timestamps, &values).unwrap_err();
    assert_eq!(
        error,
        SeriesError::TooMuchWork {
            operation: "dominant_fft_series",
            work: n as u128,
            limit: MAX_FFT_POINTS,
        }
    );
    let message = error.to_string();
    assert!(message.contains("dominant_fft_series"), "{message}");
    assert!(message.contains(&MAX_FFT_POINTS.to_string()), "{message}");
}

#[test]
fn median_value_matches_sorted_definition() {
    for n in 1..=40_usize {
        let values: Vec<f64> = (0..n).map(|i| (((i * 29) % 7) as f64) - 3.0).collect();
        let mut sorted = values.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let middle = n / 2;
        let expected = if n % 2 == 1 {
            sorted[middle]
        } else {
            sorted[middle - 1] / 2.0 + sorted[middle] / 2.0
        };
        assert_eq!(median_value(&values).unwrap(), expected, "median n={n}");
    }
    assert_eq!(median_value(&[]), Err(SeriesError::EmptyInput));
}

#[test]
fn rolling_features_reject_window_samples_over_budget() {
    // Full-length window over n=6000: sum of window sizes is
    // 6000*6001/2 = 18,003,000 > the budget; the pre-scan must
    // reject with the exact total before any statistic runs.
    let n = 6_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    let error = compute_rolling_features(&timestamps, &values, i64::MAX / 2).unwrap_err();
    assert_eq!(
        error,
        SeriesError::TooMuchWork {
            operation: "rolling_features_series",
            work: 18_003_000,
            limit: MAX_ROLLING_WINDOW_SAMPLES,
        }
    );
    assert!(error.to_string().contains("rolling_features_series"));
}

#[test]
fn mutual_info_rejects_pair_visits_over_budget() {
    // 5000 rows x 2 features = 50,000,000 pair visits > budget.
    let rows = 5_000_usize;
    let mut features = Vec::with_capacity(rows * 2);
    let mut target = Vec::with_capacity(rows);
    for i in 0..rows {
        features.push(((i % 89) as f64) * 0.02);
        features.push(((i % 53) as f64) * 0.03 + 1.0);
        target.push(((i % 97) as f64) * 0.01);
    }
    let error = compute_feature_selection(&features, &target, 2, "mutual_info").unwrap_err();
    assert_eq!(
        error,
        SeriesError::TooMuchWork {
            operation: "feature_selection_series (mutual_info)",
            work: 50_000_000,
            limit: MAX_MUTUAL_INFO_PAIR_VISITS,
        }
    );
}

#[test]
fn optimised_smoothers_reject_fit_work_over_budget() {
    // n chosen from the budget constant so each model's
    // worst-case starts*evals*n product just exceeds it.
    let ses_n = MAX_FORECAST_FIT_SAMPLE_VISITS / (3 * 500) + 1;
    let timestamps: Vec<i64> = (0..ses_n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..ses_n).map(|i| 10.0 + (i % 7) as f64).collect();
    assert_eq!(
        compute_simple_exponential_smoothing_forecast(&timestamps, &values, 2),
        Err(SeriesError::TooMuchWork {
            operation: "simple_exponential_smoothing_forecast_series",
            work: ses_n as u128 * 3 * 500,
            limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
        })
    );
    let holt_n = MAX_FORECAST_FIT_SAMPLE_VISITS / (4 * 1_000) + 1;
    let timestamps: Vec<i64> = (0..holt_n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..holt_n).map(|i| 10.0 + (i % 7) as f64).collect();
    assert_eq!(
        compute_holt_forecast(&timestamps, &values, 2),
        Err(SeriesError::TooMuchWork {
            operation: "holt_forecast_series",
            work: holt_n as u128 * 4 * 1_000,
            limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
        })
    );
    let hw_n = MAX_FORECAST_FIT_SAMPLE_VISITS / (4 * 2_000) + 1;
    let timestamps: Vec<i64> = (0..hw_n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..hw_n).map(|i| 10.0 + (i % 7) as f64).collect();
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &values, 12, 2, "additive"),
        Err(SeriesError::TooMuchWork {
            operation: "holt_winters_forecast_series",
            work: hw_n as u128 * 4 * 2_000,
            limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
        })
    );
}

#[test]
fn backtest_rejects_fold_work_over_budget() {
    // Expanding SES folds: the charged work is the sum over origins of
    // (3 * 500 * origin + horizon) visits - the fit plus one visit per
    // generated horizon forecast step - which is over MAX_BACKTEST_VISITS
    // for both horizons here. The budget is checked after fold
    // construction and before the first refit, so this errors without
    // fitting anything.
    let n = 1_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| 10.0 + (i % 7) as f64).collect();
    for horizon in [1_u32, 2] {
        let error = compute_forecast_backtest(
            &timestamps,
            &values,
            "ses",
            horizon,
            "expanding",
            10,
            1,
            0,
            1,
        )
        .unwrap_err();
        match error {
            SeriesError::TooMuchWork {
                operation,
                work,
                limit,
            } => {
                assert_eq!(operation, "forecast_backtest_series");
                assert_eq!(limit, MAX_BACKTEST_VISITS);
                let first_origin = 10_u128;
                let last_origin = n as u128 - u128::from(horizon);
                let folds = last_origin - first_origin + 1;
                let origin_sum = (first_origin + last_origin) * folds / 2;
                let expected = 3 * 500 * origin_sum + folds * u128::from(horizon);
                assert_eq!(work, expected, "horizon {horizon}");
                assert!(work > MAX_BACKTEST_VISITS as u128);
            }
            other => panic!("expected TooMuchWork, got {other:?}"),
        }
    }
    // The same call on a short series stays inside the budget and runs.
    let short = 40_usize;
    let timestamps: Vec<i64> = (0..short).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..short).map(|i| 10.0 + (i % 7) as f64).collect();
    assert!(
        compute_forecast_backtest(&timestamps, &values, "ses", 1, "expanding", 10, 1, 0, 1).is_ok()
    );
}

#[test]
fn rolling_mean_and_std_reject_window_samples_over_budget() {
    // Full-length window over n=6000: sum of window sizes is
    // 6000*6001/2 = 18,003,000 > the shared rolling budget; the
    // pre-scan must reject before any window is evaluated.
    let n = 6_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_rolling_mean(&timestamps, &values, i64::MAX / 2),
        Err(SeriesError::TooMuchWork {
            operation: "rolling_mean_series",
            work: 18_003_000,
            limit: MAX_ROLLING_WINDOW_SAMPLES,
        })
    );
    assert_eq!(
        compute_rolling_std(&timestamps, &values, i64::MAX / 2),
        Err(SeriesError::TooMuchWork {
            operation: "rolling_std_series",
            work: 18_003_000,
            limit: MAX_ROLLING_WINDOW_SAMPLES,
        })
    );
}

#[test]
fn autocovariance_fft_matches_direct_sums() {
    // The pair-visit formula is `sum_k (n-k)` over the lag range.
    assert_eq!(autocovariance_direct_work(10, 5, false), 35);
    assert_eq!(autocovariance_direct_work(10, 5, true), 45);
    assert_eq!(autocovariance_direct_work(10, 0, true), 10);
    for n in [2_usize, 3, 5, 16, 17, 100, 257, 1_000] {
        let centred: Vec<f64> = (0..n)
            .map(|i| (((i * 37) % 11) as f64) * 0.37 - 1.85 + ((i % 5) as f64) * 0.11)
            .collect();
        for max_lag in [n - 1, n / 2] {
            let direct = autocovariance_sums_direct(&centred, max_lag).unwrap();
            let fft = autocovariance_sums_fft(&centred, max_lag).unwrap();
            assert_close_slice(
                &fft,
                &direct,
                1e-9,
                &format!("autocovariance fft n={n} lag={max_lag}"),
            );
        }
    }
}

#[test]
fn autocorrelation_fft_path_matches_direct_spot_lags() {
    // n=50,000, lag=1,000: direct visits 49,549,500 > the 40M
    // budget, so the public call must take the FFT path; spot
    // lags are checked against direct sums computed here.
    let n = 50_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64;
            10.0 + (t * 0.017).sin() + ((i % 97) as f64) * 0.01
        })
        .collect();
    let actual =
        compute_autocorrelation(&timestamps, &values, 1_000, false, false, 0.0, true).unwrap();
    assert_eq!(actual.len(), 1_001);
    assert_eq!(actual[0], 1.0);
    let centred = centred_scaled_values(&values).unwrap();
    let denominator: f64 = centred.iter().map(|&c| c * c).sum();
    for &lag in &[1_usize, 2, 17, 100, 999, 1_000] {
        let mut numerator = 0.0_f64;
        for index in 0..(n - lag) {
            numerator += centred[index] * centred[index + lag];
        }
        assert_close(
            actual[lag],
            numerator / denominator,
            1e-8,
            &format!("acf fft-path lag {lag}"),
        );
    }
}

#[test]
fn autocorrelation_rejects_direct_work_over_budget_for_long_series() {
    // n over the FFT cap with a lag whose direct pair visits
    // (~5e11) exceed the budget: TooMuchWork before allocating
    // the centred copy.
    let n = MAX_FFT_POINTS + 1;
    let lag = (n - 1) as u32;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_autocorrelation(&timestamps, &values, lag, false, false, 0.0, true),
        Err(SeriesError::TooMuchWork {
            operation: "autocorrelation_series",
            work: autocovariance_direct_work(n, n - 1, true),
            limit: MAX_AUTOCORRELATION_PAIR_VISITS,
        })
    );
}

#[test]
fn pacf_rejects_levinson_visits_over_budget() {
    // n=20,000, lag=10,000 (the statsmodels domain edge):
    // Levinson visits 10,000*9,999 = 99,990,000 > the budget.
    let n = 20_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_partial_autocorrelation(&timestamps, &values, 10_000, "ywadjusted", 0.0),
        Err(SeriesError::TooMuchWork {
            operation: "partial_autocorrelation_series",
            work: 99_990_000,
            limit: MAX_PACF_LEVINSON_VISITS,
        })
    );
}

#[test]
fn partial_autocorrelation_fft_path_matches_direct_spot_lags() {
    // n=50,000, lag=1,000: Levinson visits fit the budget but
    // the gamma pair visits (49,549,500) exceed it, so the
    // autocovariances come from the FFT path. Lags 1-2 are
    // checked against direct adjusted autocovariances.
    let n = 50_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64;
            10.0 + (t * 0.017).sin() + ((i % 97) as f64) * 0.01
        })
        .collect();
    let actual =
        compute_partial_autocorrelation(&timestamps, &values, 1_000, "ywadjusted", 0.0).unwrap();
    assert_eq!(actual.len(), 1_001);
    assert_eq!(actual[0], 1.0);
    let centred = centred_scaled_values(&values).unwrap();
    let sums = autocovariance_sums_direct(&centred, 2).unwrap();
    #[allow(clippy::cast_precision_loss)]
    let gamma = |k: usize| sums[k] / (n - k) as f64;
    let phi11 = gamma(1) / gamma(0);
    assert_close(actual[1], phi11, 1e-8, "pacf fft-path lag 1");
    let sigma = gamma(0) - phi11 * gamma(1);
    assert_close(
        actual[2],
        (gamma(2) - phi11 * gamma(1)) / sigma,
        1e-8,
        "pacf fft-path lag 2",
    );
}

#[test]
fn seasonal_rejects_filter_visits_over_budget() {
    // n=20,000, even period 5,000: filter_len 5,001 and
    // trend_count 15,000 give 75,015,000 weighted visits.
    let n = 20_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &values, 5_000, "additive"),
        Err(SeriesError::TooMuchWork {
            operation: "seasonal_decompose_series",
            work: 75_015_000,
            limit: MAX_SEASONAL_FILTER_VISITS,
        })
    );
}

#[test]
fn adf_rejects_qr_work_over_entry_capacity() {
    // Lag 200 over n=1,201: 1,000 observations x 202 parameters
    // is only 202,000 design entries (under the entry cap) but
    // 1,000*202^2 = 40,804,000 QR work units (over budget).
    let n = 1_201_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps, &values, 200, "c"),
        Err(SeriesError::TooMuchWork {
            operation: "augmented_dickey_fuller_series",
            work: 40_804_000,
            limit: MAX_QR_WORK,
        })
    );
    // Entry-cap-dominated: lag 300 over n=4,000 with "ctt" gives
    // 3,699 observations x 304 parameters = 1,124,496 design
    // entries, rejected before allocation (and before the QR
    // work check, which is downstream of the entry cap).
    let n = 4_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps, &values, 300, "ctt"),
        Err(SeriesError::DesignTooLarge {
            entries: 1_124_496,
            limit: MAX_DESIGN_ENTRIES,
        })
    );
}

#[test]
fn ar_rejects_qr_and_horizon_prediction_work() {
    // (a) QR-dominated: p=200 over n=1,200 -> 1,000 x 201 design
    // (201,000 entries) but 1,000*201^2 = 40,401,000 QR units
    // plus (1,000+1)*200 prediction visits.
    let timestamps: Vec<i64> = (0..1_200).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..1_200).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 200, 1),
        Err(SeriesError::TooMuchWork {
            operation: "ar_forecast_series",
            work: 40_601_200,
            limit: MAX_QR_WORK,
        })
    );
    // (b) Horizon-dominated: p=100 over n=300 fits QR easily,
    // but horizon*p prediction visits alone are 100,000,000.
    let timestamps: Vec<i64> = (0..300).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..300).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 100, 1_000_000),
        Err(SeriesError::TooMuchWork {
            operation: "ar_forecast_series",
            work: 102_060_200,
            limit: MAX_QR_WORK,
        })
    );
    // Entry-cap-dominated: p=250 over n=5,000 gives 4,750
    // observations x 251 parameters = 1,192,250 design entries,
    // rejected before allocation.
    let timestamps: Vec<i64> = (0..5_000).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..5_000).map(|i| (i % 97) as f64).collect();
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 250, 1),
        Err(SeriesError::DesignTooLarge {
            entries: 1_192_250,
            limit: MAX_DESIGN_ENTRIES,
        })
    );
}

#[test]
fn streaming_sse_matches_collecting_runners() {
    // The allocation-free objectives must reproduce the
    // collecting runners' SSE (same terms, same order) for every
    // parameter point, including a reused Holt-Winters scratch
    // buffer carrying the previous run's seasonal state.
    let values: Vec<f64> = (0..40)
        .map(|i| 20.0 + (i as f64 * 0.37).sin() * 3.0 + (i % 5) as f64)
        .collect();
    for alpha in [0.0_f64, 0.3, 1.0] {
        let (fitted, _) = ses_run(&values, alpha).unwrap();
        let expected = sse_of_fitted(&values[1..], &fitted[1..]);
        assert_close(
            ses_sse(&values, alpha),
            expected,
            1e-12,
            "ses streaming sse",
        );
    }
    let (initial_level, initial_trend) = holt_initial_state(&values).unwrap();
    for (alpha, beta) in [(0.0_f64, 0.0_f64), (0.4, 0.2), (1.0, 1.0)] {
        let (fitted, _, _) = holt_run(&values, alpha, beta, initial_level, initial_trend).unwrap();
        let expected = sse_of_fitted(&values[1..], &fitted[1..]);
        assert_close(
            holt_sse(&values, alpha, beta, initial_level, initial_trend),
            expected,
            1e-12,
            "holt streaming sse",
        );
    }
    for model in [SeasonalModel::Additive, SeasonalModel::Multiplicative] {
        let initial = holt_winters_initial_state(&values, 12, model).unwrap();
        let mut scratch: Vec<f64> = Vec::new();
        for (alpha, beta, gamma) in [
            (0.2_f64, 0.1_f64, 0.3_f64),
            (0.9, 0.05, 0.8),
            (1.0, 1.0, 1.0),
        ] {
            let expected = match holt_winters_run(&values, 12, model, alpha, beta, gamma, &initial)
            {
                Ok((fitted, _, _, _)) => sse_of_fitted(&values, &fitted),
                Err(_) => f64::INFINITY,
            };
            let actual = holt_winters_sse(
                &values,
                12,
                model,
                alpha,
                beta,
                gamma,
                &initial,
                &mut scratch,
            );
            if expected.is_infinite() {
                assert!(actual.is_infinite(), "hw streaming sse should be infinite");
            } else {
                assert_close(actual, expected, 1e-12, "hw streaming sse");
            }
        }
    }
}

#[test]
fn forecast_options_parsers_are_explicit() {
    assert_eq!(parse_forecast_criterion(""), Ok(ForecastCriterion::None));
    assert_eq!(
        parse_forecast_criterion(" none "),
        Ok(ForecastCriterion::None)
    );
    assert_eq!(parse_forecast_criterion("AIC"), Ok(ForecastCriterion::Aic));
    assert_eq!(parse_forecast_criterion("BIC"), Ok(ForecastCriterion::Bic));
    assert_eq!(
        parse_forecast_criterion("aic"),
        Err(SeriesError::UnknownForecastCriterion("aic".to_owned()))
    );
    // Transform + lambda sentinel rules: NaN estimates, finite is
    // caller-supplied, infinite is an error; lambda is ignored for
    // the none/log spellings.
    assert_eq!(
        parse_forecast_transform("", 0.5),
        Ok(ForecastTransform::None)
    );
    assert_eq!(
        parse_forecast_transform("log", f64::NAN),
        Ok(ForecastTransform::Log)
    );
    assert_eq!(
        parse_forecast_transform("boxcox", f64::NAN),
        Ok(ForecastTransform::BoxCox(None))
    );
    assert_eq!(
        parse_forecast_transform("boxcox", 0.5),
        Ok(ForecastTransform::BoxCox(Some(0.5)))
    );
    assert_eq!(
        parse_forecast_transform("boxcox", f64::INFINITY),
        Err(SeriesError::InvalidBoxCoxLambda {
            lambda: f64::INFINITY
        })
    );
    assert_eq!(
        parse_forecast_transform("sqrt", 0.5),
        Err(SeriesError::UnknownForecastTransform("sqrt".to_owned()))
    );
    assert_eq!(parse_forecast_scale(""), Ok(None));
    assert_eq!(parse_forecast_scale("none"), Ok(None));
    assert_eq!(
        parse_forecast_scale("standard"),
        Ok(Some(ScalerMethod::Standard))
    );
    assert_eq!(
        parse_forecast_scale("minmax"),
        Ok(Some(ScalerMethod::MinMax))
    );
    assert_eq!(
        parse_forecast_scale("robust"),
        Err(SeriesError::UnknownForecastScale("robust".to_owned()))
    );
}

#[test]
fn boxcox_roundtrip_and_lambda_estimate_match_scipy_mle() {
    // Forward/inverse are exact inverses on the positive domain,
    // including the lambda = 0 (log) case.
    for lambda in [-1.5_f64, -0.2, 0.0, 0.5, 1.0, 2.0] {
        for value in [0.5_f64, 1.0, 7.25, 300.0] {
            let transformed = boxcox_value(value, lambda).unwrap();
            let restored = boxcox_inverse_value(transformed, lambda).unwrap();
            assert_close(restored, value, 1e-12, "boxcox roundtrip");
        }
    }
    // No real inverse when lambda * y + 1 <= 0.
    assert_eq!(
        boxcox_inverse_value(-10.0, 1.0),
        Err(SeriesError::NonFiniteResult)
    );
    // Deterministic lognormal-shaped series (10 * exp(z)): SciPy
    // boxcox_normmax(method="mle") gives lambda = -0.1349632925273081.
    let series = [
        3.011942, 6.7032, 13.498588, 4.065697, 22.255409, 11.051709, 8.187308, 30.04166, 5.488116,
        16.487213, 3.678794, 24.596031, 10.0, 7.408182, 20.137527, 4.49329, 36.692967, 6.065307,
        12.214028, 3.328711,
    ];
    let estimated = estimate_boxcox_lambda(&series).unwrap();
    assert_close(
        estimated,
        -0.134_963_292_527_308_1,
        1e-6,
        "estimated lambda",
    );
    assert_eq!(
        estimate_boxcox_lambda(&[4.0, 4.0, 4.0]),
        Err(SeriesError::ZeroVariance)
    );
}

#[test]
fn damped_recursions_match_streaming_objectives_and_damp_the_trend() {
    // Fixed-phi damped Holt/HW streaming SSE equals the collecting
    // runner's SSE (the §10.12 equivalence the optimiser relies on).
    let values: Vec<f64> = (0..40)
        .map(|i| 20.0 + (i as f64 * 0.37).sin() * 3.0 + (i % 5) as f64)
        .collect();
    let (initial_level, initial_trend) = holt_initial_state(&values).unwrap();
    let (fitted, _, _) =
        holt_run_damped(&values, 0.4, 0.2, 0.9, initial_level, initial_trend).unwrap();
    assert_close(
        holt_sse_damped(&values, 0.4, 0.2, 0.9, initial_level, initial_trend),
        sse_of_fitted(&values[1..], &fitted[1..]),
        1e-12,
        "damped holt streaming sse",
    );
    // At phi = 1 the damped runners reproduce the legacy ones exactly.
    assert_eq!(
        holt_run_damped(&values, 0.4, 0.2, 1.0, initial_level, initial_trend).unwrap(),
        holt_run(&values, 0.4, 0.2, initial_level, initial_trend).unwrap()
    );
    let initial = holt_winters_initial_state(&values, 5, SeasonalModel::Additive).unwrap();
    let (fitted, _, _, _) = holt_winters_run_damped(
        &values,
        5,
        SeasonalModel::Additive,
        0.3,
        0.1,
        0.2,
        0.85,
        &initial,
    )
    .unwrap();
    let mut scratch: Vec<f64> = Vec::new();
    assert_close(
        holt_winters_sse_damped(
            &values,
            5,
            SeasonalModel::Additive,
            0.3,
            0.1,
            0.2,
            0.85,
            &initial,
            &mut scratch,
        ),
        sse_of_fitted(&values, &fitted),
        1e-12,
        "damped hw streaming sse",
    );
    // Damped sums: phi = 1 gives h; phi < 1 is increasing and concave.
    assert_eq!(damped_trend_sums(1.0, 4), vec![1.0, 2.0, 3.0, 4.0]);
    let sums = damped_trend_sums(0.9, 4);
    assert_close(
        sums[3],
        0.9 + 0.81 + 0.729 + 0.6561,
        1e-12,
        "damped sum h=4",
    );
    // On a perfect linear series the damped Holt option forecasts
    // strictly below the undamped extrapolation at long horizons
    // and carries the phi parameter (in bounds).
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let linear: Vec<f64> = (0..24).map(|i| 10.0 + 2.0 * i as f64).collect();
    let undamped = compute_holt_forecast_options(
        &timestamps,
        &linear,
        12,
        false,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    let damped = compute_holt_forecast_options(
        &timestamps,
        &linear,
        12,
        true,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(undamped.parameters.len(), 2);
    assert_eq!(damped.parameters.len(), 3);
    assert!((0.8..=0.995).contains(&damped.parameters[2]));
    assert!(damped.forecasts[11] < undamped.forecasts[11]);
    assert!(damped.forecasts[11] > linear[23]);
}

#[test]
fn ar_options_selects_order_matching_autoreg_search() {
    // AR(2) plus seeded noise (numpy default_rng(7) construction):
    // statsmodels AutoReg AIC and BIC both select order 2 over
    // 1..=8 (interior minimum: AIC 51.58 at p=2 vs 52.47 at p=5;
    // BIC 59.82 at p=2 vs 63.28 at p=3) — the exact-selection claim
    // the harness recomputes.
    let values = [
        1.0,
        2.0,
        6.04034485785511,
        8.37200466499567,
        9.1684487369645,
        8.92825432762765,
        8.9817232861372,
        9.59122881661094,
        9.27154674267283,
        8.84408555579027,
        9.06891002345906,
        9.2799704307378,
        9.27091749525085,
        8.79746242110787,
        8.82879359197748,
        9.25891118689059,
        8.73635361391501,
        8.61767342860177,
        8.08779390062215,
        7.99122227737107,
        7.83521310388752,
        8.39280715094862,
        8.40918313711467,
        8.8967321517718,
        9.18811715661128,
        9.13272659383296,
        8.08917544220205,
        8.16376400274454,
        8.67294056321023,
        9.07544098796235,
        8.57251924456893,
        8.54080191379409,
        8.44402389729098,
        8.45208135388492,
        9.22981042275113,
        9.0248330873218,
        8.99692187345927,
        9.39539298654431,
        9.09410444911888,
        8.97234408791347,
        9.0513004065595,
        9.11833697231531,
        8.62998844841376,
        8.79186376296161,
        9.5403368906663,
        8.86141201147462,
        9.16165726057429,
        9.24554868981198,
        8.92488161008193,
        9.73619657314132,
        9.88902108351233,
        9.00855005433121,
        8.86353625866235,
        9.18301370094892,
        9.13671267585835,
        9.3731095547417,
        9.25039159129483,
        9.39889574955469,
        9.84203816352703,
        9.26943787667799,
    ];
    let timestamps: Vec<i64> = (0..60).map(|i| i * 1_000).collect();
    let aic = compute_ar_forecast_options(
        &timestamps,
        &values,
        1,
        3,
        "AIC",
        8,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(aic.selected, Some(2.0));
    assert_eq!(aic.into_flat().len(), 3 + 4);
    let bic = compute_ar_forecast_options(
        &timestamps,
        &values,
        1,
        3,
        "BIC",
        8,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(bic.selected, Some(2.0));
    // Explicit-order path (no criterion) returns the caller's order
    // and ignores max_order (even 0).
    let explicit = compute_ar_forecast_options(
        &timestamps,
        &values,
        3,
        3,
        "",
        0,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(explicit.selected, Some(3.0));
    let explicit_legacy = compute_ar_forecast(&timestamps, &values, 3, 3).unwrap();
    assert_eq!(explicit.forecasts, explicit_legacy.forecasts);
}

#[test]
fn ar_selection_is_invariant_to_internal_scaling() {
    // Regression (§10.12 review): the AR order search must score
    // the SSR on the common pre-scale scale. Scoring the scaled
    // SSR directly lets the divisor shift each candidate's
    // criterion by `nobs * ln(divisor^2)` with `nobs` varying by
    // order, so scaling alone could change the selected order.
    // On this deterministic LCG-driven AR(2) series (80 points,
    // seed 418923, coefficients 0.3/0.4, noise x2) the unscaled
    // AIC and BIC searches both select order 7 (recomputed with
    // statsmodels `AutoReg`: AIC margin 1.43, BIC margin 1.74),
    // while scoring the minmax-scaled SSR directly would select
    // order 2 under both criteria. The pre-scale scoring must
    // select 7 at every scale, and the search's forecasts must be
    // exactly the explicit order-7 fit's (the winner's search fit
    // is retained, never refit).
    let mut state = 418_923_u64;
    let mut values = vec![10.0, 11.0];
    while values.len() < 80 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(
            clippy::cast_precision_loss,
            reason = "state >> 33 is below 2^31, so its f64 conversion is exact"
        )]
        let noise = ((state >> 33) as f64 / 2_147_483_648.0) - 1.0;
        let previous = values[values.len() - 1];
        let previous_two = values[values.len() - 2];
        values.push(10.0 + 0.3 * (previous - 10.0) + 0.4 * (previous_two - 10.0) + 2.0 * noise);
    }
    let timestamps: Vec<i64> = (0..80).map(|i| i * 1_000).collect();
    let search = |criterion: &str, scale: &str| {
        compute_ar_forecast_options(
            &timestamps,
            &values,
            1,
            3,
            criterion,
            8,
            "",
            f64::NAN,
            scale,
            false,
            false,
            0,
        )
        .unwrap()
    };
    for criterion in ["AIC", "BIC"] {
        let unscaled = search(criterion, "");
        assert_eq!(unscaled.selected, Some(7.0), "{criterion} unscaled");
        for scale in ["standard", "minmax"] {
            let scaled = search(criterion, scale);
            assert_eq!(
                scaled.selected, unscaled.selected,
                "{criterion} with {scale} scaling must keep the pre-scale selection"
            );
            // Affine invariance: the scaled search inverted to the
            // raw scale forecasts the unscaled search's path.
            for (scaled_forecast, raw_forecast) in
                scaled.forecasts.iter().zip(unscaled.forecasts.iter())
            {
                assert!(
                    (scaled_forecast - raw_forecast).abs() <= 1e-6 * raw_forecast.abs().max(1.0),
                    "{criterion}/{scale}: scaled forecast {scaled_forecast} != raw {raw_forecast}"
                );
            }
        }
    }
    // Retained winner: the minmax search's forecasts and fitted
    // values are exactly the explicit order-7 minmax fit's.
    let searched = search("AIC", "minmax");
    let explicit = compute_ar_forecast_options(
        &timestamps,
        &values,
        7,
        3,
        "",
        0,
        "",
        f64::NAN,
        "minmax",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(searched.selected, explicit.selected);
    assert_eq!(searched.forecasts, explicit.forecasts);
    assert_eq!(searched.fitted, explicit.fitted);
}

#[test]
fn period_options_select_the_true_period() {
    // Period-4 pattern with a linear trend (24 observations):
    // Holt-Winters AIC over [2, 4, 8] and seasonal-naive BIC over
    // [2, 4, 8] both select 4.
    let pattern = [10.0, 14.0, 12.0, 9.0];
    let values: Vec<f64> = (0..24).map(|i| pattern[i % 4] + 0.5 * i as f64).collect();
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let hw = compute_holt_winters_forecast_options(
        &timestamps,
        &values,
        4,
        4,
        "additive",
        false,
        "AIC",
        &[2, 4, 8],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(hw.selected, Some(4.0));
    assert_eq!(hw.into_flat().len(), 4 + 4);
    let naive = compute_seasonal_naive_forecast_options(
        &timestamps,
        &values,
        4,
        4,
        "BIC",
        &[2, 4, 8],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(naive.selected, Some(4.0));
    // A single candidate is its own selection.
    let single = compute_seasonal_naive_forecast_options(
        &timestamps,
        &values,
        4,
        2,
        "AIC",
        &[4],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(single.selected, Some(4.0));
}

#[test]
fn transform_and_preprocessing_options_roundtrip_to_raw_scale() {
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    // Pure exponential: log SES forecasts stay positive and grow.
    let exponential: Vec<f64> = (0..12).map(|i| (0.2 * i as f64).exp()).collect();
    let logged = compute_simple_exponential_smoothing_forecast_options(
        &timestamps,
        &exponential,
        3,
        "log",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert!(logged.forecasts.iter().all(|&value| value > 1.0));
    assert!(logged.forecasts[0] > exponential[11] * 0.9);
    // Box-Cox with caller lambda = 0.5 (sqrt-family) also inverts.
    let sqrted = compute_simple_exponential_smoothing_forecast_options(
        &timestamps,
        &exponential,
        3,
        "boxcox",
        0.5,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert!(sqrted
        .forecasts
        .iter()
        .all(|&value| value.is_finite() && value > 0.0));
    // Detrending a perfect line: SES on the residuals (~0) plus the
    // extrapolated trend reproduces the line exactly.
    let linear: Vec<f64> = (0..12).map(|i| 3.0 + 2.0 * i as f64).collect();
    let detrended = compute_simple_exponential_smoothing_forecast_options(
        &timestamps,
        &linear,
        3,
        "",
        f64::NAN,
        "",
        true,
        false,
        0,
    )
    .unwrap();
    assert_close_slice(
        &detrended.forecasts,
        &[27.0, 29.0, 31.0],
        1e-9,
        "detrended SES",
    );
    // Scaling (standardised) Holt on the same line: inverse scaling
    // restores the raw-scale extrapolation.
    let scaled = compute_holt_forecast_options(
        &timestamps,
        &linear,
        3,
        false,
        "",
        f64::NAN,
        "standard",
        false,
        false,
        0,
    )
    .unwrap();
    assert_close_slice(&scaled.forecasts, &[27.0, 29.0, 31.0], 1e-6, "scaled Holt");
    // Deseasonalising a pure period-4 pattern leaves a constant:
    // SES + re-seasonalisation repeats the pattern.
    let repeating: Vec<f64> = (0..12).map(|i| [5.0, 9.0, 7.0, 3.0][i % 4]).collect();
    let deseasonalised = compute_simple_exponential_smoothing_forecast_options(
        &timestamps,
        &repeating,
        4,
        "",
        f64::NAN,
        "",
        false,
        true,
        4,
    )
    .unwrap();
    assert_close_slice(
        &deseasonalised.forecasts,
        &[5.0, 9.0, 7.0, 3.0],
        1e-9,
        "deseasonalised SES",
    );
}

#[test]
fn forecast_options_reject_invalid_option_combinations() {
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=12).map(f64::from).collect();
    // Unknown criterion / transform / scale spellings.
    assert_eq!(
        compute_ar_forecast_options(
            &timestamps,
            &values,
            1,
            2,
            "aic",
            4,
            "",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::UnknownForecastCriterion("aic".to_owned()))
    );
    assert_eq!(
        compute_holt_forecast_options(
            &timestamps,
            &values,
            2,
            false,
            "sqrt",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::UnknownForecastTransform("sqrt".to_owned()))
    );
    assert_eq!(
        compute_holt_forecast_options(
            &timestamps,
            &values,
            2,
            false,
            "",
            f64::NAN,
            "robust",
            false,
            false,
            0
        ),
        Err(SeriesError::UnknownForecastScale("robust".to_owned()))
    );
    // Infinite Box-Cox lambda.
    assert_eq!(
        compute_simple_exponential_smoothing_forecast_options(
            &timestamps,
            &values,
            2,
            "boxcox",
            f64::INFINITY,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::InvalidBoxCoxLambda {
            lambda: f64::INFINITY
        })
    );
    // Non-positive value under a transform (index reported).
    let mut with_zero = values.clone();
    with_zero[2] = 0.0;
    assert_eq!(
        compute_simple_exponential_smoothing_forecast_options(
            &timestamps,
            &with_zero,
            2,
            "log",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::NonPositiveTransformValue { index: 2 })
    );
    // Empty and duplicate period candidates under a criterion.
    assert_eq!(
        compute_holt_winters_forecast_options(
            &timestamps,
            &values,
            4,
            2,
            "additive",
            false,
            "AIC",
            &[],
            "",
            f64::NAN,
            "",
            false,
            false
        ),
        Err(SeriesError::EmptyCandidateSelection)
    );
    assert_eq!(
        compute_holt_winters_forecast_options(
            &timestamps,
            &values,
            4,
            2,
            "additive",
            false,
            "AIC",
            &[4, 4],
            "",
            f64::NAN,
            "",
            false,
            false
        ),
        Err(SeriesError::DuplicatePeriodCandidate { period: 4 })
    );
    // Out-of-domain HW candidate (fewer than two cycles).
    assert_eq!(
        compute_holt_winters_forecast_options(
            &timestamps,
            &values,
            4,
            2,
            "additive",
            false,
            "BIC",
            &[8],
            "",
            f64::NAN,
            "",
            false,
            false
        ),
        Err(SeriesError::InvalidPeriod {
            period: 8,
            observations: 12
        })
    );
    // AR search with max_order 0; explicit order 0 without a search.
    assert_eq!(
        compute_ar_forecast_options(
            &timestamps,
            &values,
            1,
            2,
            "BIC",
            0,
            "",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::InvalidMaxOrder { max_order: 0 })
    );
    assert_eq!(
        compute_ar_forecast_options(
            &timestamps,
            &values,
            0,
            2,
            "",
            4,
            "",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::InvalidOrder { order: 0 })
    );
    // Deseasonalising without a usable period (SES path).
    assert_eq!(
        compute_simple_exponential_smoothing_forecast_options(
            &timestamps,
            &values,
            2,
            "",
            f64::NAN,
            "",
            false,
            true,
            0
        ),
        Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: 12
        })
    );
    // Standard scaling of a constant (post-detrend) series.
    assert_eq!(
        compute_holt_forecast_options(
            &timestamps,
            &[7.0; 12],
            2,
            false,
            "",
            f64::NAN,
            "standard",
            false,
            false,
            0
        ),
        Err(SeriesError::ZeroVariance)
    );
    // Estimated Box-Cox on a constant series is unidentified.
    assert_eq!(
        compute_simple_exponential_smoothing_forecast_options(
            &timestamps,
            &[7.0; 12],
            2,
            "boxcox",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::ZeroVariance)
    );
}

#[test]
fn ar_options_explicit_boxcox_estimation_is_budgeted() {
    // Regression: the explicit-order AR path must charge the
    // Box-Cox lambda estimate (301 visits per observation) in the
    // same `MAX_QR_WORK` sum as the QR-plus-prediction work, not
    // only on the AIC/BIC search path. The series is sized so the
    // fit alone is far under the budget while fit + estimate is
    // over it, and every value is positive/non-constant so an
    // unbudgeted estimate would otherwise succeed.
    let n = 131_000_usize;
    let timestamps: Vec<i64> = (0..131_000).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..131_000_i64).map(|i| 10.0 + (i % 7) as f64).collect();
    let observations = (n - 1) as u128;
    // p = 1, parameters = 2, horizon = 1.
    let qr_and_predict = observations * 2 * 2 + (observations + 1);
    let work = qr_and_predict + 301 * n as u128;
    assert!(qr_and_predict <= MAX_QR_WORK as u128);
    assert!(work > MAX_QR_WORK as u128);
    assert_eq!(
        compute_ar_forecast_options(
            &timestamps,
            &values,
            1,
            1,
            "",
            0,
            "boxcox",
            f64::NAN,
            "",
            false,
            false,
            0
        ),
        Err(SeriesError::TooMuchWork {
            operation: "ar_forecast_options_series",
            work,
            limit: MAX_QR_WORK,
        })
    );
}

#[test]
fn seasonal_naive_options_period_search_is_budgeted() {
    // The period search is charged `candidates * n` pipeline/fit
    // visits plus `horizon` winner-forecast visits (plus any
    // Box-Cox estimate visits) against
    // `MAX_FORECAST_FIT_SAMPLE_VISITS` before the per-candidate
    // loop runs: 1001 candidates over 40,001 observations is over
    // budget even though each single seasonal-naive fit is linear.
    let n = 40_001_usize;
    let timestamps: Vec<i64> = (0..40_001).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..40_001_i64).map(|i| 1.0 + (i % 5) as f64).collect();
    let candidates: Vec<u32> = (1..=1001).collect();
    let work = candidates.len() as u128 * n as u128 + 2;
    assert!(work > MAX_FORECAST_FIT_SAMPLE_VISITS as u128);
    assert_eq!(
        compute_seasonal_naive_forecast_options(
            &timestamps,
            &values,
            2,
            2,
            "AIC",
            &candidates,
            "",
            f64::NAN,
            "",
            false,
            false,
        ),
        Err(SeriesError::TooMuchWork {
            operation: "seasonal_naive_forecast_options_series",
            work,
            limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
        })
    );
}

#[test]
fn seasonal_naive_period_search_defers_horizon_forecasts_to_winner() {
    // Regression for the unbounded period-search budget: with 999
    // candidates over 1,000 observations and a 1,000,000-step
    // horizon, generating forecasts per candidate (the former
    // behaviour) pushes ~1e9 values and takes seconds, while the
    // charged work is only ~1e6 visits. Forecasts are now
    // generated once, for the winner, after the search: this call
    // completes from the charged `candidates * n + horizon`
    // budget (999,000 + 1,000,000 <= 40,000,000).
    let n = 1_000_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
    let candidates: Vec<u32> = (1..=999).collect();
    let work = candidates.len() as u128 * n as u128 + 1_000_000;
    assert!(work <= MAX_FORECAST_FIT_SAMPLE_VISITS as u128);
    let result = compute_seasonal_naive_forecast_options(
        &timestamps,
        &values,
        5,
        1_000_000,
        "AIC",
        &candidates,
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    // The common scoring window is the single observation t=999;
    // the first candidate with a perfect lag fit there is period
    // 5 (999 - 5 == 4 mod 5), so the first `-inf` score wins.
    assert_eq!(result.selected, Some(5.0));
    assert_eq!(result.forecasts.len(), 1_000_000);
    assert_eq!(result.forecasts[0], 1.0);
    assert_eq!(result.forecasts[4], 5.0);
    assert_eq!(result.forecasts[5], 1.0);
    assert_eq!(result.forecasts[999_999], 5.0);
    assert_eq!((result.mae, result.rmse, result.mape), (0.0, 0.0, 0.0));
}

#[test]
fn holt_winters_period_search_budget_charges_winner_horizon() {
    // The Holt-Winters search budget is
    // `candidates * starts * evaluations * n` plus one `horizon`
    // term for the winner's deferred forecasts: 4 candidates over
    // 820 observations fit alone is 39,360,000 visits (inside the
    // cap), but with a 1,000,000-step horizon the charged total
    // 40,360,000 is over budget and must be rejected before any
    // candidate fit runs.
    let n = 820_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| 10.0 + (i % 4) as f64).collect();
    let work = 4_u128 * 6 * 2_000 * n as u128 + 1_000_000;
    assert!(4_u128 * 6 * 2_000 * n as u128 <= MAX_FORECAST_FIT_SAMPLE_VISITS as u128);
    assert!(work > MAX_FORECAST_FIT_SAMPLE_VISITS as u128);
    assert_eq!(
        compute_holt_winters_forecast_options(
            &timestamps,
            &values,
            4,
            1_000_000,
            "additive",
            false,
            "AIC",
            &[2, 4, 6, 8],
            "",
            f64::NAN,
            "",
            false,
            false,
        ),
        Err(SeriesError::TooMuchWork {
            operation: "holt_winters_forecast_options_series",
            work,
            limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
        })
    );
}

#[test]
fn seasonal_naive_options_deseasonalise_domain_is_enforced() {
    // The §10.12 pipeline deseasonalising domain (period at
    // least 2 with at least two full cycles) applies to the
    // seasonal-naive model period when `deseasonalise` is on, on
    // top of the model domain (`1 <= period < n`, reported
    // first). With deseasonalising off, period 1 and
    // single-cycle periods remain valid seasonal-naive periods.
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=12).map(f64::from).collect();
    let naive = |period: u32, criterion: &str, candidates: &[u32], deseasonalise: bool| {
        compute_seasonal_naive_forecast_options(
            &timestamps,
            &values,
            period,
            2,
            criterion,
            candidates,
            "",
            f64::NAN,
            "",
            false,
            deseasonalise,
        )
    };
    // Explicit period 1: valid model period, invalid
    // deseasonalising period.
    assert_eq!(naive(1, "", &[], false).unwrap().selected, Some(1.0));
    assert_eq!(
        naive(1, "", &[], true),
        Err(SeriesError::InvalidPeriod {
            period: 1,
            observations: 12
        })
    );
    // Explicit period 8 in 12 observations holds fewer than two
    // cycles: same deseasonalising-domain error.
    assert_eq!(
        naive(8, "", &[], true),
        Err(SeriesError::InvalidPeriod {
            period: 8,
            observations: 12
        })
    );
    assert_eq!(naive(8, "", &[], false).unwrap().selected, Some(8.0));
    // Model-domain errors precede the deseasonalising domain.
    assert_eq!(
        naive(0, "", &[], true),
        Err(SeriesError::InvalidForecastPeriod {
            period: 0,
            observations: 12
        })
    );
    assert_eq!(
        naive(12, "", &[], true),
        Err(SeriesError::InvalidForecastPeriod {
            period: 12,
            observations: 12
        })
    );
    // Search candidates are checked in caller order against the
    // deseasonalising domain after the model domain.
    assert_eq!(
        naive(4, "BIC", &[2, 8], true),
        Err(SeriesError::InvalidPeriod {
            period: 8,
            observations: 12
        })
    );
    assert_eq!(
        naive(4, "BIC", &[1, 2], true),
        Err(SeriesError::InvalidPeriod {
            period: 1,
            observations: 12
        })
    );
    // A model-invalid candidate anywhere in the list reports the
    // model domain before any deseasonalising-domain error.
    assert_eq!(
        naive(4, "BIC", &[8, 12], true),
        Err(SeriesError::InvalidForecastPeriod {
            period: 12,
            observations: 12
        })
    );
    // Valid deseasonalising periods still run on both paths.
    assert_eq!(naive(4, "", &[], true).unwrap().selected, Some(4.0));
    let searched = naive(4, "BIC", &[2, 4], true).unwrap();
    assert!(matches!(searched.selected, Some(2.0) | Some(4.0)));
    assert!(naive(4, "BIC", &[2, 8], false).is_ok());
}

#[test]
fn period_search_with_scale_and_deseasonalise_scores_on_common_scale() {
    // With deseasonalise + scale both on, the scaler is fit on
    // each candidate's deseasonalised series, so the minmax
    // divisor differs per candidate (here ~28.4 for period 4 vs
    // ~6.2 for period 12; recomputed independently from the
    // documented pipeline). Raw scaled SSEs are therefore
    // incomparable: on the scaled scale period 4 would win
    // (naive BIC ~-112 vs ~-45; statsmodels HW fitted SSEs scaled
    // likewise), while on the common pre-scale scale period 12
    // wins by a wide margin (naive BIC ~173 vs ~290; HW BIC
    // ~176 vs ~308). Both searches must select 12.
    let pattern12 = [
        4.0, 9.0, 10.0, 0.0, 18.0, 7.0, -2.0, -3.0, -4.0, 10.0, 1.0, -1.0,
    ];
    let values: Vec<f64> = (0..72)
        .map(|i| {
            40.0 + pattern12[i % 12] + (((i * 7) % 5) as f64 - 2.0) * 1.3946 + 0.0253 * i as f64
        })
        .collect();
    let timestamps: Vec<i64> = (0..72).map(|i| i * 1_000).collect();
    let naive = compute_seasonal_naive_forecast_options(
        &timestamps,
        &values,
        4,
        3,
        "BIC",
        &[4, 12],
        "",
        f64::NAN,
        "minmax",
        false,
        true,
    )
    .unwrap();
    assert_eq!(naive.selected, Some(12.0));
    assert_eq!(naive.forecasts.len(), 3);
    assert!(naive.forecasts.iter().all(|value| value.is_finite()));
    let hw = compute_holt_winters_forecast_options(
        &timestamps,
        &values,
        4,
        3,
        "additive",
        false,
        "BIC",
        &[4, 12],
        "",
        f64::NAN,
        "minmax",
        false,
        true,
    )
    .unwrap();
    assert_eq!(hw.selected, Some(12.0));
    assert_eq!(hw.forecasts.len(), 3);
    assert!(hw.forecasts.iter().all(|value| value.is_finite()));
}

#[test]
fn holt_winters_period_search_defers_horizon_forecasts_to_winner() {
    // A period search's forecasts are exactly the explicit-period
    // fit's forecasts for the winning candidate (generated once
    // from the winner's retained final state, never per
    // candidate): searching [2, 4, 8] at horizon 1,000 selects
    // the true period 4 with forecasts identical to the
    // explicit period-4 call.
    let pattern = [10.0, 14.0, 12.0, 9.0];
    let values: Vec<f64> = (0..24).map(|i| pattern[i % 4] + 0.5 * i as f64).collect();
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let searched = compute_holt_winters_forecast_options(
        &timestamps,
        &values,
        4,
        1_000,
        "additive",
        false,
        "AIC",
        &[2, 4, 8],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(searched.selected, Some(4.0));
    assert_eq!(searched.forecasts.len(), 1_000);
    let explicit = compute_holt_winters_forecast_options(
        &timestamps,
        &values,
        4,
        1_000,
        "additive",
        false,
        "",
        &[],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(searched.selected, explicit.selected);
    assert_eq!(searched.forecasts, explicit.forecasts);
    assert_eq!(searched.fitted, explicit.fitted);
    assert_eq!(
        (searched.mae, searched.rmse, searched.mape),
        (explicit.mae, explicit.rmse, explicit.mape)
    );
    // The damped multiplicative forecast arm (split out with the
    // deferred-forecast helper) runs and stays positive here.
    let damped_mul = compute_holt_winters_forecast_options(
        &timestamps,
        &values,
        4,
        3,
        "multiplicative",
        true,
        "",
        &[],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert!(damped_mul
        .forecasts
        .iter()
        .all(|value| value.is_finite() && *value > 0.0));
}

#[test]
fn period_candidate_duplicate_check_is_linear_and_reports_first_repeat() {
    // First repeat in caller order wins (4 repeats at index 2,
    // before 2 repeats at index 3, and vice versa).
    assert_eq!(
        validate_period_candidates(&[4, 2, 4, 2], 24, false),
        Err(SeriesError::DuplicatePeriodCandidate { period: 4 })
    );
    assert_eq!(
        validate_period_candidates(&[2, 4, 2, 4], 24, false),
        Err(SeriesError::DuplicatePeriodCandidate { period: 2 })
    );
    // The whole-list duplicate scan precedes the per-candidate
    // domain checks, exactly as the former quadratic scan did:
    // period 8 holds fewer than two cycles in 12 observations, yet
    // the repeat is the reported error.
    assert_eq!(
        validate_period_candidates(&[8, 2, 8], 12, false),
        Err(SeriesError::DuplicatePeriodCandidate { period: 8 })
    );
    assert_eq!(
        validate_period_candidates(&[2, 4], 24, false),
        Ok(vec![2_usize, 4])
    );
    // A long list whose only repeat sits at the very end: a
    // quadratic scan needs ~5e9 comparisons here (it ran before
    // any budget check, so it could freeze the synchronous WASM
    // call); the hashed scan reports the repeat linearly.
    let mut candidates: Vec<u32> = (0..100_000).collect();
    candidates.push(42_424);
    assert_eq!(
        validate_period_candidates(&candidates, 24, true),
        Err(SeriesError::DuplicatePeriodCandidate { period: 42_424 })
    );
}

#[test]
fn forecast_options_validation_order_hw_ar_precedence() {
    // Pin the documented §10.12 order with multiply-invalid calls:
    // series, horizon, criterion, model (HW) / explicit-order
    // domain (AR no-search), transform+`lambda`, scale,
    // candidate/`max_order` domains, deseasonalising period,
    // budgets, positivity. Each call below carries two faults and
    // asserts the earlier stage's error wins.
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=12).map(f64::from).collect();
    let hw = |period: u32,
              horizon: u32,
              model: &str,
              criterion: &str,
              candidates: &[u32],
              transform: &str,
              lambda: f64,
              scale: &str| {
        compute_holt_winters_forecast_options(
            &timestamps,
            &values,
            period,
            horizon,
            model,
            false,
            criterion,
            candidates,
            transform,
            lambda,
            scale,
            false,
            false,
        )
    };
    let ar = |order: u32,
              horizon: u32,
              criterion: &str,
              max_order: u32,
              transform: &str,
              scale: &str,
              deseasonalise: bool,
              seasonal_period: u32| {
        compute_ar_forecast_options(
            &timestamps,
            &values,
            order,
            horizon,
            criterion,
            max_order,
            transform,
            f64::NAN,
            scale,
            false,
            deseasonalise,
            seasonal_period,
        )
    };
    // Horizon beats criterion and model (HW) / criterion (AR).
    assert_eq!(
        hw(
            4,
            0,
            "bogus-model",
            "bogus-criterion",
            &[],
            "",
            f64::NAN,
            ""
        ),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        ar(0, 0, "bogus-criterion", 0, "", "", false, 0),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    // Criterion beats the model string (HW) and the explicit
    // order (AR no-search).
    assert_eq!(
        hw(
            4,
            2,
            "bogus-model",
            "bogus-criterion",
            &[],
            "",
            f64::NAN,
            ""
        ),
        Err(SeriesError::UnknownForecastCriterion(
            "bogus-criterion".to_owned()
        ))
    );
    assert_eq!(
        ar(0, 2, "bogus-criterion", 4, "", "", false, 0),
        Err(SeriesError::UnknownForecastCriterion(
            "bogus-criterion".to_owned()
        ))
    );
    // Model beats transform (HW).
    assert_eq!(
        hw(
            4,
            2,
            "bogus-model",
            "AIC",
            &[4],
            "bogus-transform",
            f64::NAN,
            ""
        ),
        Err(SeriesError::UnknownSeasonalModel("bogus-model".to_owned()))
    );
    // Explicit AR order domain (zero order, then insufficient
    // observations) beats transform on the no-search path.
    assert_eq!(
        ar(0, 2, "", 4, "bogus-transform", "", false, 0),
        Err(SeriesError::InvalidOrder { order: 0 })
    );
    assert_eq!(
        ar(11, 2, "", 4, "bogus-transform", "", false, 0),
        Err(SeriesError::InsufficientObservations {
            observations: 1,
            parameters: 12,
        })
    );
    // Transform (string, then infinite `lambda`) beats scale.
    assert_eq!(
        hw(
            4,
            2,
            "additive",
            "",
            &[2],
            "bogus-transform",
            f64::NAN,
            "bogus-scale"
        ),
        Err(SeriesError::UnknownForecastTransform(
            "bogus-transform".to_owned()
        ))
    );
    assert_eq!(
        hw(
            4,
            2,
            "additive",
            "",
            &[2],
            "boxcox",
            f64::INFINITY,
            "bogus-scale"
        ),
        Err(SeriesError::InvalidBoxCoxLambda {
            lambda: f64::INFINITY
        })
    );
    assert_eq!(
        ar(1, 2, "AIC", 4, "bogus-transform", "bogus-scale", false, 0),
        Err(SeriesError::UnknownForecastTransform(
            "bogus-transform".to_owned()
        ))
    );
    // Scale beats the candidate domain (empty HW search list) and
    // the deseasonalising period (AR).
    assert_eq!(
        hw(4, 2, "additive", "AIC", &[], "", f64::NAN, "bogus-scale"),
        Err(SeriesError::UnknownForecastScale("bogus-scale".to_owned()))
    );
    assert_eq!(
        ar(1, 2, "", 4, "", "bogus-scale", true, 0),
        Err(SeriesError::UnknownForecastScale("bogus-scale".to_owned()))
    );
    // Transform beats the candidate/`max_order` domains: the
    // explicit HW period on the no-search path, and `max_order`
    // on the AR search path.
    assert_eq!(
        hw(99, 2, "additive", "", &[2], "bogus-transform", f64::NAN, ""),
        Err(SeriesError::UnknownForecastTransform(
            "bogus-transform".to_owned()
        ))
    );
    assert_eq!(
        ar(1, 2, "AIC", 0, "bogus-transform", "", false, 0),
        Err(SeriesError::UnknownForecastTransform(
            "bogus-transform".to_owned()
        ))
    );
    // Scale beats `max_order` (AR search).
    assert_eq!(
        ar(1, 2, "AIC", 0, "", "bogus-scale", false, 0),
        Err(SeriesError::UnknownForecastScale("bogus-scale".to_owned()))
    );
    // Transform beats the deseasonalising period (AR), and
    // `max_order` beats it too (AR search).
    assert_eq!(
        ar(1, 2, "", 4, "bogus-transform", "", true, 0),
        Err(SeriesError::UnknownForecastTransform(
            "bogus-transform".to_owned()
        ))
    );
    assert_eq!(
        ar(1, 2, "AIC", 0, "", "", true, 0),
        Err(SeriesError::InvalidMaxOrder { max_order: 0 })
    );
    // The deseasonalising domain itself, on both AR paths, once
    // every earlier stage passes.
    assert_eq!(
        ar(1, 2, "", 4, "", "", true, 0),
        Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: 12,
        })
    );
    assert_eq!(
        ar(1, 2, "AIC", 4, "", "", true, 0),
        Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: 12,
        })
    );
}

#[test]
fn mt19937_matches_numpy_random_state42_gauss() {
    // numpy.random.RandomState(42).standard_normal(...) literals:
    // the jitter sequence scikit-learn draws for MI at seed 42.
    let mut rng = Mt19937::new(42);
    let actual: Vec<f64> = (0..6).map(|_| rng.next_standard_normal()).collect();
    assert_close_slice(
        &actual,
        &[
            0.496_714_153_011_232_7,
            -0.138_264_301_171_184_66,
            0.647_688_538_100_692_5,
            1.523_029_856_408_025_4,
            -0.234_153_374_723_335_97,
            -0.234_136_956_949_180_55,
        ],
        1e-15,
        "MT19937 gauss",
    );
}

#[test]
fn feature_selection_matches_scipy_and_sklearn_scores() {
    assert_eq!(
        parse_selection_method(" pearson "),
        Ok(SelectionMethod::Pearson)
    );
    // Row-major 6 rows x 3 features; target 1..6. Expected values
    // are scipy.stats.pearsonr/spearmanr, sklearn f_regression,
    // and sklearn mutual_info_regression(random_state=42) on
    // exactly this matrix (MI column 1 differs from the
    // no-jitter estimator, pinning the jitter replication).
    let features = [
        1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9, 4.0,
    ];
    let target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let pearson = compute_feature_selection(&features, &target, 3, "pearson").unwrap();
    assert_close_slice(
        &pearson.scores,
        &[
            0.996_902_831_533_563_5,
            -0.997_354_935_093_488_4,
            0.257_142_857_142_857_1,
        ],
        1e-12,
        "pearson scores",
    );
    assert_eq!(pearson.ranking, vec![1, 0, 2]);
    let spearman = compute_feature_selection(&features, &target, 3, "spearman").unwrap();
    assert_close_slice(
        &spearman.scores,
        &[1.0, -1.0, 0.257_142_857_142_857_2],
        1e-12,
        "spearman scores",
    );
    // |rho| ties at 1.0: the lower index ranks first.
    assert_eq!(spearman.ranking, vec![0, 1, 2]);
    let f_scores = compute_feature_selection(&features, &target, 3, "f_regression").unwrap();
    assert_close_slice(
        &f_scores.scores,
        &[
            642.752_669_039_326_2,
            753.126_436_781_599_2,
            0.283_216_783_216_783_2,
        ],
        1e-12,
        "f_regression scores",
    );
    assert_eq!(f_scores.ranking, vec![1, 0, 2]);
    let mi = compute_feature_selection(&features, &target, 3, "mutual_info").unwrap();
    assert_close_slice(
        &mi.scores,
        &[0.408_333_333_333_333_44, 0.45, 0.0],
        1e-12,
        "mutual_info scores",
    );
    assert_eq!(mi.ranking, vec![1, 0, 2]);
    // Spearman with tied values uses average ranks (scipy).
    let tied =
        compute_feature_selection(&[1.0, 1.0, 2.0, 3.0, 3.0], &target[..5], 1, "spearman").unwrap();
    assert_close_slice(
        &tied.scores,
        &[0.948_683_298_050_513_7],
        1e-12,
        "spearman ties",
    );
}

#[test]
fn feature_selection_discrete_mutual_info_matches_sklearn() {
    // 8 rows x 3 columns, integer-coded discrete values in columns 0/2.
    // Expected values are scikit-learn's: column 0/2 repeat a pattern,
    // so the Ross continuous-discrete estimator has repeated labels.
    let features = [
        0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 2.0, 2.0, 2.0,
        2.0, 1.0, 2.0, 1.0, 2.0, 1.0,
    ];
    let continuous_target = [1.0, 4.0, 2.0, 8.0, 3.0, 7.0, 5.0, 9.0];
    let discrete_target = [0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 1.0];
    let run = |mode: &str| {
        compute_feature_selection_options(
            &features,
            &continuous_target,
            3,
            "mutual_info",
            None,
            None,
            None,
            Some(mode),
        )
        .unwrap()
    };
    let continuous = run("continuous");
    assert_eq!(continuous.support, None);
    // mutual_info_regression(discrete_features=True, random_state=42).
    let discrete_features = run("discrete_features");
    assert_close_slice(
        &discrete_features.scores,
        &[
            0.341_666_666_666_666_34,
            0.103_273_809_523_809_71,
            0.341_666_666_666_666_34,
        ],
        1e-12,
        "discrete-features MI",
    );
    // mutual_info_classif(discrete_features=True): the DD
    // contingency estimator (mutual_info_score).
    let both_discrete = compute_feature_selection_options(
        &features,
        &discrete_target,
        3,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete"),
    )
    .unwrap();
    assert_close_slice(
        &both_discrete.scores,
        &[
            0.670_215_921_788_226,
            0.042_474_759_198_849_24,
            0.670_215_921_788_226,
        ],
        1e-12,
        "discrete MI",
    );
    // mutual_info_classif(discrete_features=False): continuous columns
    // are scaled/jittered in column order, then the CD estimator runs
    // against the raw discrete target.
    let discrete_target_only = compute_feature_selection_options(
        &features,
        &discrete_target,
        3,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete_target"),
    )
    .unwrap();
    assert_close_slice(
        &discrete_target_only.scores,
        &[0.359_523_809_523_809_13, 0.0, 0.306_249_999_999_999_9],
        1e-12,
        "discrete-target MI",
    );
}

#[test]
fn feature_selection_discrete_mutual_info_on_discretised_air_passengers() {
    // Real AirPassengers values discretised into 20-unit bins, scored
    // against the next bin (classification) and the next raw value
    // (regression with discrete features). Expected values are
    // scikit-learn's mutual_info_classif(X, y,
    // discrete_features=True) and
    // mutual_info_regression(X, y, discrete_features=True,
    // random_state=42) on this exact lag matrix.
    let csv = include_str!("../verification/fixtures/air_passengers.csv");
    let values: Vec<f64> = csv
        .lines()
        .skip(1)
        .map(|line| {
            line.split(',')
                .nth(1)
                .expect("value column")
                .parse()
                .expect("numeric value")
        })
        .collect();
    let discrete: Vec<f64> = values.iter().map(|value| (value / 20.0).floor()).collect();
    let max_lag = 4_usize;
    let mut features = Vec::new();
    let mut target_discrete = Vec::new();
    let mut target_continuous = Vec::new();
    for t in max_lag..values.len() {
        for lag in 1..=max_lag {
            features.push(discrete[t - lag]);
        }
        target_discrete.push(discrete[t]);
        target_continuous.push(values[t]);
    }
    let n_features = u32::try_from(max_lag).unwrap();
    let both_discrete = compute_feature_selection_options(
        &features,
        &target_discrete,
        n_features,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete"),
    )
    .unwrap();
    assert_close_slice(
        &both_discrete.scores,
        &[
            1.758_446_888_823_743_2,
            1.548_791_619_129_562,
            1.558_900_893_399_969_3,
            1.462_099_825_011_789_1,
        ],
        1e-12,
        "discretised AirPassengers DD MI",
    );
    let discrete_features = compute_feature_selection_options(
        &features,
        &target_continuous,
        n_features,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete_features"),
    )
    .unwrap();
    assert_close_slice(
        &discrete_features.scores,
        &[
            1.247_223_096_015_234_8,
            0.932_383_625_560_545_8,
            0.820_516_183_765_865_7,
            0.830_395_221_518_861_7,
        ],
        1e-12,
        "discretised AirPassengers CD MI",
    );
}

#[test]
fn feature_selection_discrete_mutual_info_tiny_inputs_and_unique_labels() {
    // 6 rows exercise the pairwise-summation small-vector branch used
    // for the continuous-side scaling; expected is scikit-learn
    // mutual_info_regression(discrete_features=True, random_state=42).
    let features = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let target = [1.0, 2.0, 4.0, 8.0, 9.0, 20.0];
    let selection = compute_feature_selection_options(
        &features,
        &target,
        1,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete_features"),
    )
    .unwrap();
    assert_close_slice(
        &selection.scores,
        &[0.172_222_222_222_222_28],
        1e-12,
        "tiny CD MI",
    );
    // A discrete column whose labels are all unique has no repeated
    // label for the Ross estimator: explicit error instead of NaN.
    assert_eq!(
        compute_feature_selection_options(
            &[0.0, 1.0, 2.0, 3.0],
            &[1.0, 2.0, 4.0, 8.0],
            1,
            "mutual_info",
            None,
            None,
            None,
            Some("discrete_features"),
        ),
        Err(SeriesError::NoRepeatedLabel {
            rows: 4,
            distinct_labels: 4,
        })
    );
}

#[test]
fn feature_selection_discrete_mutual_info_clamps_near_equal_brute_distances() {
    // Two points one ulp apart inside a repeated-label group make the
    // brute-force Euclidean distance `-2xy + x^2 + y^2` round to a tiny
    // negative value. Clamping at zero (as scikit-learn's
    // `euclidean_distances` does) keeps the Ross radius finite instead
    // of NaN; expected is mutual_info_regression(X, y,
    // discrete_features=True, random_state=42).
    let selection = compute_feature_selection_options(
        &[0.0, 0.0, 1.0, 1.0],
        &[1.0, 1.000_000_000_158_743_5, 3.0, 4.0],
        1,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete_features"),
    )
    .unwrap();
    assert_close_slice(
        &selection.scores,
        &[0.333_333_333_333_333_15],
        1e-12,
        "near-equal brute-force distance",
    );
}

#[test]
fn feature_selection_discrete_target_multi_column_matches_sklearn_f_contiguous_reduction() {
    // scikit-learn scales `X[:, continuous_mask]`, a boolean column
    // index of a C-contiguous matrix, which yields an F-contiguous
    // view: every continuous column is unit-stride in memory, so
    // NumPy reduces each with its pairwise kernel. 24 rows x 2
    // integer-coded columns against a 3-class target; expected is
    // mutual_info_classif(X, y, discrete_features=False,
    // random_state=42). A sequential axis-0 reduction would give
    // [0.0, 0.03872807487421692] for the second column instead.
    #[rustfmt::skip]
    let features = [
        -2.0, -3.0,  0.0, -1.0, -3.0,  4.0,  3.0,  3.0, -2.0, -3.0,
        -2.0,  3.0,  3.0, -1.0, -1.0, -3.0,  4.0, -1.0, -3.0, -1.0,
         0.0,  0.0, -1.0,  4.0,  4.0, -4.0, -2.0,  3.0,  2.0, -1.0,
        -2.0,  2.0,  3.0,  4.0, -2.0, -4.0, -2.0, -4.0,  4.0,  0.0,
         2.0, -1.0,  2.0,  4.0, -4.0,  3.0, -1.0, -1.0,
    ];
    let target = [
        1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 2.0, 1.0, 2.0, 0.0, 2.0,
        1.0, 2.0, 2.0, 0.0, 2.0, 0.0,
    ];
    let selection = compute_feature_selection_options(
        &features,
        &target,
        2,
        "mutual_info",
        None,
        None,
        None,
        Some("discrete_target"),
    )
    .unwrap();
    assert_close_slice(
        &selection.scores,
        &[0.0, 0.085_768_418_789_561_32],
        1e-12,
        "multi-column discrete-target MI",
    );
}

#[test]
fn numpy_reduction_order_matches_numpy_pairwise() {
    // 137 deterministic values. scikit-learn scales
    // `X[:, continuous_mask]`, an F-contiguous view whose columns are
    // unit-stride in memory, so NumPy reduces each column with its
    // pairwise kernel (8 accumulators, 128-element blocks). Expected
    // value is numpy 2.5.5 `np.std(v)` (identical per column of the
    // F-contiguous masked matrix) == 245.4505459373019.
    #[allow(
        clippy::cast_precision_loss,
        reason = "loop index below 101 is exact in f64"
    )]
    let values: Vec<f64> = (0..137)
        .map(|i| {
            let scaled = (i * 37 % 101) as f64 / 7.0 - 3.0;
            scaled * 10.0_f64.powi(i % 5 - 2)
        })
        .collect();
    assert_eq!(
        numpy_standard_deviation(&values).unwrap(),
        245.4505459373019
    );
}

#[test]
fn feature_selection_export_appends_support_mask() {
    // Two perfectly correlated columns: scores [1, 1], ranking [0, 1]
    // (exact tie to the lower index), and k = 1 keeps only feature 0.
    let flat = feature_selection_series(
        &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0],
        &[1.0, 2.0, 3.0, 4.0],
        2,
        "pearson",
        Some(1),
        None,
        None,
        None,
    )
    .unwrap();
    assert_close_slice(
        &flat,
        &[1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        1e-12,
        "feature-selection support mask",
    );
}

#[test]
fn feature_selection_air_passengers_select_k_best_matches_sklearn() {
    // Full AirPassengers lag matrix (lags 1..=12 vs x_t): Pearson puts
    // lag 12 first, and the k/threshold support masks are exactly
    // scikit-learn SelectKBest(k=5).get_support() / the criterion cut.
    let csv = include_str!("../verification/fixtures/air_passengers.csv");
    let values: Vec<f64> = csv
        .lines()
        .skip(1)
        .map(|line| {
            line.split(',')
                .nth(1)
                .expect("value column")
                .parse()
                .expect("numeric value")
        })
        .collect();
    let max_lag = 12_usize;
    let mut matrix = Vec::new();
    for t in max_lag..values.len() {
        for lag in 1..=max_lag {
            matrix.push(values[t - lag]);
        }
    }
    let target = &values[max_lag..];
    let run = |k: Option<u32>, threshold: Option<f64>, mode: Option<&str>| {
        compute_feature_selection_options(
            &matrix,
            target,
            u32::try_from(max_lag).unwrap(),
            "pearson",
            k,
            threshold,
            mode,
            None,
        )
        .unwrap()
    };
    let full = run(None, None, None);
    assert_eq!(full.ranking[0], 11, "lag 12 ranks first under Pearson");
    assert!((full.scores[11] - 0.990_527_369_208_544_5).abs() < 1e-12);
    // SelectKBest(k=5).fit(lag_matrix, target).get_support().
    assert_eq!(
        run(Some(5), None, None).support.unwrap(),
        vec![true, true, false, false, false, false, false, false, false, true, true, true]
    );
    // |r| >= 0.9 keeps exactly the three scores above 0.9; at_most is
    // the inclusive complement (no score is exactly 0.9).
    assert_eq!(
        run(None, Some(0.9), Some("at_least")).support.unwrap(),
        vec![true, false, false, false, false, false, false, false, false, false, true, true]
    );
    assert_eq!(
        run(None, Some(0.9), Some("at_most")).support.unwrap(),
        vec![false, true, true, true, true, true, true, true, true, true, false, false]
    );
}

#[test]
fn feature_selection_k_and_threshold_build_the_ranking_consistent_support_mask() {
    // AirPassengers lag matrix 1..=12 vs x_t: Pearson puts lag 12 first
    // (index 11), then lag 1, lag 11, ... Exactly the ranking prefix /
    // threshold filter documented by the contract.
    let values: Vec<f64> = [
        112.0, 118.0, 132.0, 129.0, 121.0, 135.0, 148.0, 148.0, 136.0, 119.0, 104.0, 118.0, 115.0,
        126.0, 141.0, 135.0, 125.0, 149.0, 170.0, 170.0, 158.0, 133.0, 114.0, 140.0,
    ]
    .to_vec();
    let max_lag = 6_usize;
    let mut matrix = Vec::new();
    for t in max_lag..values.len() {
        for lag in 1..=max_lag {
            matrix.push(values[t - lag]);
        }
    }
    let target = &values[max_lag..];
    let run = |k: Option<u32>, threshold: Option<f64>, mode: Option<&str>| {
        compute_feature_selection_options(
            &matrix,
            target,
            u32::try_from(max_lag).unwrap(),
            "pearson",
            k,
            threshold,
            mode,
            None,
        )
        .unwrap()
    };
    let full = run(None, None, None);
    assert_eq!(full.support, None);
    // The full ranking is deterministic; k keeps its prefix.
    let k3 = run(Some(3), None, None);
    assert_eq!(k3.ranking, full.ranking);
    let support3 = k3.support.unwrap();
    for (position, &index) in full.ranking.iter().enumerate() {
        assert_eq!(
            support3[index],
            position < 3,
            "k=3 support at rank {position}"
        );
    }
    // k = 0 keeps nothing, k > n_features keeps everything.
    assert!(run(Some(0), None, None)
        .support
        .unwrap()
        .iter()
        .all(|&s| !s));
    assert!(run(Some(99), None, None)
        .support
        .unwrap()
        .iter()
        .all(|&s| s));
    // Threshold on the ranking criterion (|r|), inclusive, before k.
    let criterion: Vec<f64> = full.scores.iter().map(|score| score.abs()).collect();
    let cut = 0.9;
    let thresholded = run(None, Some(cut), Some("at_least"));
    let support = thresholded.support.unwrap();
    for (index, (&kept, &value)) in support.iter().zip(&criterion).enumerate() {
        assert_eq!(kept, value >= cut, "at_least {index}");
    }
    let below = run(None, Some(cut), Some("at_most")).support.unwrap();
    for (index, (&kept, &value)) in below.iter().zip(&criterion).enumerate() {
        assert_eq!(kept, value <= cut, "at_most {index}");
    }
    // Combined: threshold filter first, then the k prefix of what passes.
    let combined = run(Some(2), Some(cut), Some("at_least")).support.unwrap();
    let passing: Vec<usize> = full
        .ranking
        .iter()
        .copied()
        .filter(|&index| criterion[index] >= cut)
        .collect();
    for (index, &kept) in combined.iter().enumerate() {
        assert_eq!(kept, passing.iter().take(2).any(|&j| j == index));
    }
    // An exact criterion tie keeps the lower index first (deterministic).
    let tied = compute_feature_selection_options(
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
        &[1.0, 2.0, 3.0, 4.0],
        2,
        "pearson",
        Some(1),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(tied.ranking, vec![0, 1]);
    assert_eq!(tied.support, Some(vec![true, false]));
}

#[test]
fn feature_selection_options_reject_bad_threshold_and_modes() {
    let features = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let target = [1.0, 2.0, 3.0];
    let threshold_error = compute_feature_selection_options(
        &features,
        &target,
        2,
        "pearson",
        None,
        Some(f64::NAN),
        None,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(
            threshold_error,
            SeriesError::InvalidSelectionThreshold { threshold } if threshold.is_nan()
        ),
        "{threshold_error:?}"
    );
    assert_eq!(
        compute_feature_selection_options(
            &features,
            &target,
            2,
            "pearson",
            None,
            None,
            Some("above"),
            None,
        ),
        Err(SeriesError::UnknownSelectionThresholdMode(
            "above".to_owned()
        ))
    );
    assert_eq!(
        compute_feature_selection_options(
            &features,
            &target,
            2,
            "mutual_info",
            None,
            None,
            None,
            Some("categorical"),
        ),
        Err(SeriesError::UnknownMutualInfoMode("categorical".to_owned()))
    );
}

#[test]
fn feature_selection_ranking_tie_breaks_by_lower_index() {
    // Identical columns tie exactly: index order wins.
    let identical = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
    let target = [1.0, 2.0, 3.0, 4.0];
    let selection = compute_feature_selection(&identical, &target, 2, "pearson").unwrap();
    assert_eq!(selection.ranking, vec![0, 1]);
    // Perfect negative correlation ranks by |r|, tied with the
    // perfect positive column, so index order still decides.
    let opposed = [1.0, 4.0, 2.0, 3.0, 3.0, 2.0, 4.0, 1.0];
    let selection = compute_feature_selection(&opposed, &target, 2, "pearson").unwrap();
    assert_close_slice(&selection.scores, &[1.0, -1.0], 1e-12, "opposed scores");
    assert_eq!(selection.ranking, vec![0, 1]);
}

#[test]
fn feature_selection_rejects_shape_method_and_constant_inputs() {
    let target = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        compute_feature_selection(&[1.0; 5], &target[..2], 2, "pearson"),
        Err(SeriesError::InvalidFeatureShape {
            entries: 5,
            rows: 2,
            n_features: 2,
        })
    );
    assert_eq!(
        compute_feature_selection(&target, &target, 0, "pearson"),
        Err(SeriesError::InvalidFeatureShape {
            entries: 4,
            rows: 4,
            n_features: 0,
        })
    );
    assert_eq!(
        compute_feature_selection(&[], &[], 1, "pearson"),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_feature_selection(&[1.0, f64::NAN, 3.0, 4.0], &target, 1, "pearson"),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        compute_feature_selection(&target, &[1.0, 2.0, f64::INFINITY, 4.0], 1, "pearson"),
        Err(SeriesError::NonFiniteValue { index: 2 })
    );
    assert_eq!(
        compute_feature_selection(&target, &target, 1, "Pearson"),
        Err(SeriesError::UnknownSelectionMethod("Pearson".to_owned()))
    );
    assert_eq!(
        compute_feature_selection(&[1.0, 2.0], &target[..2], 1, "pearson"),
        Err(SeriesError::InsufficientSamples {
            required: 3,
            actual: 2,
        })
    );
    // MI needs at least 3 other points for its 3rd-neighbour radius.
    assert_eq!(
        compute_feature_selection(&[1.0, 2.0, 3.0], &target[..3], 1, "mutual_info"),
        Err(SeriesError::InsufficientSamples {
            required: 4,
            actual: 3,
        })
    );
    // Constant target / constant column (scipy NaN and sklearn
    // force_finite 0/MAX conventions are errors in this contract).
    assert_eq!(
        compute_feature_selection(&target, &[7.0, 7.0, 7.0, 7.0], 1, "pearson"),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_feature_selection(&[3.0, 3.0, 3.0, 3.0], &target, 1, "mutual_info"),
        Err(SeriesError::ZeroVariance)
    );
    // Perfect correlation: pearson is 1.0, but the F-statistic
    // diverges, so f_regression errors instead of emitting inf.
    assert_eq!(
        compute_feature_selection(&target, &target, 1, "f_regression"),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn rfe_matches_sklearn_ranking_and_support_across_k() {
    // 6 rows x 3 features; expected values are scikit-learn
    // RFE(LinearRegression(), step=1).ranking_/support_ for each k.
    let features = [
        1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9, 4.0,
    ];
    let target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let run = |k| compute_recursive_feature_elimination(&features, &target, 3, k).unwrap();
    let k1 = run(Some(1));
    assert_eq!(k1.ranking, vec![2, 1, 3]);
    assert_eq!(k1.support, Some(vec![false, true, false]));
    let k2 = run(Some(2));
    assert_eq!(k2.ranking, vec![1, 1, 2]);
    assert_eq!(k2.support, Some(vec![true, true, false]));
    // k = n_features keeps everything; k > n_features clamps to it.
    for k in [3, 4] {
        let all = run(Some(k));
        assert_eq!(all.ranking, vec![1, 1, 1]);
        assert_eq!(all.support, Some(vec![true, true, true]));
    }
    // k = 0 (scikit-learn rejects it) is the documented extension:
    // eliminate everything (one more round after k = 1), every rank
    // > 1, support all zero.
    let k0 = run(Some(0));
    assert_eq!(k0.ranking, vec![3, 2, 4]);
    assert_eq!(k0.support, Some(vec![false, false, false]));
    // Without k the full elimination order is returned as the
    // ranking for n_features_to_select = 1 (the k = 1 ranking), with
    // no support mask.
    let full = run(None);
    assert_eq!(full.ranking, k1.ranking);
    assert_eq!(full.support, None);
}

#[test]
fn rfe_weakest_coefficient_ties_break_by_lower_index() {
    // Stable ascending order: the first exact minimum wins.
    assert_eq!(weakest_coefficient(&[1.0]), 0);
    assert_eq!(weakest_coefficient(&[0.5, -0.5, 0.5]), 0);
    assert_eq!(weakest_coefficient(&[1.0, 0.5, -0.5]), 1);
    assert_eq!(weakest_coefficient(&[1.0, 0.5, 0.25]), 2);
    // Magnitudes compare, signs do not.
    assert_eq!(weakest_coefficient(&[-2.0, 1.0]), 1);
}

#[test]
fn rfe_rejects_empty_shape_constant_and_too_few_rows() {
    let target = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        compute_recursive_feature_elimination(&[], &[], 1, None),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_recursive_feature_elimination(&target, &target, 0, None),
        Err(SeriesError::InvalidFeatureShape {
            entries: 4,
            rows: 4,
            n_features: 0,
        })
    );
    assert_eq!(
        compute_recursive_feature_elimination(&[1.0; 5], &target[..2], 2, None),
        Err(SeriesError::InvalidFeatureShape {
            entries: 5,
            rows: 2,
            n_features: 2,
        })
    );
    assert_eq!(
        compute_recursive_feature_elimination(&[1.0, f64::NAN, 3.0, 4.0], &target, 1, None),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        compute_recursive_feature_elimination(&target, &[1.0, 2.0, f64::INFINITY, 4.0], 1, None),
        Err(SeriesError::NonFiniteValue { index: 2 })
    );
    // The intercept plus every feature must fit in the rows (even
    // rows == features leaves no residual degrees of freedom).
    let rows_by_three = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    for rows in [2_usize, 3] {
        assert_eq!(
            compute_recursive_feature_elimination(
                &rows_by_three[..rows * 3],
                &target[..rows],
                3,
                None
            ),
            Err(SeriesError::InsufficientObservations {
                observations: rows,
                parameters: 4,
            })
        );
    }
    // Constant column / constant target (sklearn would fit these;
    // the contract errors instead, as in feature_selection_series).
    assert_eq!(
        compute_recursive_feature_elimination(&[3.0, 3.0, 3.0, 3.0], &target, 1, None),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_recursive_feature_elimination(&target, &[7.0, 7.0, 7.0, 7.0], 1, None),
        Err(SeriesError::ZeroVariance)
    );
    // Duplicated columns are collinear with each other: singular.
    assert_eq!(
        compute_recursive_feature_elimination(
            &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
            &[1.0, 3.0, 2.0, 5.0],
            2,
            None
        ),
        Err(SeriesError::SingularDesign)
    );
}

#[test]
fn rfe_rejects_qr_work_over_budget() {
    // 12 features, 50,000 rows: the full elimination sweep charges
    // rows * sum_{m=2..12} (m + 1)^2 = 50,000 * 814 > MAX_QR_WORK.
    let rows = 50_000_usize;
    let n_features = 12_usize;
    let mut features = Vec::with_capacity(rows * n_features);
    let mut target = Vec::with_capacity(rows);
    for row in 0..rows {
        #[allow(clippy::cast_precision_loss)]
        let row_value = row as f64;
        for column in 0..n_features {
            #[allow(clippy::cast_precision_loss)]
            let column_value = column as f64;
            features.push(row_value.mul_add(0.001, column_value) % 7.0);
        }
        target.push(row_value % 5.0);
    }
    assert_eq!(
        compute_recursive_feature_elimination(&features, &target, 12, None),
        Err(SeriesError::TooMuchWork {
            operation: "rfe_series",
            work: 50_000 * 814,
            limit: MAX_QR_WORK,
        })
    );
}

#[test]
fn multi_feature_selection_ranks_other_entries_against_the_chosen_one() {
    // Ticket shape: columns [temperature, wind, humidity]. Against
    // temperature, humidity is a perfect negative correlate (|r| =
    // 1) and wind correlates at exactly r = 0.8, so the ranking by
    // original column index is [2, 1] while scores stay in
    // candidate order [wind, humidity].
    #[rustfmt::skip]
    let values = [
        10.0, 10.0, 50.0,
        20.0, 30.0, 40.0,
        30.0, 20.0, 30.0,
        40.0, 50.0, 20.0,
        50.0, 40.0, 10.0,
    ];
    let selection = compute_multi_feature_selection(&values, 3, 0, "pearson").unwrap();
    assert_close_slice(
        &selection.scores,
        &[0.8, -1.0],
        1e-12,
        "scores vs temperature",
    );
    assert_eq!(selection.ranking, vec![2, 1]);
    // Same matrix, humidity as the main entry: candidates are
    // temperature then wind (ascending column order), still
    // best-first by |r|.
    let selection = compute_multi_feature_selection(&values, 3, 2, "pearson").unwrap();
    assert_close_slice(
        &selection.scores,
        &[-1.0, -0.8],
        1e-12,
        "scores vs humidity",
    );
    assert_eq!(selection.ranking, vec![0, 1]);
    // Spearman on the same ranks gives the same scores/ranking.
    let selection = compute_multi_feature_selection(&values, 3, 0, "spearman").unwrap();
    assert_close_slice(&selection.scores, &[0.8, -1.0], 1e-12, "spearman scores");
    assert_eq!(selection.ranking, vec![2, 1]);
    // Trimmed method spellings are accepted (crate-wide option rule).
    assert!(compute_multi_feature_selection(&values, 3, 0, " pearson ").is_ok());
    // Mutual information agrees on the winner (exact MI values are
    // pinned by the golden fixtures): non-negative scores and a
    // ranking permutation of the candidate columns.
    let mi = compute_multi_feature_selection(&values, 3, 0, "mutual_info").unwrap();
    assert!(mi
        .scores
        .iter()
        .all(|score| *score >= 0.0 && score.is_finite()));
    assert_eq!(mi.ranking, vec![2, 1]);
}

#[test]
fn multi_feature_selection_with_calendar_sine_finds_date_relevance() {
    // Composition from the ticket: temperature is an affine function
    // of the day sine, so the sine candidate must outrank the
    // unrelated wind column when temperature is the target.
    let start = 1_705_276_800_000_i64; // 2024-01-15T00:00:00Z
    let timestamps: Vec<i64> = (0..24).map(|hour| start + hour * 3_600_000).collect();
    let sine = compute_calendar_sine(&timestamps, "day", "UTC").unwrap();
    let mut values = Vec::with_capacity(24 * 3);
    for (hour, &sine_value) in sine.iter().enumerate() {
        let temperature = 10.0 + 5.0 * sine_value;
        #[allow(
            clippy::cast_precision_loss,
            reason = "hour index in a 24-row test matrix is far below 2^53"
        )]
        let wind = ((hour * hour) % 7) as f64;
        values.extend([temperature, wind, sine_value]);
    }
    let selection = compute_multi_feature_selection(&values, 3, 0, "pearson").unwrap();
    assert_eq!(selection.ranking, vec![2, 1]);
    assert_close(selection.scores[1], 1.0, 1e-12, "temperature vs day sine");
}

#[test]
fn multi_feature_selection_rejects_bad_shape_target_method_and_constants() {
    #[rustfmt::skip]
    let values = [
        10.0, 10.0, 50.0,
        20.0, 30.0, 40.0,
        30.0, 20.0, 30.0,
        40.0, 50.0, 20.0,
        50.0, 40.0, 10.0,
    ];
    assert_eq!(
        compute_multi_feature_selection(&values[..3], 1, 0, "pearson"),
        Err(SeriesError::TooFewSeries { n_series: 1 })
    );
    assert_eq!(
        compute_multi_feature_selection(&[], 0, 0, "pearson"),
        Err(SeriesError::TooFewSeries { n_series: 0 })
    );
    assert_eq!(
        compute_multi_feature_selection(&[], 2, 0, "pearson"),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_multi_feature_selection(&values[..5], 2, 0, "pearson"),
        Err(SeriesError::InvalidFeatureShape {
            entries: 5,
            rows: 2,
            n_features: 2,
        })
    );
    let mut with_nan = values;
    with_nan[4] = f64::NAN;
    assert_eq!(
        compute_multi_feature_selection(&with_nan, 3, 0, "pearson"),
        Err(SeriesError::NonFiniteValue { index: 4 })
    );
    assert_eq!(
        compute_multi_feature_selection(&values, 3, 3, "pearson"),
        Err(SeriesError::InvalidTargetIndex {
            target_index: 3,
            n_series: 3,
        })
    );
    assert_eq!(
        compute_multi_feature_selection(&values, 3, 0, "kendall"),
        Err(SeriesError::UnknownSelectionMethod("kendall".to_owned()))
    );
    // Two rows are below the >= 3 sample minimum of every method.
    assert_eq!(
        compute_multi_feature_selection(&values[..6], 3, 0, "pearson"),
        Err(SeriesError::InsufficientSamples {
            required: 3,
            actual: 2,
        })
    );
    // A constant candidate column (and a constant target) error the
    // whole call, exactly as in feature_selection_series.
    #[rustfmt::skip]
    let constant_candidate = [
        10.0, 10.0, 7.0,
        20.0, 30.0, 7.0,
        30.0, 20.0, 7.0,
        40.0, 50.0, 7.0,
        50.0, 40.0, 7.0,
    ];
    assert_eq!(
        compute_multi_feature_selection(&constant_candidate, 3, 0, "pearson"),
        Err(SeriesError::ZeroVariance)
    );
    #[rustfmt::skip]
    let constant_target = [
        7.0, 10.0, 50.0,
        7.0, 30.0, 40.0,
        7.0, 20.0, 30.0,
        7.0, 50.0, 20.0,
        7.0, 40.0, 10.0,
    ];
    assert_eq!(
        compute_multi_feature_selection(&constant_target, 3, 0, "pearson"),
        Err(SeriesError::ZeroVariance)
    );
    // f_regression: wind's F is r²/(1-r²)·(n-2) = 0.64/0.36·3, and
    // the (near-)perfect humidity correlate dwarfs it (its exact
    // F is rounding-sensitive at r² = 1, so only the ranking and
    // the non-perfect score are pinned here; the r² >= 1 error
    // path itself is pinned by the feature_selection tests).
    let f_selection = compute_multi_feature_selection(&values, 3, 0, "f_regression").unwrap();
    assert_close(f_selection.scores[0], 5.333_333_333_333_333, 1e-9, "wind F");
    assert_eq!(f_selection.ranking, vec![2, 1]);
    assert!(f_selection.scores[1] > 1e12, "humidity F must dwarf wind's");
}

#[test]
fn seasonal_naive_forecast_repeats_last_cycle_and_scores_window() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values = [10.0, 20.0, 30.0, 40.0, 11.0, 21.0, 31.0, 41.0, 12.0, 22.0];
    let result = compute_seasonal_naive_forecast(&timestamps, &values, 4, 5).unwrap();
    assert_eq!(result.forecasts, vec![31.0, 41.0, 12.0, 22.0, 31.0]);
    assert_eq!(result.fitted, vec![10.0, 20.0, 30.0, 40.0, 11.0, 21.0]);
    assert_eq!(result.fitted_start_index, 4);
    assert!(result.parameters.is_empty());
    // Every fitted error is exactly 1.
    assert_eq!(result.mae, 1.0);
    assert_eq!(result.rmse, 1.0);
    let expected_mape = 100.0
        * [11.0, 21.0, 31.0, 41.0, 12.0, 22.0]
            .iter()
            .map(|actual| 1.0 / actual)
            .sum::<f64>()
        / 6.0;
    assert_close(result.mape, expected_mape, 1e-12, "seasonal naive mape");
    // Period 1 is the plain naive forecast (last value repeated).
    let naive = compute_seasonal_naive_forecast(&timestamps, &values, 1, 3).unwrap();
    assert_eq!(naive.forecasts, vec![22.0, 22.0, 22.0]);
}

#[test]
fn seasonal_naive_forecast_rejects_invalid_period_and_horizon() {
    let timestamps = [0_i64, 1_000, 2_000];
    let values = [1.0, 2.0, 3.0];
    assert_eq!(
        compute_seasonal_naive_forecast(&timestamps, &values, 0, 2),
        Err(SeriesError::InvalidForecastPeriod {
            period: 0,
            observations: 3
        })
    );
    // Period == n would leave no fitted observation.
    assert_eq!(
        compute_seasonal_naive_forecast(&timestamps, &values, 3, 2),
        Err(SeriesError::InvalidForecastPeriod {
            period: 3,
            observations: 3
        })
    );
    assert_eq!(
        compute_seasonal_naive_forecast(&timestamps, &values, 2, 0),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_seasonal_naive_forecast(&timestamps, &values, 2, MAX_FORECAST_POINTS as u32 + 1),
        Err(SeriesError::TooManyForecasts {
            horizon: MAX_FORECAST_POINTS as u32 + 1,
            limit: MAX_FORECAST_POINTS
        })
    );
    // A zero actual inside the metric window makes MAPE undefined.
    assert_eq!(
        compute_seasonal_naive_forecast(&[0, 1, 2, 3], &[1.0, 2.0, 0.0, 4.0], 2, 1),
        Err(SeriesError::ZeroActualValue { index: 2 })
    );
    assert_eq!(
        compute_seasonal_naive_forecast(&[0, 0, 1], &values, 1, 1),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0
        })
    );
}

#[test]
fn forecast_training_metrics_match_definitions_and_reject_zero_actual() {
    // Errors [1, -1, 2] on actuals [4, 2, 8].
    let (mae, rmse, mape) =
        compute_training_metrics(&[4.0, 2.0, 8.0], &[3.0, 3.0, 6.0], 5).unwrap();
    assert_close(mae, 4.0 / 3.0, 1e-12, "mae");
    assert_close(rmse, (2.0_f64).sqrt(), 1e-12, "rmse");
    assert_close(mape, 100.0 * (0.25 + 0.5 + 0.25) / 3.0, 1e-12, "mape");
    assert_eq!(
        compute_training_metrics(&[4.0, 0.0], &[4.0, 1.0], 5),
        Err(SeriesError::ZeroActualValue { index: 6 })
    );
    assert_eq!(
        compute_training_metrics(&[], &[], 0),
        Err(SeriesError::EmptyInput)
    );
}

#[test]
fn nelder_mead_minimises_quadratic_and_sigmoid_logit_roundtrip() {
    for parameter in [0.1, 0.5, 0.9] {
        assert_close(
            smoothing_sigmoid(smoothing_logit(parameter)),
            parameter,
            1e-12,
            "sigmoid(logit(p))",
        );
    }
    let objective = |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2);
    let (point, value) = nelder_mead(&objective, &[0.0, 0.0], 0.5, 1_000);
    assert_close(point[0], 1.0, 1e-6, "nm x");
    assert_close(point[1], -2.0, 1e-6, "nm y");
    assert!(value < 1e-12, "nm objective {value}");
}

/// The evaluation cap is a hard bound, including the initial simplex,
/// the final expansion/contraction and the shrink loop (the ETS work
/// budget multiplies it by starts and observations, so any overshoot
/// would make that budget a lie).
#[test]
fn nelder_mead_never_exceeds_its_evaluation_cap() {
    let calls = std::cell::Cell::new(0_usize);
    let objective = |x: &[f64]| {
        calls.set(calls.get() + 1);
        // Rosenbrock: reflections, expansions, contractions and shrinks.
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
    };
    for cap in [1, 2, 3, 4, 5, 7, 10, 25, 100] {
        calls.set(0);
        let (_, value) = nelder_mead(&objective, &[0.0, 0.0], 0.5, cap);
        assert!(
            calls.get() <= cap,
            "cap {cap}: {} objective evaluations",
            calls.get()
        );
        assert!(value.is_finite() || value == f64::INFINITY);
    }
}

#[test]
fn simple_exponential_smoothing_forecasts_constant_and_linear_series() {
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let constant =
        compute_simple_exponential_smoothing_forecast(&timestamps, &[7.0; 8], 3).unwrap();
    assert_eq!(constant.forecasts, vec![7.0, 7.0, 7.0]);
    assert_eq!(
        (constant.mae, constant.rmse, constant.mape),
        (0.0, 0.0, 0.0)
    );
    assert_eq!(constant.parameters.len(), 1);
    assert!(
        (0.0..=1.0).contains(&constant.parameters[0]),
        "alpha in [0, 1]: {}",
        constant.parameters[0]
    );
    // On a perfect ramp the optimiser drives alpha to ~1 (the
    // naive level), so forecasts sit at the last observation.
    let linear: Vec<f64> = (1..=8).map(f64::from).collect();
    let ramp = compute_simple_exponential_smoothing_forecast(&timestamps, &linear, 2).unwrap();
    assert_close_slice(&ramp.forecasts, &[8.0, 8.0], 1e-3, "ses ramp forecasts");
    assert_close(ramp.mae, 1.0, 1e-3, "ses ramp mae");
    assert_eq!(ramp.fitted_start_index, 1);
    assert_eq!(
        compute_simple_exponential_smoothing_forecast(&[0], &[1.0], 1),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1
        })
    );
}

#[test]
fn ses_run_matches_recursion_at_fixed_alpha() {
    // alpha = 0.5 from level y0 = 2: fitted [2,2,3], level stays 3.
    let (fitted, level) = ses_run(&[2.0, 4.0, 3.0], 0.5).unwrap();
    assert_eq!(fitted, vec![2.0, 2.0, 3.0]);
    assert_eq!(level, 3.0);
    // The shared recursion has no level to start from when empty.
    assert_eq!(ses_run(&[], 0.5), Err(SeriesError::EmptyInput));
}

#[test]
fn holt_forecast_matches_perfect_linear_series() {
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=12).map(f64::from).collect();
    // OLS over the first 10 points of y = u is intercept 0, slope 1.
    assert_eq!(holt_initial_state(&values).unwrap(), (0.0, 1.0));
    let result = compute_holt_forecast(&timestamps, &values, 3).unwrap();
    assert_close_slice(
        &result.forecasts,
        &[13.0, 14.0, 15.0],
        1e-6,
        "holt forecasts",
    );
    assert!(
        result.mae < 1e-9 && result.rmse < 1e-9,
        "holt perfect-fit metrics"
    );
    assert_eq!(result.parameters.len(), 2);
    let flat = result.into_flat();
    assert_eq!(flat.len(), 6);
}

#[test]
fn holt_winters_additive_forecasts_exact_seasonal_pattern() {
    // y_t = (20 + t) + s_{t mod 4}, s = [-3, -1, 1, 3]: the
    // two-period heuristic initialisation is exact, so every
    // parameter leaves the recursion perfect.
    let seasonal = [-3.0, -1.0, 1.0, 3.0];
    let values: Vec<f64> = (0..16).map(|t| 20.0 + t as f64 + seasonal[t % 4]).collect();
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let result = compute_holt_winters_forecast(&timestamps, &values, 4, 4, "additive").unwrap();
    assert_close_slice(
        &result.forecasts,
        &[33.0, 36.0, 39.0, 42.0],
        1e-6,
        "hw additive forecasts",
    );
    assert!(
        result.rmse < 1e-9,
        "hw additive perfect fit: {}",
        result.rmse
    );
    assert_eq!(result.fitted_start_index, 0);
    assert_eq!(result.parameters.len(), 3);
}

#[test]
fn holt_winters_multiplicative_forecasts_exact_seasonal_pattern_and_rejects_nonpositive() {
    // Constant level 20 with factors [0.8, 1.0, 1.2, 1.0].
    let pattern = [16.0, 20.0, 24.0, 20.0];
    let values: Vec<f64> = (0..16).map(|t| pattern[t % 4]).collect();
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let result =
        compute_holt_winters_forecast(&timestamps, &values, 4, 4, "multiplicative").unwrap();
    assert_close_slice(
        &result.forecasts,
        &[16.0, 20.0, 24.0, 20.0],
        1e-6,
        "hw multiplicative forecasts",
    );
    assert!(
        result.rmse < 1e-9,
        "hw multiplicative perfect fit: {}",
        result.rmse
    );
    // Non-positive values and invalid periods are errors.
    let mut with_zero = values.clone();
    with_zero[3] = 0.0;
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &with_zero, 4, 1, "multiplicative"),
        Err(SeriesError::NonPositiveValue { index: 3 })
    );
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &values, 1, 1, "additive"),
        Err(SeriesError::InvalidPeriod {
            period: 1,
            observations: 16
        })
    );
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &values, 9, 1, "additive"),
        Err(SeriesError::InvalidPeriod {
            period: 9,
            observations: 16
        })
    );
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &values, 4, 1, "geometric"),
        Err(SeriesError::UnknownSeasonalModel("geometric".to_owned()))
    );
}

#[test]
fn ar_forecast_recovers_perfect_ar2_recurrence() {
    // y_t = 1 + 0.5 y_{t-1} - 0.25 y_{t-2}: OLS must recover the
    // coefficients (a perfect fit is allowed for forecasting).
    let mut values = vec![2.0, 3.0];
    while values.len() < 12 {
        let next = 1.0 + 0.5 * values[values.len() - 1] - 0.25 * values[values.len() - 2];
        values.push(next);
    }
    let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
    let result = compute_ar_forecast(&timestamps, &values, 2, 3).unwrap();
    assert_close_slice(
        &result.parameters,
        &[1.0, 0.5, -0.25],
        1e-9,
        "ar2 coefficients",
    );
    assert!(result.rmse < 1e-9, "ar2 perfect fit: {}", result.rmse);
    let mut expected = Vec::new();
    let mut history = values.clone();
    for _ in 0..3 {
        let next = 1.0 + 0.5 * history[history.len() - 1] - 0.25 * history[history.len() - 2];
        expected.push(next);
        history.push(next);
    }
    assert_close_slice(&result.forecasts, &expected, 1e-9, "ar2 forecasts");
    assert_eq!(result.fitted_start_index, 2);
}

#[test]
fn ar_forecast_matches_ols_on_literal_series() {
    // NumPy lstsq reference for AR(2) on [3,5,4,7,6,9,8,11,10,13]:
    // beta = [1.3619..., 0.00952..., 1.0666...] (see harness).
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values = [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0];
    let result = compute_ar_forecast(&timestamps, &values, 2, 3).unwrap();
    assert_close_slice(
        &result.parameters,
        &[
            1.361_904_761_904_762,
            0.009_523_809_523_809_524,
            1.066_666_666_666_666_7,
        ],
        1e-9,
        "ar ols coefficients",
    );
    assert_close_slice(
        &result.forecasts,
        &[
            12.152_380_952_380_953,
            15.344_308_390_022_683,
            14.470_580_714_825_617,
        ],
        1e-9,
        "ar ols forecasts",
    );
    assert_close(result.mae, 0.209_523_809_523_809_58, 1e-9, "ar mae");
    assert_close(result.rmse, 0.276_026_223_736_941_6, 1e-9, "ar rmse");
    assert_close(result.mape, 3.639_138_639_138_638_4, 1e-9, "ar mape");
}

#[test]
fn theta_forecast_flattens_and_is_deterministic() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24).map(|t| 20.0 + t as f64 * 0.5).collect();
    let first = compute_theta_forecast(&timestamps, &values, 0, 5, false).unwrap();
    let second = compute_theta_forecast(&timestamps, &values, 0, 5, false).unwrap();
    assert_eq!(first, second, "theta estimation is deterministic");
    assert_eq!(first.forecasts.len(), 5);
    assert_eq!(first.fitted.len(), values.len() - 1);
    assert_eq!(first.fitted_start_index, 1);
    assert_eq!(first.parameters.len(), 2);
    let flat = first.into_flat();
    assert_eq!(flat.len(), 5 + 3);
    // Deseasonalize=false ignores the period entirely (statsmodels'
    // contract), including period 0.
    let ignored = compute_theta_forecast(&timestamps, &values, 0, 2, false).unwrap();
    assert_eq!(ignored.forecasts.len(), 2);
}

#[test]
fn theta_forecast_deseasonalizes_exact_repeating_pattern() {
    // Two identical cycles: the classical decomposition removes the
    // pattern exactly, leaving a constant level, so the forecasts
    // repeat it and the training metrics are zero.
    let pattern = [10.0, 20.0, 10.0, 20.0];
    let values: Vec<f64> = (0..16).map(|t| pattern[t % 4]).collect();
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let result = compute_theta_forecast(&timestamps, &values, 4, 8, true).unwrap();
    assert_close_slice(
        &result.forecasts,
        &[10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0],
        1e-9,
        "theta seasonal forecasts",
    );
    assert!(result.mae < 1e-9, "theta seasonal mae {}", result.mae);
    assert!(result.rmse < 1e-9, "theta seasonal rmse {}", result.rmse);
}

#[test]
fn theta_forecast_deseasonalizes_exact_repeating_pattern_additively() {
    // Non-positive values force statsmodels' additive decomposition. The
    // pattern [10, -20, 10, -20] repeats exactly, so the centred seasonal
    // component is [15, -15, 15, -15] and the adjusted series is the
    // constant -5: the Theta fit reproduces the pattern and every
    // training metric is zero. A sign error in the additive
    // adjust/re-seasonalise path would flip the forecast pattern, which
    // the multiplicative golden fixtures cannot catch.
    let pattern = [10.0, -20.0, 10.0, -20.0];
    let values: Vec<f64> = (0..16).map(|t| pattern[t % 4]).collect();
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let result = compute_theta_forecast(&timestamps, &values, 4, 8, true).unwrap();
    assert_close_slice(
        &result.forecasts,
        &[10.0, -20.0, 10.0, -20.0, 10.0, -20.0, 10.0, -20.0],
        1e-9,
        "theta additive seasonal forecasts",
    );
    assert!(result.mae < 1e-9, "theta additive mae {}", result.mae);
    assert!(result.rmse < 1e-9, "theta additive rmse {}", result.rmse);
    assert!(result.mape < 1e-9, "theta additive mape {}", result.mape);
}

#[test]
fn theta_forecast_rejects_invalid_domains() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24).map(|t| 10.0 + (t % 6) as f64).collect();
    assert_eq!(
        compute_theta_forecast(&timestamps, &values, 4, 0, true),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_theta_forecast(
            &timestamps,
            &values,
            4,
            MAX_FORECAST_POINTS as u32 + 1,
            true
        ),
        Err(SeriesError::TooManyForecasts {
            horizon: MAX_FORECAST_POINTS as u32 + 1,
            limit: MAX_FORECAST_POINTS
        })
    );
    assert_eq!(
        compute_theta_forecast(&timestamps, &values, 1, 1, true),
        Err(SeriesError::InvalidPeriod {
            period: 1,
            observations: 24
        })
    );
    // Period 0 is not inferred even on a regular axis the decomposition
    // could infer from (daily): the Theta domain needs an explicit period
    // and used to divide by the caller's 0 in the seasonal phase.
    let daily: Vec<i64> = (0..16).map(|i| i * 86_400_000).collect();
    assert_eq!(
        compute_theta_forecast(&daily, &values[..16], 0, 1, true),
        Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: 16
        })
    );
    // Fewer than two complete cycles.
    assert_eq!(
        compute_theta_forecast(&timestamps, &values, 13, 1, true),
        Err(SeriesError::InvalidPeriod {
            period: 13,
            observations: 24
        })
    );
    // A single observation cannot fit SES or a trend.
    assert_eq!(
        compute_theta_forecast(&[0], &[1.0], 0, 1, false),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1
        })
    );
    // Constant series: the smoothing parameter is unidentifiable.
    assert_eq!(
        compute_theta_forecast(&timestamps[..8], &[4.0; 8], 2, 1, true),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_theta_forecast(&timestamps[..8], &[4.0; 8], 0, 1, false),
        Err(SeriesError::ZeroVariance)
    );
    // A zero actual inside the metric window makes MAPE undefined.
    let mut with_zero = values.clone();
    with_zero[5] = 0.0;
    assert_eq!(
        compute_theta_forecast(&timestamps, &with_zero, 0, 1, false),
        Err(SeriesError::ZeroActualValue { index: 5 })
    );
    // Series structure wins over everything else.
    assert_eq!(
        compute_theta_forecast(&[0, 0], &[1.0, 2.0], 0, 1, false),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0
        })
    );
}

#[test]
fn theta_forecast_work_is_budgeted_before_optimisation() {
    // 3 starts * 500 evaluations * 26,667 observations = 40,000,500
    // visits, just over MAX_FORECAST_FIT_SAMPLE_VISITS (40,000,000).
    let n = (MAX_FORECAST_FIT_SAMPLE_VISITS / (3 * 500)) + 1;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    match compute_theta_forecast(&timestamps, &values, 0, 1, false) {
        Err(SeriesError::TooMuchWork {
            operation,
            work,
            limit,
        }) => {
            assert_eq!(operation, "theta_forecast_series");
            assert_eq!(limit, MAX_FORECAST_FIT_SAMPLE_VISITS);
            assert_eq!(work, 3 * 500 * n as u128);
        }
        other => panic!("expected TooMuchWork, got {other:?}"),
    }
    // The classical decomposition's own filter budget is charged to the
    // Theta export, not to `seasonal_decompose_series`: n = 20,000 at
    // period 10,000 costs 10,000 * 10,001 weighted visits.
    let long: Vec<i64> = (0..20_000).map(|i| i as i64 * 1_000).collect();
    let wavy: Vec<f64> = (0..20_000).map(|i| 1.0 + (i % 11) as f64).collect();
    match compute_theta_forecast(&long, &wavy, 10_000, 1, true) {
        Err(SeriesError::TooMuchWork {
            operation,
            work,
            limit,
        }) => {
            assert_eq!(operation, "theta_forecast_series");
            assert_eq!(limit, MAX_SEASONAL_FILTER_VISITS);
            assert_eq!(work, 10_000 * 10_001);
        }
        other => panic!("expected decomposition TooMuchWork, got {other:?}"),
    }
}

#[test]
fn backtest_fold_origins_are_the_timeseries_split_grid() {
    // step == horizon and an evenly divisible tail: exactly the
    // sklearn TimeSeriesSplit test starts (n_splits = 4, test_size = 3).
    assert_eq!(
        backtest_fold_origins(20, 8, 3, 3).unwrap(),
        vec![8, 11, 14, 17]
    );
    assert_eq!(backtest_fold_origins(20, 8, 4, 4).unwrap(), vec![8, 12, 16]);
    // A non-dividing tail still matches TimeSeriesSplit exactly: the
    // grid is anchored at the end, so the last test block is [18, 21)
    // and n_splits = (21 - 8) / 3 = 4 starts at 21 - 4*3 = 9.
    assert_eq!(
        backtest_fold_origins(21, 8, 3, 3).unwrap(),
        vec![9, 12, 15, 18]
    );
    // Non-dividing steps are usable: step = 1 with horizon > 1 yields
    // every full origin instead of erroring on the partial tail.
    let every_origin = backtest_fold_origins(20, 8, 1, 3).unwrap();
    assert_eq!(every_origin, (8..=17).collect::<Vec<_>>());
    assert!(every_origin.iter().all(|&origin| origin + 3 <= 20));
    // Too short for even the first fold.
    assert_eq!(
        backtest_fold_origins(10, 8, 3, 3),
        Err(SeriesError::InsufficientSamples {
            required: 11,
            actual: 10
        })
    );
    assert_eq!(
        backtest_fold_origins(20, 0, 3, 3),
        Err(SeriesError::InsufficientSamples {
            required: 1,
            actual: 0
        })
    );
    assert_eq!(
        backtest_fold_origins(20, 8, 0, 3),
        Err(SeriesError::InvalidFoldStep { step: 0 })
    );
    // A step larger than the series is valid: the last origin (n -
    // horizon) is the only fold. The grid is computed in u64, so this
    // is the same on 32-bit wasm (where `initial_train + step` does not
    // fit usize) as on 64-bit native.
    assert_eq!(
        backtest_fold_origins(20, 8, u32::MAX as usize, 3).unwrap(),
        vec![17]
    );
    assert_eq!(
        backtest_fold_origins(20, 8, usize::MAX, 3).unwrap(),
        vec![17]
    );
    // horizon = 0 is rejected by the export before this, but the
    // internal grid stays total: it has no non-empty test block, so it
    // errors instead of returning an empty fold list.
    assert_eq!(
        backtest_fold_origins(5, 5, 1, 0),
        Err(SeriesError::InsufficientSamples {
            required: 5,
            actual: 5
        })
    );
    // A huge initial_train is a too-short series, not an arithmetic
    // overflow: `initial_train + horizon` is evaluated in u64.
    // On wasm32 `u32::MAX + 3` does not fit usize and the reported
    // `required` saturates (the code is INSUFFICIENT_SAMPLES either way).
    assert_eq!(
        backtest_fold_origins(20, u32::MAX as usize, 1, 3),
        Err(SeriesError::InsufficientSamples {
            required: (u32::MAX as usize).saturating_add(3),
            actual: 20
        })
    );
    assert_eq!(
        backtest_fold_origins(20, usize::MAX, 1, 3),
        Err(SeriesError::InsufficientSamples {
            required: usize::MAX,
            actual: 20
        })
    );
}

#[test]
fn backtest_layout_matches_per_fold_forecasts_and_aggregates() {
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..30)
        .map(|t| 5.0 + t as f64 * 0.3 + (t % 4) as f64)
        .collect();
    let output =
        compute_forecast_backtest(&timestamps, &values, "ar", 3, "expanding", 12, 6, 0, 2).unwrap();
    // The grid is anchored at the end: origins 15, 21, 27 (the last
    // complete test block ends at 30).
    let origins = [15_usize, 21, 27];
    assert_eq!(output.len(), origins.len() * BACKTEST_FOLD_STRIDE + 3);
    let mut pooled: Vec<(f64, f64)> = Vec::new();
    for (fold, &origin) in origins.iter().enumerate() {
        let base = fold * BACKTEST_FOLD_STRIDE;
        let reference =
            compute_ar_forecast(&timestamps[..origin], &values[..origin], 2, 3).unwrap();
        assert_close(output[base], origin as f64, 0.0, "origin");
        assert_close(output[base + 1], reference.forecasts[0], 0.0, "one-step");
        assert_close(
            output[base + 2],
            values[origin] - reference.forecasts[0],
            0.0,
            "one-step error",
        );
        assert_close(output[base + 3], reference.forecasts[2], 0.0, "h-step");
        assert_close(
            output[base + 4],
            values[origin + 2] - reference.forecasts[2],
            0.0,
            "h-step error",
        );
        pooled.push((values[origin], reference.forecasts[0]));
        pooled.push((values[origin + 2], reference.forecasts[2]));
    }
    let mae = pooled
        .iter()
        .map(|(actual, forecast)| (actual - forecast).abs())
        .sum::<f64>()
        / pooled.len() as f64;
    let rmse = (pooled
        .iter()
        .map(|(actual, forecast)| (actual - forecast).powi(2))
        .sum::<f64>()
        / pooled.len() as f64)
        .sqrt();
    let mape = 100.0
        * pooled
            .iter()
            .map(|(actual, forecast)| ((actual - forecast) / actual).abs())
            .sum::<f64>()
        / pooled.len() as f64;
    let aggregates = &output[origins.len() * BACKTEST_FOLD_STRIDE..];
    assert_close(aggregates[0], mae, 1e-12, "mae");
    assert_close(aggregates[1], rmse, 1e-12, "rmse");
    assert_close(aggregates[2], mape, 1e-12, "mape");
}

#[test]
fn backtest_ffi_wrapper_matches_the_compute_core() {
    // The native suite otherwise reaches the backtest through the
    // compute core (boundary_sweep_tests mirrors the wrapper), so call
    // the export's success path here to keep the wrapper itself
    // covered. Its error edge constructs a JsValue, which only wasm
    // can run (covered by wasm-pack test --node).
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..30)
        .map(|t| 5.0 + t as f64 * 0.3 + (t % 4) as f64)
        .collect();
    let exported =
        forecast_backtest_series(&timestamps, &values, "ar", 2, "expanding", 12, 6, 0, 1)
            .unwrap_or_else(|error| panic!("native wrapper returned {error:?}"));
    let core =
        compute_forecast_backtest(&timestamps, &values, "ar", 2, "expanding", 12, 6, 0, 1).unwrap();
    assert_eq!(exported, core);
}

#[test]
fn backtest_sliding_window_uses_the_last_initial_train_samples() {
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..30)
        .map(|t| 5.0 + t as f64 * 0.3 + (t % 4) as f64)
        .collect();
    let output =
        compute_forecast_backtest(&timestamps, &values, "ar", 2, "sliding", 12, 6, 0, 1).unwrap();
    for (fold, &origin) in [16_usize, 22, 28].iter().enumerate() {
        let reference = compute_ar_forecast(
            &timestamps[origin - 12..origin],
            &values[origin - 12..origin],
            1,
            2,
        )
        .unwrap();
        let base = fold * BACKTEST_FOLD_STRIDE;
        assert_close(
            output[base + 1],
            reference.forecasts[0],
            0.0,
            "sliding one-step",
        );
        assert_close(
            output[base + 3],
            reference.forecasts[1],
            0.0,
            "sliding h-step",
        );
    }
}

#[test]
fn backtest_never_reads_post_origin_samples() {
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..30)
        .map(|t| 5.0 + t as f64 * 0.3 + (t % 4) as f64)
        .collect();
    for mode in ["expanding", "sliding"] {
        let clean =
            compute_forecast_backtest(&timestamps, &values, "ar", 2, mode, 12, 6, 0, 1).unwrap();
        let mut perturbed = values.clone();
        // Every sample from origin 22 on is replaced: folds at origins
        // <= 22 train strictly before it and must be bit-identical,
        // while a fold that leaked post-origin data would change.
        for value in &mut perturbed[22..] {
            *value = 1_000_000.0;
        }
        let dirty =
            compute_forecast_backtest(&timestamps, &perturbed, "ar", 2, mode, 12, 6, 0, 1).unwrap();
        for (fold, &origin) in [16_usize, 22].iter().enumerate() {
            let base = fold * BACKTEST_FOLD_STRIDE;
            assert_eq!(
                clean[base + 1],
                dirty[base + 1],
                "{mode}: one-step forecast at origin {origin} changed after perturbing its own origin and later"
            );
            assert_eq!(
                clean[base + 3],
                dirty[base + 3],
                "{mode}: h-step forecast at origin {origin} changed after perturbing its own origin and later"
            );
        }
    }
}

#[test]
fn backtest_reports_unavailable_mape_for_zero_actuals_instead_of_failing() {
    // Regression (Playwright on the zero-crossing weather series): a
    // zero held-out actual made the whole backtest error, discarding
    // every fold. MAE/RMSE are defined there, so they must still score;
    // only the MAPE slot becomes the documented unavailable marker NaN.
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let mut values: Vec<f64> = (0..30).map(|t| 10.0 + t as f64).collect();
    // The first fold's origin (16) is a scored one-step target.
    values[16] = 0.0;
    let output =
        compute_forecast_backtest(&timestamps, &values, "ar", 2, "expanding", 12, 6, 0, 1).unwrap();
    let folds = (output.len() - BACKTEST_AGGREGATE_COUNT) / BACKTEST_FOLD_STRIDE;
    assert_eq!(folds, 3);
    let (mae, rmse, mape) = (
        output[output.len() - 3],
        output[output.len() - 2],
        output[output.len() - 1],
    );
    let mut abs_sum = 0.0;
    let mut sq_sum = 0.0;
    for fold in 0..folds {
        let base = fold * BACKTEST_FOLD_STRIDE;
        let one_step_error = output[base + 2];
        let h_step_error = output[base + 4];
        abs_sum += one_step_error.abs() + h_step_error.abs();
        sq_sum += one_step_error * one_step_error + h_step_error * h_step_error;
    }
    let count = (2 * folds) as f64;
    assert_close(mae, abs_sum / count, 1e-12, "mae with a zero actual");
    assert_close(
        rmse,
        (sq_sum / count).sqrt(),
        1e-12,
        "rmse with a zero actual",
    );
    assert!(mape.is_nan(), "MAPE must be unavailable (NaN), got {mape}");

    // Without a zero actual the MAPE aggregate is unchanged: a full score.
    values[16] = 1.0;
    let scored =
        compute_forecast_backtest(&timestamps, &values, "ar", 2, "expanding", 12, 6, 0, 1).unwrap();
    assert!(scored[scored.len() - 1].is_finite());
}

#[test]
fn backtest_rejects_unknown_model_mode_and_invalid_parameters() {
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..30).map(|t| 10.0 + t as f64).collect();
    assert_eq!(
        compute_forecast_backtest(&timestamps, &values, "holt", 0, "expanding", 12, 6, 0, 1),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_forecast_backtest(&timestamps, &values, "nope", 2, "grow", 12, 6, 0, 1),
        Err(SeriesError::UnknownOption("grow".to_owned()))
    );
    assert_eq!(
        compute_forecast_backtest(&timestamps, &values, "nope", 2, "expanding", 12, 6, 0, 1),
        Err(SeriesError::UnknownOption("nope".to_owned()))
    );
    assert_eq!(
        compute_forecast_backtest(&timestamps, &values, "ar", 2, "expanding", 12, 6, 0, 0),
        Err(SeriesError::InvalidOrder { order: 0 })
    );
    assert_eq!(
        compute_forecast_backtest(
            &timestamps,
            &values,
            "holt_winters_additive",
            2,
            "expanding",
            12,
            6,
            0,
            1
        ),
        Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: 16
        })
    );
}

#[test]
fn backtest_supports_every_documented_model_with_finite_output() {
    let timestamps: Vec<i64> = (0..40).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..40)
        .map(|t| 20.0 + (t % 4) as f64 + 0.1 * t as f64)
        .collect();
    for model in [
        "seasonal_naive",
        "ses",
        "holt",
        "holt_winters_additive",
        "holt_winters_multiplicative",
        "ar",
        "theta",
    ] {
        let first =
            compute_forecast_backtest(&timestamps, &values, model, 4, "expanding", 24, 8, 4, 2)
                .unwrap();
        let second =
            compute_forecast_backtest(&timestamps, &values, model, 4, "expanding", 24, 8, 4, 2)
                .unwrap();
        assert_eq!(first, second, "{model}: deterministic");
        assert!(
            first.iter().all(|value| value.is_finite()),
            "{model}: non-finite output"
        );
        assert_eq!(first.len() % BACKTEST_FOLD_STRIDE, 3, "{model}: layout");
    }
}

#[test]
fn backtest_rejects_a_one_sample_first_fold() {
    // initial_train = 1 is a legal grid, but the SES/Holt cores need two
    // observations; the fold fails with the core's domain error.
    let timestamps: Vec<i64> = (0..6).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..6).map(|i| 5.0 + i as f64).collect();
    for model in ["ses", "holt"] {
        assert_eq!(
            compute_forecast_backtest(&timestamps, &values, model, 1, "expanding", 1, 1, 0, 1),
            Err(SeriesError::InsufficientSamples {
                required: 2,
                actual: 1
            }),
            "{model}"
        );
    }
}

#[test]
fn backtest_rejects_non_positive_values_for_multiplicative_holt_winters() {
    let timestamps: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let mut values: Vec<f64> = (0..30).map(|i| 10.0 + (i % 4) as f64).collect();
    values[3] = 0.0;
    assert_eq!(
        compute_forecast_backtest(
            &timestamps,
            &values,
            "holt_winters_multiplicative",
            2,
            "expanding",
            12,
            6,
            4,
            1
        ),
        Err(SeriesError::NonPositiveValue { index: 3 })
    );
}

#[test]
fn backtest_ar_order_at_or_above_the_training_length_is_rejected() {
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..8).map(|i| 5.0 + (i % 3) as f64).collect();
    // The first origin trains on two samples; an AR(2) needs p + 1.
    let error = compute_forecast_backtest(&timestamps, &values, "ar", 1, "expanding", 2, 1, 0, 2)
        .unwrap_err();
    assert!(
        matches!(error, SeriesError::InsufficientObservations { .. }),
        "{error:?}"
    );
}

#[test]
fn backtest_attributes_theta_decomposition_work_to_the_backtest() {
    // One Theta fold whose classical-decomposition filter visits
    // ((period + 1) * train_n ~ 99,000,000) exceed the shared
    // MAX_SEASONAL_FILTER_VISITS while the whole backtest
    // (3*500 + period + 1 per training sample ~ 250,000,000) stays
    // under MAX_BACKTEST_VISITS: the error must name the backtest
    // export, not the standalone theta_forecast_series.
    let n = 100_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| 10.0 + (i % 13) as f64).collect();
    let initial_train = u32::try_from(n - 2).unwrap();
    let error = compute_forecast_backtest(
        &timestamps,
        &values,
        "theta",
        2,
        "expanding",
        initial_train,
        7,
        1_000,
        1,
    )
    .unwrap_err();
    match error {
        SeriesError::TooMuchWork {
            operation,
            work,
            limit,
        } => {
            assert_eq!(operation, "forecast_backtest_series");
            assert_eq!(limit, MAX_SEASONAL_FILTER_VISITS);
            assert!(work > MAX_SEASONAL_FILTER_VISITS as u128);
        }
        other => panic!("expected decomposition TooMuchWork, got {other:?}"),
    }
}

#[test]
fn forecast_exports_reject_invalid_horizon_order_and_series() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(
        compute_simple_exponential_smoothing_forecast(&timestamps, &values, 0),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_holt_forecast(&timestamps, &values, 0),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &values, 2, 0, "additive"),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 2, 0),
        Err(SeriesError::InvalidHorizon { horizon: 0 })
    );
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 0, 1),
        Err(SeriesError::InvalidOrder { order: 0 })
    );
    // n=10, p=5: 5 regression observations for 6 parameters.
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 5, 1),
        Err(SeriesError::InsufficientObservations {
            observations: 5,
            parameters: 6
        })
    );
    // Orders at/past the series length leave no regression rows.
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, 10, 1),
        Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: 11
        })
    );
    // u32::MAX must give the same domain error, never an
    // ArithmeticOverflow from `order + 1` on a 32-bit target
    // (wasm32 `usize`); the reported parameter count saturates
    // there because u32::MAX + 1 does not fit.
    assert_eq!(
        compute_ar_forecast(&timestamps, &values, u32::MAX, 1),
        Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: usize::try_from(u64::from(u32::MAX) + 1).unwrap_or(usize::MAX),
        })
    );
    // A constant series has collinear AR regressors.
    let constant_timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_ar_forecast(&constant_timestamps, &[4.0; 8], 1, 1),
        Err(SeriesError::SingularDesign)
    );
    // Series structure wins over horizon (validation order).
    assert_eq!(
        compute_holt_forecast(&[0, 0], &[1.0, 2.0], 0),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 0
        })
    );
    assert_eq!(
        compute_seasonal_naive_forecast(&[], &[], 1, 0),
        Err(SeriesError::EmptyInput)
    );
}

#[test]
fn extreme_u32_parameters_are_domain_errors_not_overflows() {
    // Every u32 parameter at its maximum must be rejected by the
    // operation's own domain check (before any allocation sized by
    // it), identically on 64-bit native and 32-bit wasm targets —
    // never an ArithmeticOverflow and never a panic/abort.
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=8).map(f64::from).collect();
    assert_eq!(
        compute_autocorrelation(&timestamps, &values, u32::MAX, false, false, 0.0, true),
        Err(SeriesError::LagTooLarge {
            max_lag: u32::MAX,
            max_allowed: 7
        })
    );
    assert_eq!(
        compute_partial_autocorrelation(&timestamps, &values, u32::MAX, "ywadjusted", 0.0),
        Err(SeriesError::LagTooLarge {
            max_lag: u32::MAX,
            max_allowed: 4
        })
    );
    assert_eq!(
        compute_lag_features(&timestamps, &values, u32::MAX),
        Err(SeriesError::LagTooLarge {
            max_lag: u32::MAX,
            max_allowed: 7
        })
    );
    assert_eq!(
        compute_differenced(&timestamps, &values, u32::MAX),
        Err(SeriesError::LagTooLarge {
            max_lag: u32::MAX,
            max_allowed: 7
        })
    );
    assert_eq!(
        compute_augmented_dickey_fuller(&timestamps, &values, u32::MAX, "c"),
        Err(SeriesError::LagTooLarge {
            max_lag: u32::MAX,
            max_allowed: 2
        })
    );
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &values, u32::MAX, "additive"),
        Err(SeriesError::InvalidPeriod {
            period: u32::MAX,
            observations: 8
        })
    );
    assert_eq!(
        compute_seasonal_naive_forecast(&timestamps, &values, u32::MAX, 2),
        Err(SeriesError::InvalidForecastPeriod {
            period: u32::MAX,
            observations: 8
        })
    );
    assert_eq!(
        compute_holt_winters_forecast(&timestamps, &values, u32::MAX, 2, "additive"),
        Err(SeriesError::InvalidPeriod {
            period: u32::MAX,
            observations: 8
        })
    );
    assert_eq!(
        compute_simple_exponential_smoothing_forecast(&timestamps, &values, u32::MAX),
        Err(SeriesError::TooManyForecasts {
            horizon: u32::MAX,
            limit: MAX_FORECAST_POINTS
        })
    );
    assert_eq!(
        compute_holt_forecast(&timestamps, &values, u32::MAX),
        Err(SeriesError::TooManyForecasts {
            horizon: u32::MAX,
            limit: MAX_FORECAST_POINTS
        })
    );
}

#[test]
fn extreme_timestamps_and_values_error_or_stay_finite() {
    // Full-range i64 anchors/windows are handled in i128: draining
    // answers are errors or exact finite results, never wraps.
    let timestamps = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    let values = [-1e308, 1e308, 0.0, 1.0, -1.0, 1e308, -1e308];
    assert_eq!(
        compute_largest_gap_ms(&[i64::MIN, i64::MAX]),
        Err(SeriesError::ArithmeticOverflow)
    );
    assert_eq!(
        compute_downsample(&timestamps, &values, i64::MIN, i64::MAX, 1, "mean"),
        Err(SeriesError::TooManyPoints {
            count: u128::from(u64::MAX),
            limit: MAX_RESAMPLED_POINTS
        })
    );
    // Interpolating across the full-range span refuses the gap
    // instead of wrapping the millisecond difference (the i128
    // gap 2^64 - 1 is reported exactly).
    assert_eq!(
        compute_upsample_linear(
            &[i64::MIN, i64::MAX],
            &[-1e308, 1e308],
            i64::MIN,
            i64::MAX,
            i64::MAX,
            0
        ),
        Err(SeriesError::GapTooLarge {
            index: 1,
            gap_ms: u128::from(u64::MAX) as i128,
            max_gap_ms: 0
        })
    );
    // A trailing window anchored at i64::MIN with the widest
    // window holds only its anchor (the i128 lower bound cannot
    // underflow); the full extreme series stays finite for the
    // mean but its rolling population moments overflow.
    assert_eq!(
        compute_rolling_mean(&timestamps[..1], &values[..1], i64::MAX),
        Ok(vec![-1e308])
    );
    assert_eq!(
        compute_rolling_std(&[i64::MIN, i64::MAX], &[-1e308, 1e308], i64::MAX),
        Ok(vec![0.0, 0.0])
    );
    let means = compute_rolling_mean(&timestamps, &values, i64::MAX)
        .unwrap_or_else(|err| panic!("rolling mean at extremes failed: {err}"));
    assert_eq!(means.len(), timestamps.len());
    assert!(means.iter().all(|value| value.is_finite()));
    assert_eq!(means[0], -1e308);
    assert_eq!(means[2], 5e307);
    assert_eq!(means[6], 0.0);
    // The population moments over opposite extremes overflow
    // their centred-scaled sums and error atomically.
    assert_eq!(
        compute_rolling_std(&timestamps, &values, i64::MAX),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn exported_wrappers_delegate_on_valid_native_inputs() {
    // The coverage audit (docs/coverage-report.md) found the
    // `#[wasm_bindgen]` wrappers were never called by the native
    // suite: the boundary sweep's native impl mirrors them via
    // `compute_*` because their error paths construct a `JsValue`
    // through a WASM extern and cannot run natively. Valid inputs
    // take only the Ok path, which constructs no `JsValue`, so the
    // wrappers delegate natively; wrapper error paths stay covered
    // by `wasm_tests` under `wasm-pack test --node`.
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(
        placeholder_summary(&timestamps, &values, "summary"),
        Ok("count=8;start_ms=0;end_ms=7000;mean=4.500000;min=1.000000;max=8.000000".to_string())
    );
    assert_eq!(
        placeholder_summary(&timestamps, &values, "mean"),
        Ok("mean=4.500000".to_string())
    );
    assert_eq!(placeholder_mean(vec![1.0, 2.0, 3.0, 4.0]), Ok(2.5));
    assert_eq!(
        placeholder_count_in_window(&timestamps, 1_000, 3_000),
        Ok(2)
    );
    assert_eq!(largest_gap_ms(&timestamps), Ok(1_000));
    assert_eq!(count_gaps_over_ms(&timestamps, 999), Ok(7));
    assert_eq!(
        rolling_mean_series(&timestamps, &values, 2_000),
        Ok(vec![1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    );
    assert_eq!(
        downsample_series(&timestamps, &values, 0, 8_000, 2_000, "mean"),
        Ok(vec![1.5, 3.5, 5.5, 7.5])
    );
    assert_eq!(
        upsample_series_linear(&timestamps, &values, 0, 3_000, 1_000, 1_000),
        Ok(vec![1.0, 2.0, 3.0])
    );
    let stats = descriptive_stats_series(&timestamps, &values, 0, false).unwrap();
    assert_eq!(stats.len(), 8);
    assert_eq!(stats[0], 8.0);
    assert_eq!(stats[4], 4.5);
    let rolling_std = rolling_std_series(&timestamps, &values, 2_000).unwrap();
    assert_eq!(rolling_std.len(), 8);
    assert_eq!(rolling_std[0], 0.0);
    let autocorrelation =
        autocorrelation_series(&timestamps, &values, 2, false, false, 0.0, true).unwrap();
    assert_eq!(autocorrelation.len(), 3);
    assert_eq!(autocorrelation[0], 1.0);
    assert_eq!(
        partial_autocorrelation_series(&timestamps, &values, 2, "ywadjusted", 0.0)
            .map(|pacf| pacf.len()),
        Ok(3)
    );
    // ADF needs a non-perfect-fit series (the literal series from
    // `adf_matches_statsmodels_for_each_regression`).
    let adf_values: Vec<f64> = vec![
        3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2, 6.9,
        7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
    ];
    let adf_timestamps: Vec<i64> = (0..adf_values.len() as i64).map(|i| i * 1_000).collect();
    let adf =
        augmented_dickey_fuller_series(&adf_timestamps, &adf_values, 0, "c", "", &[], 0).unwrap();
    assert_eq!(adf.len(), 6);
    assert_eq!(adf[5], 0.0); // used_lag = the explicit max_lag
    let kpss = kpss_test_series(&adf_timestamps, &adf_values, "c", "", 0).unwrap();
    assert_eq!(kpss.len(), 7);
    assert!(kpss.iter().all(|value| value.is_finite()));
    let pp = phillips_perron_series(&adf_timestamps, &adf_values, "c", "", 0).unwrap();
    assert_eq!(pp.len(), 7);
    assert!(pp.iter().all(|value| value.is_finite()));
    assert!(adf.iter().all(|value| value.is_finite()));
    // Period 2 (even): trend length 8 - 3 + 1 = 6, so the flat
    // output is seasonal (8) + trend (6) + resid (6).
    assert_eq!(
        seasonal_decompose_series(&timestamps, &values, 2, "additive", true, "0", "UTC")
            .map(|flat| flat.len()),
        Ok(20)
    );
    // STL returns full-length components: seasonal + trend + resid.
    assert_eq!(
        stl_decompose_series(&timestamps, &values, 2, 0, 0, 0, false, 0, 0).map(|flat| flat.len()),
        Ok(24)
    );
    assert_eq!(
        lag_features_series(&timestamps, &values, 2),
        Ok(vec![
            2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0, 6.0
        ])
    );
    assert_eq!(
        differenced_series(&timestamps, &values, 1),
        Ok(vec![1.0; 7])
    );
    assert_eq!(
        rolling_features_series(&timestamps, &values, 2_000).map(|rows| rows.len()),
        Ok(56)
    );
    assert_eq!(
        rolling_mean_window_series(&timestamps, &values, "trailing_count", 3, 3),
        Ok(vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    );
    assert_eq!(
        rolling_std_window_series(&timestamps, &values, "centred", 3, 3).map(|stds| stds.len()),
        Ok(6)
    );
    assert_eq!(
        rolling_features_window_series(&timestamps, &values, "forward", 4, 4)
            .map(|rows| rows.len()),
        Ok(35)
    );
    let ewma = ewma_series(&timestamps, &values, "span", 3.0, true).unwrap();
    assert_eq!(ewma.len(), 8);
    assert_eq!(ewma[0], 1.0);
    assert!(ewma.iter().all(|value| value.is_finite()));
    let ewma_std = ewma_std_series(&timestamps, &values, "halflife", 2.0, false).unwrap();
    assert_eq!(ewma_std.len(), 8);
    assert_eq!(ewma_std[0], 0.0);
    assert!(ewma_std
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    let fft = dominant_fft_series(&timestamps, &values).unwrap();
    assert_eq!(fft.len(), 4);
    assert_eq!(fft[0], 8.0);
    assert_eq!(fft[2], 1.0);
    let selection = feature_selection_series(
        &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0],
        &[1.0, 2.0, 3.0, 4.0],
        2,
        "pearson",
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_close_slice(
        &selection,
        &[1.0, 1.0, 0.0, 1.0],
        1e-12,
        "feature selection",
    );
    // Multi-entry wrapper flattens `[scores, ranking(as f64)]` the
    // same way (temperature/wind/humidity ticket shape).
    #[rustfmt::skip]
    let multi = multi_series_feature_selection_series(
        &[
            10.0, 10.0, 50.0,
            20.0, 30.0, 40.0,
            30.0, 20.0, 30.0,
            40.0, 50.0, 20.0,
            50.0, 40.0, 10.0,
        ],
        3,
        0,
        "pearson",
    )
    .unwrap();
    assert_eq!(multi.len(), 4);
    assert_close(multi[0], 0.8, 1e-12, "multi wind score");
    assert_eq!(&multi[2..], &[2.0, 1.0]);
    // Forecast wrappers flatten `[forecasts (2), mae, rmse, mape]`;
    // on the linear series every model continues `[9, 10]` except
    // SES (flat level 8) and seasonal-naive (repeats `[7, 8]`).
    let seasonal_naive = seasonal_naive_forecast_series(&timestamps, &values, 2, 2).unwrap();
    assert_eq!(&seasonal_naive[..2], &[7.0, 8.0]);
    let ses = simple_exponential_smoothing_forecast_series(&timestamps, &values, 2).unwrap();
    assert_eq!(&ses[..2], &[8.0, 8.0]);
    let holt = holt_forecast_series(&timestamps, &values, 2).unwrap();
    assert_eq!(&holt[..2], &[9.0, 10.0]);
    let holt_winters =
        holt_winters_forecast_series(&timestamps, &values, 2, 2, "additive").unwrap();
    assert_eq!(&holt_winters[..2], &[9.0, 10.0]);
    let ar = ar_forecast_series(&timestamps, &values, 1, 2).unwrap();
    assert_eq!(&ar[..2], &[9.0, 10.0]);
    // §10.12 options wrappers delegate the same way (selected
    // order/period appended for the discrete-choice models).
    let naive_options = seasonal_naive_forecast_options_series(
        &timestamps,
        &values,
        2,
        2,
        "BIC",
        &[2],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(&naive_options[..2], &[7.0, 8.0]);
    assert_eq!(naive_options.len(), 2 + 4);
    assert_eq!(naive_options[5], 2.0);
    let ses_options = simple_exponential_smoothing_forecast_options_series(
        &timestamps,
        &values,
        2,
        "log",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(ses_options.len(), 2 + 3);
    assert!(ses_options.iter().all(|value| value.is_finite()));
    let holt_options = holt_forecast_options_series(
        &timestamps,
        &values,
        2,
        true,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(holt_options.len(), 2 + 3);
    assert!(holt_options[0] > 8.0 && holt_options[0] < 9.0);
    let hw_options = holt_winters_forecast_options_series(
        &timestamps,
        &values,
        2,
        2,
        "additive",
        true,
        "",
        &[],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap();
    assert_eq!(hw_options.len(), 2 + 4);
    assert_eq!(hw_options[5], 2.0);
    // Explicit-order path here: an AIC search on this perfect line
    // hits singular higher-order designs (collinear lags), whose
    // error path constructs a `JsValue` and cannot run natively;
    // the search itself is covered at the compute layer above.
    let ar_options = ar_forecast_options_series(
        &timestamps,
        &values,
        1,
        2,
        "",
        0,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap();
    assert_eq!(ar_options.len(), 2 + 4);
    assert_eq!(ar_options[5], 1.0);
    // §10.11 expanded-feature wrappers delegate the same way.
    let lag_lead = lag_lead_features_series(&timestamps, &values, &[2, 1], &[1]).unwrap();
    assert_eq!(lag_lead.len(), 15);
    assert_eq!(&lag_lead[..3], &[1.0, 2.0, 4.0]);
    assert_eq!(
        calendar_features_series(&[0], "hour,dayofweek", "UTC"),
        Ok(vec![0.0, 3.0])
    );
    let scaled = scale_matrix_series(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0], 2, "standard").unwrap();
    assert_eq!(scaled.len(), 2);
    assert!(scaled.iter().all(|value| value.is_finite()));
    assert_eq!(
        one_hot_encode_series(&[0.0, 1.0, 1.0, 1.0, 0.0, 2.0], &[1.0, 2.0], 2),
        Ok(vec![0.0, 1.0, 0.0, 1.0])
    );
    assert_eq!(
        rolling_features_selected_series(&timestamps, &values, 2_000, "median,mean")
            .map(|rows| rows.len()),
        Ok(16)
    );
    assert_eq!(
        rolling_features_window_selected_series(
            &timestamps,
            &values,
            "trailing_count",
            2,
            2,
            "max,mean"
        )
        .map(|rows| rows.len()),
        Ok(14)
    );
    let welch =
        welch_psd_series(&timestamps, &values, 1.0, "hann", 4, 2, "density", false).unwrap();
    assert_eq!(welch.len(), 6);
    assert!(welch.iter().all(|value| value.is_finite()));
    let spectrogram =
        spectrogram_series(&timestamps, &values, 1.0, "hann", 4, 2, "density", false).unwrap();
    assert_eq!(spectrogram.len(), 15);
    assert!(spectrogram.iter().all(|value| value.is_finite()));
    let windowed = dominant_windowed_fft_series(&timestamps, &values, "hann", false).unwrap();
    assert_eq!(windowed.len(), 6);
    assert!(windowed.iter().all(|value| value.is_finite()));
    for flat in [&seasonal_naive, &ses, &holt, &holt_winters, &ar] {
        assert_eq!(flat.len(), 5);
        assert!(flat.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn private_helper_guards_reject_invalid_invariants() {
    // Direct invariants the public boundary normally prevents by
    // validation; the helpers still reject them rather than panic
    // or emit non-finite results (coverage-audit triage).
    assert_eq!(
        min_value(&[f64::INFINITY, f64::INFINITY]),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        max_value(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_population_moments(&[]),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        aggregate_slice(&[], Aggregation::Mean, 10, 20),
        Err(SeriesError::EmptyWindow {
            start_ms: 10,
            end_ms: 20
        })
    );
    assert_eq!(
        autocovariance_sums_fft(&[], 0),
        Err(SeriesError::ArithmeticOverflow)
    );
    assert_eq!(
        autocovariance_sums_fft(&[1.0, 2.0], 2),
        Err(SeriesError::ArithmeticOverflow)
    );
    assert_eq!(
        fft_pow2(&mut [], false),
        Err(SeriesError::ArithmeticOverflow)
    );
    assert_eq!(
        fft_pow2(&mut [Complex::ZERO; 3], false),
        Err(SeriesError::ArithmeticOverflow)
    );
    assert!(matches!(
        fft_power_spectrum(&[]),
        Err(SeriesError::EmptyInput)
    ));
    assert_eq!(
        compute_training_metrics(&[1.0], &[1.0, 2.0], 0),
        Err(SeriesError::ArithmeticOverflow)
    );
    assert_eq!(
        holt_initial_state(&[42.0]),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1
        })
    );
    let objective = |_: &[f64]| 7.0;
    assert_eq!(nelder_mead(&objective, &[], 1.0, 10), (Vec::new(), 7.0));
    // A collecting runner whose core prediction overflows
    // propagates the core error instead of emitting infinities.
    assert_eq!(
        holt_run(&[1.0, 2.0], 0.5, 0.5, 1e308, 1e308),
        Err(SeriesError::NonFiniteResult)
    );
    // Window helpers reject centred values that overflow when the
    // caller-supplied scale is inconsistent with the window (the
    // production caller derives the scale from the window itself,
    // which keeps every centred value in [-2, 2]).
    let params = WindowCentredParams {
        shift: 0.0,
        scale: f64::from_bits(1),
        mean_scaled: 0.0,
        sum: 0.0,
        min: 0.0,
        max: 0.0,
    };
    assert_eq!(
        rolling_window_std_and_autocorrelation(&[1.0, 2.0], &params),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        rolling_window_slope(&[0, 1_000], &[1.0, 2.0], &params),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn special_functions_handle_extreme_arguments() {
    assert_eq!(gamma_q_half(f64::INFINITY), 0.0);
    assert!(normal_cdf(f64::NAN).is_nan());
    // MacKinnon bounds: beyond the response-surface range the
    // p-value saturates at exactly 1 / 0 (statsmodels behaviour).
    let tables = mackinnon_tables(AdfRegression::Constant);
    assert_eq!(mackinnon_p_value(tables.upper_bound + 1.0, &tables), 1.0);
    assert_eq!(mackinnon_p_value(tables.lower_bound - 1.0, &tables), 0.0);
}

#[test]
fn pacf_rejects_singular_perfectly_alternating_series() {
    // [0, 1, 0, 1, ...] is exactly predictable at lag 1, so the
    // Levinson-Durbin residual variance sigma is exactly zero and
    // the lag-2 recursion would divide by it.
    let timestamps: Vec<i64> = (0..6).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_partial_autocorrelation(
            &timestamps,
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            2,
            "ywadjusted",
            0.0
        ),
        Err(SeriesError::SingularDesign)
    );
}

#[test]
fn least_squares_qr_rejects_non_finite_response_energy() {
    // The design column is tame, but the response squares overflow
    // f64: the QR sweep must error before rotating infinities.
    let mut augmented = vec![1.0, 1e200, 1.0, 1e200];
    assert_eq!(
        least_squares_qr(&mut augmented, 2, 1, false),
        Err(SeriesError::NonFiniteResult)
    );
    // Reflector overflow: a single 1.2e154 entry squares to a
    // finite 1.44e308 (passing the column-norm check), but the
    // reflector's first entry doubles to 2.4e154, whose square
    // overflows.
    let mut augmented = vec![1.2e154, 0.0, 0.0, 0.0];
    assert_eq!(
        least_squares_qr(&mut augmented, 2, 1, false),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn seasonal_multiplicative_rejects_underflowed_trend_and_seasonal() {
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    // The smallest positive subnormal: every weighted trend term
    // (0.25 / 0.5 * 5e-324) underflows to 0.0, so the trend is a
    // genuine zero divisor for the detrending ratio.
    let tiny = f64::from_bits(1);
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &[tiny; 8], 2, "multiplicative"),
        Err(SeriesError::ZeroDivisor)
    );
    // Alternating subnormal / huge values: the trend stays huge
    // and finite, but the tiny phase's detrended ratios underflow
    // to an exactly zero seasonal index, which the residual
    // division must reject.
    let alternating: Vec<f64> = (0..8)
        .map(|i| if i % 2 == 0 { tiny } else { 1e308 })
        .collect();
    assert_eq!(
        compute_seasonal_decomposition(&timestamps, &alternating, 2, "multiplicative"),
        Err(SeriesError::ZeroDivisor)
    );
}

#[test]
fn holt_winters_initial_state_rejects_zero_base_and_zero_seasonal_mean() {
    // Period 2, means 2 then 10: trend 4, level -4, so the first
    // trend base (level + trend) is exactly 0.
    assert_eq!(
        holt_winters_initial_state(&[2.0, 2.0, 10.0, 10.0], 2, SeasonalModel::Multiplicative),
        Err(SeriesError::ZeroDivisor)
    );
    // Period 2, means 3 then 39: bases -6 and 12 give seasonal
    // indices -1/3 and +1/3, whose mean is exactly 0.
    assert_eq!(
        holt_winters_initial_state(&[2.0, 4.0, 39.0, 39.0], 2, SeasonalModel::Multiplicative),
        Err(SeriesError::ZeroDivisor)
    );
}

#[test]
fn holt_winters_initial_state_rejects_second_period_mean_overflow() {
    // First period mean is fine (2.0); the second period's raw sum
    // overflows in compute_mean, so the initial state has no trend.
    assert_eq!(
        holt_winters_initial_state(
            &[1.0, 2.0, 3.0, 1.0e308, 1.0e308, 0.0],
            3,
            SeasonalModel::Additive,
        ),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn streaming_sse_objectives_return_infinity_for_extreme_states() {
    // Opposite-extreme states make the SSE error / total overflow
    // (or the core prediction itself non-finite); every failure
    // mode maps to +infinity so Nelder-Mead simply avoids the point.
    assert_eq!(
        holt_sse(&[1e308, -1e308, 1e308], 0.5, 0.5, 0.0, 0.0),
        f64::INFINITY
    );
    assert_eq!(
        holt_sse(&[1e308, 1e308], 0.5, 0.5, -1e308, 0.0),
        f64::INFINITY
    );
    // Alpha 0 keeps the level at -1e308 through the first
    // observation, so the second error (-1e308 - 1e308) itself
    // overflows to a non-finite error term.
    assert_eq!(
        holt_sse(&[0.0, 1e308], 0.0, 0.0, -1e308, 0.0),
        f64::INFINITY
    );
    assert_eq!(holt_sse(&[1.0, 2.0], 0.5, 0.5, 1e308, 1e308), f64::INFINITY);
    let initial = HoltWintersInitialState {
        level: -1e308,
        trend: 0.0,
        seasonal: vec![1.0, 1.0],
    };
    let mut scratch = vec![0.0; 2];
    assert_eq!(
        holt_winters_sse(
            &[1e308, 1e308, 1e308, 1e308],
            2,
            SeasonalModel::Additive,
            0.5,
            0.5,
            0.5,
            &initial,
            &mut scratch
        ),
        f64::INFINITY
    );
}

#[test]
fn holt_winters_multiplicative_rejects_nonpositive_base_in_run() {
    // Growing then repeating pattern: the initial trend line
    // crosses zero inside the run, leaving the positive
    // multiplicative domain (`NonFiniteResult`, not a forecast).
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_holt_winters_forecast(
            &timestamps,
            &[1.0, 2.0, 10.0, 20.0, 1.0, 2.0, 10.0, 20.0],
            2,
            2,
            "multiplicative"
        ),
        Err(SeriesError::NonFiniteResult)
    );
}

fn epoch_of(text: &str) -> i64 {
    compute_iso_timestamp_to_epoch_ms(text).unwrap()
}

#[test]
fn civil_from_days_round_trips_known_dates() {
    assert_eq!(days_from_civil(1970, 1, 1), 0);
    assert_eq!(epoch_of("1949-01-01"), -662_688_000_000);
    assert_eq!(epoch_of("1970-01-01"), 0);
    assert_eq!(epoch_of("2000-02-29"), 951_782_400_000);
    assert_eq!(civil_from_days(0), (1970, 1, 1));
    for (year, month, day) in [
        (1700_i128, 1_u32, 1_u32),
        (1900, 3, 1),
        (2024, 2, 29),
        (1969, 12, 31),
        (0, 1, 1),
        (9999, 12, 31),
    ] {
        assert_eq!(
            civil_from_days(days_from_civil(year, month, day)),
            (year, month, day),
            "round-trip {year}-{month}-{day}"
        );
    }
    // 1900 is not a leap year, 2000 is.
    assert_eq!(days_in_month(1900, 2), 28);
    assert_eq!(days_in_month(2000, 2), 29);
    assert_eq!(weekday_from_days(0), 3); // Thursday
}

#[test]
fn iso_timestamp_parsing_offsets_fractions_and_rejections() {
    assert_eq!(epoch_of("1970-01-01T00:00:00Z"), 0);
    assert_eq!(epoch_of("1970-01-01 01:00"), 3_600_000);
    assert_eq!(epoch_of("1970-01-01T05:30:00+05:30"), 0);
    assert_eq!(epoch_of("1970-01-01T00:00:00.5Z"), 500);
    assert_eq!(epoch_of("1969-12-31T23:59:59.999Z"), -1);
    for bad in [
        "2023-02-29",
        "2024-13-01",
        "2024-01-32",
        "2024-01-01T24:00",
        "2024-01-01T12:60",
        "2024-01-01T12:00:00.0001",
        "2024/01/01",
        "not-a-date",
        "",
    ] {
        let error = compute_iso_timestamp_to_epoch_ms(bad).unwrap_err();
        assert!(
            matches!(error, SeriesError::InvalidDateTime { .. }),
            "{bad:?} -> {error}"
        );
    }
    // Leap seconds are rejected outright (POSIX epoch-ms has no
    // distinct value for :60), never smeared or clamped.
    let leap = compute_iso_timestamp_to_epoch_ms("2016-12-31T23:59:60Z").unwrap_err();
    assert!(leap.to_string().contains("leap second"), "{leap}");
    assert_eq!(leap.code(), "INVALID_DATE_TIME");
}

#[test]
fn zoned_timestamp_dst_gap_overlap_and_offsets() {
    // Winter EST is UTC-5, summer EDT is UTC-4.
    assert_eq!(
        compute_zoned_timestamp_to_epoch_ms("2024-01-15T12:00:00", "America/New_York").unwrap(),
        epoch_of("2024-01-15T17:00:00Z")
    );
    assert_eq!(
        compute_zoned_timestamp_to_epoch_ms("2024-07-15T12:00:00", "America/New_York").unwrap(),
        epoch_of("2024-07-15T16:00:00Z")
    );
    // London summer BST is UTC+1.
    assert_eq!(
        compute_zoned_timestamp_to_epoch_ms("2024-07-15T12:00:00", "Europe/London").unwrap(),
        epoch_of("2024-07-15T11:00:00Z")
    );
    // Spring-forward gap and fall-back repeated hour are errors.
    let gap =
        compute_zoned_timestamp_to_epoch_ms("2024-03-10T02:30:00", "America/New_York").unwrap_err();
    assert_eq!(
        gap,
        SeriesError::NonexistentLocalTime {
            input: "2024-03-10T02:30:00".to_owned()
        }
    );
    let overlap =
        compute_zoned_timestamp_to_epoch_ms("2024-11-03T01:30:00", "America/New_York").unwrap_err();
    assert_eq!(
        overlap,
        SeriesError::AmbiguousLocalTime {
            input: "2024-11-03T01:30:00".to_owned()
        }
    );
    // Offset-bearing text is not zoned input.
    let offset = compute_zoned_timestamp_to_epoch_ms("2024-01-15T12:00:00Z", "America/New_York")
        .unwrap_err();
    assert!(
        matches!(offset, SeriesError::InvalidDateTime { .. }),
        "{offset}"
    );
    // Unknown IANA names are never guessed at (no tz database).
    let zone =
        compute_zoned_timestamp_to_epoch_ms("2024-01-15T12:00:00", "Asia/Tokyo").unwrap_err();
    assert_eq!(zone.code(), "UNKNOWN_TIME_ZONE");
    // Pre-2007 New York local times are outside the supported era.
    let era =
        compute_zoned_timestamp_to_epoch_ms("2000-01-15T12:00:00", "America/New_York").unwrap_err();
    assert!(era.to_string().contains("supported DST era"), "{era}");
}

#[test]
fn epoch_ms_formats_back_with_dst_offset() {
    assert_eq!(
        compute_epoch_ms_to_iso_timestamp(0, "UTC").unwrap(),
        "1970-01-01T00:00:00Z"
    );
    assert_eq!(
        compute_epoch_ms_to_iso_timestamp(0, "+05:30").unwrap(),
        "1970-01-01T05:30:00+05:30"
    );
    // London springs forward 2024-03-31 01:00 UTC: 01:30 UTC is 02:30 BST.
    assert_eq!(
        compute_epoch_ms_to_iso_timestamp(epoch_of("2024-03-31T01:30:00Z"), "Europe/London")
            .unwrap(),
        "2024-03-31T02:30:00+01:00"
    );
    // New York falls back 2024-11-03 06:00 UTC: 06:30 UTC is 01:30 EST.
    assert_eq!(
        compute_epoch_ms_to_iso_timestamp(epoch_of("2024-11-03T06:30:00Z"), "America/New_York")
            .unwrap(),
        "2024-11-03T01:30:00-05:00"
    );
    assert_eq!(
        compute_epoch_ms_to_iso_timestamp(1_500, "UTC").unwrap(),
        "1970-01-01T00:00:01.500Z"
    );
}

#[test]
fn infer_frequency_labels_calendar_and_fixed_patterns() {
    let monthly = [
        epoch_of("1949-01-01"),
        epoch_of("1949-02-01"),
        epoch_of("1949-03-01"),
    ];
    assert_eq!(compute_infer_frequency(&monthly, "UTC").unwrap(), "MS");
    let yearly = [
        epoch_of("2023-01-01"),
        epoch_of("2024-01-01"),
        epoch_of("2025-01-01"),
    ];
    assert_eq!(compute_infer_frequency(&yearly, "UTC").unwrap(), "YS-JAN");
    let month_end = [
        epoch_of("2024-01-31"),
        epoch_of("2024-02-29"),
        epoch_of("2024-03-31"),
    ];
    assert_eq!(compute_infer_frequency(&month_end, "UTC").unwrap(), "ME");
    let daily = [
        epoch_of("2024-01-01"),
        epoch_of("2024-01-02"),
        epoch_of("2024-01-03"),
    ];
    assert_eq!(compute_infer_frequency(&daily, "UTC").unwrap(), "D");
    // 2024-01-01 is a Monday; Mondays are weekly, not 5B.
    let weekly = [
        epoch_of("2024-01-01"),
        epoch_of("2024-01-08"),
        epoch_of("2024-01-15"),
    ];
    assert_eq!(compute_infer_frequency(&weekly, "UTC").unwrap(), "W-MON");
    // Thu/Fri/Mon/Tue crosses a weekend: business days.
    let business = [
        epoch_of("2024-03-07"),
        epoch_of("2024-03-08"),
        epoch_of("2024-03-11"),
        epoch_of("2024-03-12"),
    ];
    assert_eq!(compute_infer_frequency(&business, "UTC").unwrap(), "B");
    assert_eq!(
        compute_infer_frequency(&[0, 3_600_000, 7_200_000], "UTC").unwrap(),
        "h"
    );
    assert_eq!(
        compute_infer_frequency(&[0, 900_000, 1_800_000], "UTC").unwrap(),
        "15min"
    );
    assert_eq!(
        compute_infer_frequency(&[0, 15 * 86_400_000, 30 * 86_400_000], "UTC").unwrap(),
        "15D"
    );
}

#[test]
fn calendar_sine_matches_sin_pi_over_day_week_month_and_year() {
    // Day (UTC): 2024-01-15 at 00/06/12/18:00 and the next midnight
    // are sin(0), sin(pi/4), sin(pi/2), sin(3pi/4), sin(0) again.
    let day_ts = [
        1_705_276_800_000_i64,
        1_705_298_400_000,
        1_705_320_000_000,
        1_705_341_600_000,
        1_705_363_200_000,
    ];
    let day = compute_calendar_sine(&day_ts, "day", "UTC").unwrap();
    assert_close_slice(
        &day,
        &[
            0.0,
            core::f64::consts::FRAC_1_SQRT_2,
            1.0,
            core::f64::consts::FRAC_1_SQRT_2,
            0.0,
        ],
        1e-12,
        "day sine",
    );
    // Week (Monday-start, UTC): Monday 2024-01-15, Wednesday (2/7),
    // Thursday noon (3.5/7, the peak), next Monday (0 again).
    let week_ts = [
        1_705_276_800_000_i64,
        1_705_449_600_000,
        1_705_579_200_000,
        1_705_881_600_000,
    ];
    let week = compute_calendar_sine(&week_ts, "week", "UTC").unwrap();
    assert_close_slice(
        &week,
        &[0.0, 0.781_831_482_468_029_8, 1.0, 0.0],
        1e-12,
        "week sine",
    );
    // Month (UTC): 2024-01-16 is 15/31 through January; 2024-02-15
    // is 14/29 through leap February; 2024-03-01 restarts at 0.
    let month_ts = [1_705_363_200_000_i64, 1_707_955_200_000, 1_709_251_200_000];
    let month = compute_calendar_sine(&month_ts, "month", "UTC").unwrap();
    assert_close_slice(
        &month,
        &[0.998_716_507_171_052_8, 0.998_533_413_851_123_8, 0.0],
        1e-12,
        "month sine",
    );
    // Year (UTC, leap 2024): 2024-07-02 is 183/366 — exactly
    // mid-year — through the year; 2025-01-01 restarts at 0.
    let year_ts = [1_704_067_200_000_i64, 1_719_878_400_000, 1_735_689_600_000];
    let year = compute_calendar_sine(&year_ts, "year", "UTC").unwrap();
    assert_close_slice(&year, &[0.0, 1.0, 0.0], 1e-12, "year sine");
    // Sampling exactly on period starts is the constant-zero series
    // (monthly midnights under "day") — finite outputs, and
    // downstream selection rejects it as constant like any other.
    let monthly = [1_704_067_200_000_i64, 1_706_745_600_000, 1_709_251_200_000];
    assert_eq!(
        compute_calendar_sine(&monthly, "day", "UTC").unwrap(),
        vec![0.0, 0.0, 0.0]
    );
}

#[test]
fn calendar_sine_uses_zone_local_periods_across_dst() {
    // America/New_York spring-forward day 2024-03-10 is 23 epoch
    // hours: local 03:00 EDT is 2/23 through the local day (not
    // 3/24) and local noon is 11/23 — the wall-clock fraction and
    // the epoch fraction differ, and the contract is epoch-based.
    let timestamps = [
        1_710_046_800_000_i64,
        1_710_054_000_000,
        1_710_086_400_000,
        1_710_129_600_000,
    ];
    let sine = compute_calendar_sine(&timestamps, "day", "America/New_York").unwrap();
    assert_close_slice(
        &sine,
        &[0.0, 0.269_796_771_157_024_3, 0.997_668_769_190_539_2, 0.0],
        1e-12,
        "DST day sine",
    );
    // The same instants in UTC are a different (ordinary) day
    // fraction, proving the zone argument is consulted.
    let utc = compute_calendar_sine(&timestamps, "day", "UTC").unwrap();
    assert!(
        (utc[2] - sine[2]).abs() > 0.01,
        "UTC and New-York day sines must differ on the DST day: {utc:?} vs {sine:?}"
    );
}

#[test]
fn calendar_sine_rejects_bad_period_zone_and_axis() {
    let timestamps = [1_705_276_800_000_i64, 1_705_298_400_000];
    assert_eq!(
        compute_calendar_sine(&timestamps, "hour", "UTC"),
        Err(SeriesError::UnknownCalendarPeriod("hour".to_owned()))
    );
    assert_eq!(
        compute_calendar_sine(&timestamps, "", "UTC"),
        Err(SeriesError::UnknownCalendarPeriod(String::new()))
    );
    assert_eq!(
        compute_calendar_sine(&timestamps, "Day", "UTC"),
        Err(SeriesError::UnknownCalendarPeriod("Day".to_owned()))
    );
    assert_eq!(
        compute_calendar_sine(&timestamps, "day", "Asia/Tokyo"),
        Err(SeriesError::UnknownTimeZone("Asia/Tokyo".to_owned()))
    );
    // Deterministic precedence: axis, then zone, then period.
    assert_eq!(
        compute_calendar_sine(&timestamps, "hour", "Asia/Tokyo"),
        Err(SeriesError::UnknownTimeZone("Asia/Tokyo".to_owned()))
    );
    assert_eq!(
        compute_calendar_sine(&[], "day", "UTC"),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_calendar_sine(&[timestamps[0], timestamps[0]], "day", "UTC"),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: timestamps[0],
        })
    );
    assert!(matches!(
        compute_calendar_sine(&[timestamps[1], timestamps[0]], "day", "UTC"),
        Err(SeriesError::UnsortedTimestamp { .. })
    ));
    // Trimmed spellings are accepted (crate-wide option rule), and a
    // fixed offset zone shifts the day fraction accordingly.
    assert!(compute_calendar_sine(&timestamps, " day ", " UTC ").is_ok());
    let shifted = compute_calendar_sine(&timestamps, "day", "+06:00").unwrap();
    assert_close(
        shifted[0],
        core::f64::consts::FRAC_1_SQRT_2,
        1e-12,
        "offset-zone sine",
    );
}

#[test]
fn infer_frequency_rejects_irregular_short_and_unknown_zone() {
    // A missing month is irregular here (pandas agrees), even though
    // the resampling lattice below can still be inferred.
    let gappy = [
        epoch_of("2024-01-01"),
        epoch_of("2024-02-01"),
        epoch_of("2024-04-01"),
    ];
    let error = compute_infer_frequency(&gappy, "UTC").unwrap_err();
    assert_eq!(error.code(), "IRREGULAR_FREQUENCY", "{error}");
    assert!(matches!(error, SeriesError::IrregularFrequency { .. }));
    let irregular = [
        epoch_of("2024-01-01"),
        epoch_of("2024-01-15"),
        epoch_of("2024-02-01"),
    ];
    let error = compute_infer_frequency(&irregular, "UTC").unwrap_err();
    assert!(
        matches!(error, SeriesError::IrregularFrequency { .. }),
        "{error}"
    );
    let short = compute_infer_frequency(&[0, 1_000], "UTC").unwrap_err();
    assert_eq!(
        short,
        SeriesError::InsufficientSamples {
            required: 3,
            actual: 2
        }
    );
    let zone = compute_infer_frequency(&gappy, "Mars/Olympus").unwrap_err();
    assert_eq!(zone.code(), "UNKNOWN_TIME_ZONE");
    // Structural axis errors win over zone errors (validation order).
    let dup = compute_infer_frequency(&[0, 0, 1], "Mars/Olympus").unwrap_err();
    assert!(
        matches!(dup, SeriesError::DuplicateTimestamp { .. }),
        "{dup}"
    );
}

#[test]
fn has_regular_grid_gate_distinguishes_complete_from_gappy() {
    let complete = [
        epoch_of("2024-01-01"),
        epoch_of("2024-02-01"),
        epoch_of("2024-03-01"),
    ];
    assert!(compute_has_regular_grid(&complete, "UTC").unwrap());
    let gappy = [
        epoch_of("2024-01-01"),
        epoch_of("2024-03-01"),
        epoch_of("2024-04-01"),
    ];
    assert!(!compute_has_regular_grid(&gappy, "UTC").unwrap());
    assert!(!compute_has_regular_grid(&[0, 1_000], "UTC").unwrap());
    assert!(!compute_has_regular_grid(&[1_000], "UTC").unwrap());
    let empty = compute_has_regular_grid(&[], "UTC").unwrap_err();
    assert_eq!(empty, SeriesError::EmptyInput);
}

#[test]
fn business_day_grid_skips_weekends_and_tracks_dst() {
    // UTC: Fri 2024-03-08 .. Tue 2024-03-12 (end exclusive at Tue).
    let grid =
        compute_business_day_grid(epoch_of("2024-03-08"), epoch_of("2024-03-12"), "UTC").unwrap();
    assert_eq!(grid, vec![epoch_of("2024-03-08"), epoch_of("2024-03-11")]);
    // A weekend-only range has no business midnight: empty, not error.
    let weekend =
        compute_business_day_grid(epoch_of("2024-03-09"), epoch_of("2024-03-11"), "UTC").unwrap();
    assert!(weekend.is_empty());
    // New York across spring-forward: Fri->Mon is 71 epoch hours.
    let start =
        compute_zoned_timestamp_to_epoch_ms("2024-03-07T00:00:00", "America/New_York").unwrap();
    let end =
        compute_zoned_timestamp_to_epoch_ms("2024-03-13T00:00:00", "America/New_York").unwrap();
    let grid = compute_business_day_grid(start, end, "America/New_York").unwrap();
    assert_eq!(
        grid,
        vec![
            1_709_787_600_000,
            1_709_874_000_000,
            1_710_129_600_000,
            1_710_216_000_000
        ]
    );
    assert_eq!(grid[2] - grid[1], 71 * 3_600_000);
    let invalid = compute_business_day_grid(10, 10, "UTC").unwrap_err();
    assert!(
        matches!(invalid, SeriesError::InvalidWindow { .. }),
        "{invalid}"
    );
    let zone = compute_business_day_grid(0, 10, "Asia/Tokyo").unwrap_err();
    assert_eq!(zone.code(), "UNKNOWN_TIME_ZONE");
}

#[test]
fn resample_onto_inferred_grid_aggregate_gap_rules() {
    let monthly = [
        epoch_of("2024-01-01"),
        epoch_of("2024-02-01"),
        epoch_of("2024-03-01"),
    ];
    let values = [10.0, 20.0, 30.0];
    let done =
        compute_resample_onto_inferred_grid(&monthly, &values, "UTC", "aggregate", "mean", 0)
            .unwrap();
    assert_eq!(done.timestamps_ms, monthly);
    assert_eq!(done.values, values);
    // Missing February: the empty bucket errors atomically, exactly
    // like downsample_series.
    let gappy = [
        epoch_of("2024-01-01"),
        epoch_of("2024-03-01"),
        epoch_of("2024-04-01"),
    ];
    let error = compute_resample_onto_inferred_grid(&gappy, &values, "UTC", "aggregate", "mean", 0)
        .unwrap_err();
    assert!(
        matches!(error, SeriesError::EmptyBucket { index: 1, .. }),
        "{error}"
    );
    assert_eq!(error.code(), "EMPTY_BUCKET");
}

#[test]
fn resample_onto_inferred_grid_interpolate_gap_rules() {
    // Jan/Feb/Mar values with February missing on the MS lattice.
    let stamps = [
        epoch_of("2024-01-01"),
        epoch_of("2024-03-01"),
        epoch_of("2024-04-01"),
    ];
    let values = [0.0, 60.0, 90.0];
    let done = compute_resample_onto_inferred_grid(
        &stamps,
        &values,
        "UTC",
        "interpolate",
        "mean",
        61 * 86_400_000,
    )
    .unwrap();
    assert_eq!(
        done.timestamps_ms,
        vec![stamps[0], epoch_of("2024-02-01"), stamps[1], stamps[2]]
    );
    // 31 of 60 days from 0 to 60 is exactly 31.0 at this tolerance-free check.
    assert!((done.values[1] - 31.0).abs() < 1e-9, "{:?}", done.values);
    assert_eq!(done.values[0], 0.0);
    assert_eq!(done.values[2], 60.0);
    // A max_gap below the 60-day bracketing gap refuses to bridge it.
    let error = compute_resample_onto_inferred_grid(
        &stamps,
        &values,
        "UTC",
        "interpolate",
        "mean",
        30 * 86_400_000,
    )
    .unwrap_err();
    assert!(matches!(error, SeriesError::GapTooLarge { .. }), "{error}");
}

#[test]
fn resample_onto_inferred_grid_fixed_and_dst_business_lattices() {
    // Hourly lattice with the middle hour missing.
    let stamps = [0, 3_600_000, 10_800_000];
    let values = [0.0, 10.0, 40.0];
    let done = compute_resample_onto_inferred_grid(
        &stamps,
        &values,
        "UTC",
        "interpolate",
        "mean",
        7_200_000,
    )
    .unwrap();
    assert_eq!(
        done.timestamps_ms,
        vec![0, 3_600_000, 7_200_000, 10_800_000]
    );
    assert_eq!(done.values, vec![0.0, 10.0, 25.0, 40.0]);
    // New York business lattice across spring-forward.
    let start =
        compute_zoned_timestamp_to_epoch_ms("2024-03-07T00:00:00", "America/New_York").unwrap();
    let grid = compute_business_day_grid(
        start,
        compute_zoned_timestamp_to_epoch_ms("2024-03-13T00:00:00", "America/New_York").unwrap(),
        "America/New_York",
    )
    .unwrap();
    let bvalues: Vec<f64> = (0..grid.len())
        .map(|index| f64::from(u32::try_from(index).unwrap()))
        .collect();
    assert_eq!(
        compute_infer_frequency(&grid, "America/New_York").unwrap(),
        "B"
    );
    let done = compute_resample_onto_inferred_grid(
        &grid,
        &bvalues,
        "America/New_York",
        "aggregate",
        "sum",
        0,
    )
    .unwrap();
    assert_eq!(done.timestamps_ms, grid);
    assert_eq!(done.values, bvalues);
}

#[test]
fn resample_onto_inferred_grid_rejects_bad_parameters_and_axis() {
    let stamps = [0, 1_000, 2_000];
    let values = [1.0, 2.0, 3.0];
    let mode = compute_resample_onto_inferred_grid(&stamps, &values, "UTC", "fill", "mean", 0)
        .unwrap_err();
    assert_eq!(mode.code(), "UNKNOWN_RESAMPLE_MODE");
    let gap = compute_resample_onto_inferred_grid(&stamps, &values, "UTC", "aggregate", "mean", -1)
        .unwrap_err();
    assert!(matches!(gap, SeriesError::InvalidMaxGap { .. }), "{gap}");
    let agg =
        compute_resample_onto_inferred_grid(&stamps, &values, "UTC", "aggregate", "median", 0)
            .unwrap_err();
    assert!(matches!(agg, SeriesError::UnknownAggregation(_)), "{agg}");
    let irregular_stamps = [
        epoch_of("2024-01-01"),
        epoch_of("2024-01-15"),
        epoch_of("2024-02-01"),
    ];
    let irregular = compute_resample_onto_inferred_grid(
        &irregular_stamps,
        &values,
        "UTC",
        "aggregate",
        "mean",
        0,
    )
    .unwrap_err();
    assert!(
        matches!(irregular, SeriesError::IrregularFrequency { .. }),
        "{irregular}"
    );
    // A daily 02:30 lattice in New York hits the nonexistent
    // spring-forward wall time on 2024-03-10 during generation.
    let daily_0230 = [
        compute_zoned_timestamp_to_epoch_ms("2024-03-09T02:30:00", "America/New_York").unwrap(),
        compute_zoned_timestamp_to_epoch_ms("2024-03-11T02:30:00", "America/New_York").unwrap(),
        compute_zoned_timestamp_to_epoch_ms("2024-03-12T02:30:00", "America/New_York").unwrap(),
    ];
    let nonexistent = compute_resample_onto_inferred_grid(
        &daily_0230,
        &values,
        "America/New_York",
        "interpolate",
        "mean",
        86_400_000,
    )
    .unwrap_err();
    assert!(
        matches!(nonexistent, SeriesError::NonexistentLocalTime { .. }),
        "{nonexistent}"
    );
    assert!(
        nonexistent.to_string().contains("2024-03-10T02:30:00"),
        "{nonexistent}"
    );
    let short = compute_resample_onto_inferred_grid(&[0], &[1.0], "UTC", "aggregate", "mean", 0)
        .unwrap_err();
    assert_eq!(
        short,
        SeriesError::InsufficientSamples {
            required: 2,
            actual: 1
        }
    );
}

#[test]
fn calendar_label_and_lattice_helpers_cover_every_arm() {
    // Month labels: every anchor abbreviation, both begin/end, steps.
    let abbrevs = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];
    for (index, abbrev) in abbrevs.iter().enumerate() {
        let month = u32::try_from(index + 1).unwrap_or(0);
        assert_eq!(month_label(3, month, true), format!("QS-{abbrev}"));
        assert_eq!(month_label(3, month, false), format!("QE-{abbrev}"));
        assert_eq!(month_label(12, month, true), format!("YS-{abbrev}"));
        assert_eq!(month_label(12, month, false), format!("YE-{abbrev}"));
    }
    assert_eq!(month_label(1, 6, true), "MS");
    assert_eq!(month_label(1, 6, false), "ME");
    assert_eq!(month_label(2, 6, true), "2MS");
    assert_eq!(month_label(2, 6, false), "2ME");
    let weekdays = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"];
    for (index, abbrev) in weekdays.iter().enumerate() {
        assert_eq!(weekday_abbrev(u32::try_from(index).unwrap_or(0)), *abbrev);
    }
    // Fixed-step labels across every unit, singular and multiple.
    for (step_ms, expected) in [
        (1_i128, "ms"),
        (2, "2ms"),
        (1_500, "1500ms"),
        (1_000, "s"),
        (90_000, "90s"),
        (60_000, "min"),
        (900_000, "15min"),
        (3_600_000, "h"),
        (7_200_000, "2h"),
        (86_400_000, "D"),
        (1_296_000_000, "15D"),
    ] {
        assert_eq!(fixed_label(step_ms), expected, "step {step_ms}");
    }
    assert_eq!(gcd_i128(-12, 18), 6);
    assert_eq!(gcd_i128(12, -18), 6);
    assert_eq!(gcd_i128(0, 0), 0);
    assert_eq!(gcd_i128(0, 5), 5);
    assert_eq!(lattice_step(&[]), None);
    assert_eq!(lattice_step(&[0]), None);
    assert_eq!(lattice_step(&[-3]), None);
    assert_eq!(lattice_step(&[6, 10, 15]), None);
    assert_eq!(lattice_step(&[2, 4]), Some(2));
    // Business ordinal across two epoch weeks (Thu-start remainder).
    let ordinals: Vec<i128> = (0..15).map(business_ordinal).collect();
    assert_eq!(ordinals, vec![0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 7, 7, 8, 9, 10]);
    assert_eq!(days_in_month(2024, 13), 0);
}

#[test]
fn pattern_step_multiple_and_infer_guard_branches() {
    fn part(epoch_day: i128, year: i128, month: u32, day: u32, weekday: u32) -> LocalParts {
        LocalParts {
            epoch_day,
            year,
            month,
            day,
            ms_of_day: 0,
            weekday,
        }
    }
    let jan = part(0, 2024, 1, 1, 0);
    let apr = part(90, 2024, 4, 1, 0);
    assert_eq!(
        pattern_step_multiple(GridPattern::MonthBegin { step_months: 2 }, &jan, &apr, 0, 1),
        None
    );
    assert_eq!(
        pattern_step_multiple(GridPattern::MonthEnd { step_months: 3 }, &jan, &apr, 0, 1),
        Some(1)
    );
    let thu = part(0, 1970, 1, 1, 3);
    let mon = part(4, 1970, 1, 5, 0);
    let tue = part(5, 1970, 1, 6, 1);
    assert_eq!(
        pattern_step_multiple(
            GridPattern::BusinessDay {
                step_business_days: 2
            },
            &thu,
            &mon,
            0,
            1
        ),
        Some(1)
    );
    assert_eq!(
        pattern_step_multiple(
            GridPattern::BusinessDay {
                step_business_days: 2
            },
            &thu,
            &tue,
            0,
            1
        ),
        None
    );
    assert_eq!(
        pattern_step_multiple(
            GridPattern::CalendarDaily {
                step_days: 2,
                ms_of_day: 0
            },
            &thu,
            &tue,
            0,
            1
        ),
        None
    );
    assert_eq!(
        pattern_step_multiple(
            GridPattern::FixedMs { step_ms: 1_000 },
            &thu,
            &tue,
            0,
            1_500
        ),
        None
    );
    assert_eq!(
        pattern_step_multiple(
            GridPattern::FixedMs { step_ms: 1_000 },
            &thu,
            &tue,
            0,
            2_000
        ),
        Some(2)
    );
    let single = all_local_parts(&[0], Zone::Utc).unwrap();
    assert_eq!(infer_grid_pattern(&single, &[0]), None);
    let pair = all_local_parts(&[0, 1_000], Zone::Utc).unwrap();
    assert_eq!(
        infer_grid_pattern(&pair, &[0, 1_000]),
        Some(GridPattern::FixedMs { step_ms: 1_000 })
    );
}

#[test]
fn infer_frequency_more_labels_and_malformed_iso_fields() {
    let cases: [(&str, &str, &str, &str); 4] = [
        ("2024-01-01", "2024-04-01", "2024-07-01", "QS-JAN"),
        ("2024-01-31", "2024-04-30", "2024-07-31", "QE-JAN"),
        ("2024-01-01", "2024-03-01", "2024-05-01", "2MS"),
        ("2024-01-31", "2024-03-31", "2024-05-31", "2ME"),
    ];
    for (first, second, third, expected) in cases {
        assert_eq!(
            compute_infer_frequency(&[epoch_of(first), epoch_of(second), epoch_of(third)], "UTC")
                .unwrap(),
            expected,
            "{first} -> {second}"
        );
    }
    // Quarterly/year-end anchors and every weekly anchor weekday.
    assert_eq!(
        compute_infer_frequency(
            &[
                epoch_of("2023-01-31"),
                epoch_of("2024-01-31"),
                epoch_of("2025-01-31")
            ],
            "UTC"
        )
        .unwrap(),
        "YE-JAN"
    );
    let weekly_labels = [
        "W-MON", "W-TUE", "W-WED", "W-THU", "W-FRI", "W-SAT", "W-SUN",
    ];
    for (index, expected) in weekly_labels.iter().enumerate() {
        let start = epoch_of("2024-01-01") + i64::try_from(index).unwrap_or(0) * 86_400_000;
        assert_eq!(
            compute_infer_frequency(
                &[start, start + 7 * 86_400_000, start + 14 * 86_400_000],
                "UTC"
            )
            .unwrap(),
            *expected
        );
    }
    // Two-business-day step with Friday-start weekend evidence.
    let two_b = [
        epoch_of("2024-03-04"),
        epoch_of("2024-03-06"),
        epoch_of("2024-03-08"),
        epoch_of("2024-03-12"),
    ];
    assert_eq!(compute_infer_frequency(&two_b, "UTC").unwrap(), "2B");
    // Fixed sub-daily labels through the public inference.
    assert_eq!(compute_infer_frequency(&[0, 1, 2], "UTC").unwrap(), "ms");
    assert_eq!(
        compute_infer_frequency(&[0, 1_000, 2_000], "UTC").unwrap(),
        "s"
    );
    assert_eq!(
        compute_infer_frequency(&[0, 60_000, 120_000], "UTC").unwrap(),
        "min"
    );
    assert_eq!(
        compute_infer_frequency(&[0, 90_000, 180_000], "UTC").unwrap(),
        "90s"
    );
    // Malformed digit fields in every position, bad offsets, shapes.
    for bad in [
        "20X4-01-01",
        "2024-0X-01",
        "2024-01-0X",
        "2024-01-01T0X:00",
        "2024-01-01T12:0X",
        "2024-01-01T12:00:0X",
        "2024-01-01T12:00:00+2400",
        "2024-01-01T12:00:00+05:99",
        "2024-01-01T12:00:00+5",
        "2024-01-01X12:00",
        "2024-01-01T12",
        "2024-01-01T12:00:00.",
        "2024-01-01T12:00:",
        "2024-01-01T12:00:5",
        "2024-01-01T12:00:00+05:3",
    ] {
        let error = compute_iso_timestamp_to_epoch_ms(bad).unwrap_err();
        assert!(
            matches!(error, SeriesError::InvalidDateTime { .. }),
            "{bad:?} -> {error}"
        );
    }
    // Compact ±HHMM offset and two-digit fraction parse correctly.
    assert_eq!(
        epoch_of("2024-01-01T12:00:00.12+0530"),
        epoch_of("2024-01-01T06:30:00.120Z")
    );
}

#[test]
fn resample_inferred_month_end_flat_and_cap_branches() {
    // Month-end lattice with February missing.
    let stamps = [
        epoch_of("2024-01-31"),
        epoch_of("2024-03-31"),
        epoch_of("2024-04-30"),
    ];
    let values = [0.0, 60.0, 90.0];
    let done = compute_resample_onto_inferred_grid(
        &stamps,
        &values,
        "UTC",
        "interpolate",
        "mean",
        61 * 86_400_000,
    )
    .unwrap();
    assert_eq!(
        done.timestamps_ms,
        vec![stamps[0], epoch_of("2024-02-29"), stamps[1], stamps[2]]
    );
    assert!((done.values[1] - 29.0).abs() < 1e-9, "{:?}", done.values);
    let aggregate =
        compute_resample_onto_inferred_grid(&stamps, &values, "UTC", "aggregate", "mean", 0)
            .unwrap_err();
    assert!(
        matches!(aggregate, SeriesError::EmptyBucket { index: 1, .. }),
        "{aggregate}"
    );
    // Flat bracketing segment returns the constant exactly.
    let flat = compute_resample_onto_inferred_grid(
        &[0, 3_600_000, 10_800_000],
        &[5.0, 5.0, 5.0],
        "UTC",
        "interpolate",
        "mean",
        7_200_000,
    )
    .unwrap();
    assert_eq!(flat.values, vec![5.0, 5.0, 5.0, 5.0]);
    // A 1 ms lattice spanning 2,000,000 points hits the cap first.
    let capped = compute_resample_onto_inferred_grid(
        &[0, 1, 2_000_000],
        &[1.0, 2.0, 3.0],
        "UTC",
        "aggregate",
        "mean",
        0,
    )
    .unwrap_err();
    assert!(
        matches!(capped, SeriesError::TooManyPoints { .. }),
        "{capped}"
    );
    // The interpolate mode hits the same cap in grid generation.
    let grid_capped_resample = compute_resample_onto_inferred_grid(
        &[0, 1, 2_000_000],
        &[1.0, 2.0, 3.0],
        "UTC",
        "interpolate",
        "mean",
        2_000_000,
    )
    .unwrap_err();
    assert!(
        matches!(grid_capped_resample, SeriesError::TooManyPoints { .. }),
        "{grid_capped_resample}"
    );
    // The shared inferred-grid generation (alignment) hits the same
    // cap before generating any lattice point.
    assert!(matches!(
        crate::multiseries::compute_aligned_onto_inferred_grid(
            &[0, 1, 2_000_000],
            &[1.0, 2.0, 3.0],
            &[3],
            "UTC",
            "drop_row",
        ),
        Err(SeriesError::TooManyPoints { .. })
    ));
    let grid_capped = compute_business_day_grid(0, 2_000_000 * 86_400_000, "UTC").unwrap_err();
    assert!(
        matches!(grid_capped, SeriesError::TooManyPoints { .. }),
        "{grid_capped}"
    );
}

#[test]
fn calendar_wrappers_ok_paths_run_natively() {
    // Ok paths never construct a JsValue, so they run natively; the
    // error paths are covered under WASM by the sweep/wasm tests.
    let monthly = [1_704_067_200_000_i64, 1_706_745_600_000, 1_709_251_200_000];
    let values = [10.0, 20.0, 30.0];
    assert_eq!(infer_frequency_series(&monthly, "UTC").unwrap(), "MS");
    assert!(has_regular_grid_series(&monthly, "UTC").unwrap());
    assert_eq!(iso_timestamp_to_epoch_ms("2024-01-01").unwrap(), monthly[0]);
    assert_eq!(
        zoned_timestamp_to_epoch_ms("2024-03-11T00:00:00", "America/New_York").unwrap(),
        1_710_129_600_000
    );
    assert_eq!(
        epoch_ms_to_iso_timestamp(1_710_129_600_000, "America/New_York").unwrap(),
        "2024-03-11T00:00:00-04:00"
    );
    assert_eq!(
        business_day_grid_series(1_709_787_600_000, 1_710_302_400_000, "America/New_York").unwrap(),
        vec![
            1_709_787_600_000,
            1_709_874_000_000,
            1_710_129_600_000,
            1_710_216_000_000
        ]
    );
    assert_eq!(
        resample_onto_inferred_grid_series(&monthly, &values, "UTC", "aggregate", "mean", 0)
            .unwrap(),
        values
    );
    // Monthly midnights are sin(0) of the UTC day and of the month,
    // but vary over the year.
    assert_eq!(
        calendar_sine_series(&monthly, "day", "UTC").unwrap(),
        vec![0.0, 0.0, 0.0]
    );
    assert_eq!(
        calendar_sine_series(&monthly, "month", "UTC").unwrap(),
        vec![0.0, 0.0, 0.0]
    );
    assert!(calendar_sine_series(&monthly, "year", "UTC")
        .unwrap()
        .iter()
        .any(|value| *value > 0.0));
}

#[test]
fn missing_wrappers_ok_paths_run_natively() {
    // Ok paths never construct a JsValue, so they run natively; the
    // error paths are covered under WASM by the sweep/wasm tests.
    let timestamps = [0_i64, 1_000, 2_000, 3_000];
    let values = [1.0, f64::NAN, f64::NAN, 4.0];
    assert_eq!(
        impute_series(&timestamps, &values, "forward_fill").unwrap(),
        vec![1.0, 1.0, 1.0, 4.0]
    );
    assert_eq!(
        interpolate_series(&timestamps, &values, "linear", 3_000).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        upsample_series(&[0, 2_000], &[0.0, 4.0], 0, 2_001, 1_000, 2_000, "linear").unwrap(),
        vec![0.0, 2.0, 4.0]
    );
}

#[test]
fn multiseries_wrappers_ok_paths_run_natively() {
    // Ok paths never construct a JsValue, so they run natively; the
    // error paths are covered under WASM by the sweep/wasm tests.
    let dup_ts = [2_000_i64, 1_000, 2_000, 1_000];
    let dup_values = [21.0, 11.0, 22.0, 12.0];
    assert_eq!(
        sort_series(&dup_ts, &dup_values, "ascending").unwrap(),
        vec![11.0, 12.0, 21.0, 22.0]
    );
    assert_eq!(
        sort_series(&dup_ts, &dup_values, "descending").unwrap(),
        vec![21.0, 22.0, 11.0, 12.0]
    );
    assert_eq!(
        deduplicate_series(&dup_ts, &dup_values, "mean").unwrap(),
        vec![11.5, 21.5]
    );
    let flat_ts = [0_i64, 1_000, 2_000, 1_000, 2_000, 3_000];
    let flat_values = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
    assert_eq!(
        concat_series(&flat_ts, &flat_values, &[3, 3]).unwrap(),
        flat_values
    );
    assert_eq!(
        merge_series(&flat_ts, &flat_values, &[3, 3], "inner", "error").unwrap(),
        vec![2.0, 20.0, 3.0, 30.0]
    );
    assert_eq!(
        align_series(&flat_ts, &flat_values, &[3, 3], &[1_000, 2_000], "error").unwrap(),
        vec![2.0, 20.0, 3.0, 30.0]
    );
    let january = 1_704_067_200_000_i64;
    let february = 1_706_745_600_000;
    let march = 1_709_251_200_000;
    let april = 1_711_929_600_000;
    assert_eq!(
        align_series_onto_inferred_grid(
            &[january, february, march, february, march, april],
            &[1.0, 2.0, 3.0, 20.0, 30.0, 40.0],
            &[3, 3],
            "UTC",
            "drop_row",
        )
        .unwrap(),
        vec![2.0, 20.0, 3.0, 30.0]
    );
}

#[test]
fn parse_rolling_kind_and_ewma_mode_are_explicit() {
    assert_eq!(
        parse_rolling_kind("trailing_count"),
        Ok(RollingKind::TrailingCount)
    );
    assert_eq!(parse_rolling_kind("centred"), Ok(RollingKind::Centred));
    assert_eq!(parse_rolling_kind("centered"), Ok(RollingKind::Centred));
    assert_eq!(parse_rolling_kind(" forward "), Ok(RollingKind::Forward));
    assert_eq!(
        parse_rolling_kind("trailing"),
        Err(SeriesError::UnknownRollingKind("trailing".to_owned()))
    );
    assert_eq!(
        parse_rolling_kind("Centred"),
        Err(SeriesError::UnknownRollingKind("Centred".to_owned()))
    );
    assert_eq!(parse_ewma_mode("alpha"), Ok(EwmaMode::Alpha));
    assert_eq!(parse_ewma_mode("span"), Ok(EwmaMode::Span));
    assert_eq!(parse_ewma_mode("halflife"), Ok(EwmaMode::Halflife));
    assert_eq!(
        parse_ewma_mode("decay"),
        Err(SeriesError::UnknownEwmaMode("decay".to_owned()))
    );
}

#[test]
fn ewma_alpha_resolution_matches_pandas_conversions() {
    assert_eq!(ewma_alpha(EwmaMode::Alpha, 0.25), Ok(0.25));
    assert_eq!(ewma_alpha(EwmaMode::Alpha, 1.0), Ok(1.0));
    assert_eq!(ewma_alpha(EwmaMode::Span, 1.0), Ok(1.0));
    assert_eq!(ewma_alpha(EwmaMode::Span, 11.0), Ok(2.0 / 12.0));
    assert_eq!(ewma_alpha(EwmaMode::Halflife, 1.0), Ok(0.5));
    // halflife=2: alpha = 1 - 0.5^(1/2).
    let alpha = ewma_alpha(EwmaMode::Halflife, 2.0).unwrap();
    assert!((alpha - (1.0 - 0.5_f64.sqrt())).abs() < 1e-15);
    for (mode, parameter) in [
        (EwmaMode::Alpha, 0.0),
        (EwmaMode::Alpha, 1.5),
        (EwmaMode::Span, 0.5),
        (EwmaMode::Span, f64::INFINITY),
        (EwmaMode::Halflife, 0.0),
        (EwmaMode::Halflife, -1.0),
        // exp(-ln2 / 1e308) rounds to 1.0, so alpha resolves to 0.
        (EwmaMode::Halflife, 1e308),
    ] {
        assert_eq!(
            ewma_alpha(mode, parameter),
            Err(SeriesError::InvalidEwmaParameter {
                mode: mode.name().to_owned(),
                parameter,
            }),
            "{mode:?} {parameter}"
        );
    }
    // NaN never equals itself, so match its variant/fields by shape.
    assert!(matches!(
        ewma_alpha(EwmaMode::Alpha, f64::NAN),
        Err(SeriesError::InvalidEwmaParameter { mode, parameter })
            if mode == "alpha" && parameter.is_nan()
    ));
}

#[test]
fn rolling_mean_window_count_kinds_match_pandas() {
    // Irregular spacing on purpose: count windows are observation
    // order, so the millisecond gaps must not matter.
    let timestamps = [0_i64, 1_000, 50_000, 51_000, 200_000, 201_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    // Trailing, full windows only (anchors 2..=5).
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "trailing_count", 3, 3).unwrap(),
        vec![20.0, 30.0, 40.0, 50.0]
    );
    // Trailing, min_periods=1 (every anchor, clipped at the start).
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "trailing_count", 3, 1).unwrap(),
        vec![10.0, 15.0, 20.0, 30.0, 40.0, 50.0]
    );
    // Centred odd window, full (anchors 1..=4).
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "centred", 3, 3).unwrap(),
        vec![20.0, 30.0, 40.0, 50.0]
    );
    // Centred even window (pandas alignment): full windows are
    // [10..40], [20..50], [30..60] anchored at indices 2, 3, 4.
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "centred", 4, 4).unwrap(),
        vec![25.0, 35.0, 45.0]
    );
    // Centred even with min_periods=1 emits the clipped edges.
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "centered", 4, 1).unwrap(),
        vec![15.0, 20.0, 25.0, 35.0, 45.0, 50.0]
    );
    // Forward, full (anchors 0..=3) and min_periods=2 (tail clipped
    // to [50, 60]; the last anchor's singleton is omitted).
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "forward", 3, 3).unwrap(),
        vec![20.0, 30.0, 40.0, 50.0]
    );
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "forward", 3, 2).unwrap(),
        vec![20.0, 30.0, 40.0, 50.0, 55.0]
    );
    // Window wider than the series with a reachable min_periods:
    // trailing clipped cumulative means from anchor 1 on.
    assert_eq!(
        compute_rolling_mean_window(&timestamps, &values, "trailing_count", 10, 2).unwrap(),
        vec![15.0, 20.0, 25.0, 30.0, 35.0]
    );
    // Window of 1 is the identity in every kind.
    for kind in ["trailing_count", "centred", "forward"] {
        assert_eq!(
            compute_rolling_mean_window(&timestamps, &values, kind, 1, 1).unwrap(),
            values.to_vec(),
            "{kind}"
        );
    }
}

#[test]
fn rolling_std_window_is_population_and_validates_counts() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let trailing =
        compute_rolling_std_window(&timestamps, &values, "trailing_count", 3, 3).unwrap();
    assert_eq!(trailing.len(), 4);
    for std in &trailing {
        // Population std of any three consecutive multiples of 10.
        assert!((std - 8.164_965_809_277_26).abs() < 1e-12, "{std}");
    }
    let centred = compute_rolling_std_window(&timestamps, &values, "centred", 4, 4).unwrap();
    assert_eq!(centred.len(), 3);
    for std in &centred {
        assert!((std - 11.180_339_887_498_949).abs() < 1e-12, "{std}");
    }
    // One-sample emitted windows give 0.0 (population std).
    assert_eq!(
        compute_rolling_std_window(&timestamps, &values, "forward", 1, 1).unwrap(),
        vec![0.0; 6]
    );
    // Domain errors are distinct and checked after the series.
    assert_eq!(
        compute_rolling_std_window(&timestamps, &values, "trailing_count", 0, 1),
        Err(SeriesError::InvalidRollingCount {
            window: 0,
            min_periods: 1
        })
    );
    assert_eq!(
        compute_rolling_std_window(&timestamps, &values, "trailing_count", 3, 0),
        Err(SeriesError::InvalidRollingCount {
            window: 3,
            min_periods: 0
        })
    );
    assert_eq!(
        compute_rolling_std_window(&timestamps, &values, "trailing_count", 3, 4),
        Err(SeriesError::InvalidRollingCount {
            window: 3,
            min_periods: 4
        })
    );
    // min_periods beyond the series can never emit.
    assert_eq!(
        compute_rolling_std_window(&timestamps, &values, "trailing_count", 10, 7),
        Err(SeriesError::InsufficientSamples {
            required: 7,
            actual: 6
        })
    );
    assert_eq!(
        compute_rolling_std_window(&timestamps, &values, "sideways", 3, 3),
        Err(SeriesError::UnknownRollingKind("sideways".to_owned()))
    );
}

#[test]
fn rolling_features_window_rows_match_kinds_and_columns() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    // Centred window 3, full: anchors 1..=4, four rows.
    let rows = compute_rolling_features_window(&timestamps, &values, "centred", 3, 3).unwrap();
    assert_eq!(rows.len(), 28);
    // First row over [10, 20, 30]: slope is 10 per 1000 ms and the
    // lag-1 autocorrelation of the centred [-10, 0, 10] is 0.
    assert_eq!(rows[0], 20.0);
    assert!((rows[1] - 8.164_965_809_277_26).abs() < 1e-12);
    assert_eq!(&rows[2..6], &[10.0, 30.0, 20.0, 0.01]);
    assert_eq!(rows[6], 0.0);
    // Mean/std columns equal the dedicated window exports.
    let means = compute_rolling_mean_window(&timestamps, &values, "centred", 3, 3).unwrap();
    let stds = compute_rolling_std_window(&timestamps, &values, "centred", 3, 3).unwrap();
    for anchor in 0..4 {
        assert_eq!(rows[anchor * 7], means[anchor]);
        assert_eq!(rows[anchor * 7 + 1], stds[anchor]);
    }
    // Forward window 1: identity rows (slope/autocorr 0 fallback).
    let singles = compute_rolling_features_window(&timestamps, &values, "forward", 1, 1).unwrap();
    assert_eq!(singles.len(), 42);
    assert_eq!(&singles[..7], &[10.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0]);
}

#[test]
fn rolling_window_exports_reject_over_budget_work() {
    let n = 6_000_usize;
    let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
    // Trailing windows emitted from the first anchor visit
    // sum_{k=1}^{6000} k = 18,003,000 samples > 16,000,000.
    let error =
        compute_rolling_mean_window(&timestamps, &values, "trailing_count", 6_000, 1).unwrap_err();
    assert_eq!(
        error,
        SeriesError::TooMuchWork {
            operation: "rolling_mean_window_series",
            work: 18_003_000,
            limit: 16_000_000,
        }
    );
    // The feature-rows export rejects the same total from its
    // allocation-free plan scan (entries 6000 * 7 stay under the
    // feature cap, so the work budget is the rejecting check).
    let error = compute_rolling_features_window(&timestamps, &values, "trailing_count", 6_000, 1)
        .unwrap_err();
    assert_eq!(
        error,
        SeriesError::TooMuchWork {
            operation: "rolling_features_window_series",
            work: 18_003_000,
            limit: 16_000_000,
        }
    );
    // EWMA std counted work is n * (n + 1) = 36,006,000 units.
    let error = compute_ewma_std(&timestamps, &values, "alpha", 0.3, true).unwrap_err();
    assert_eq!(
        error,
        SeriesError::TooMuchWork {
            operation: "ewma_std_series",
            work: 36_006_000,
            limit: 16_000_000,
        }
    );
}

#[test]
fn ewma_mean_matches_pandas_for_both_adjust_rules() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let adjusted = compute_ewma(&timestamps, &values, "alpha", 0.5, true).unwrap();
    let expected_adjusted = [
        10.0,
        16.666_666_666_666_668,
        24.285_714_285_714_285,
        32.666_666_666_666_664,
        41.612_903_225_806_45,
        50.952_380_952_380_95,
    ];
    for (actual, expected) in adjusted.iter().zip(expected_adjusted) {
        assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
    }
    let recursive = compute_ewma(&timestamps, &values, "alpha", 0.5, false).unwrap();
    assert_eq!(recursive, vec![10.0, 15.0, 22.5, 31.25, 40.625, 50.3125]);
    // span=11 resolves alpha=1/6 exactly as the alpha call does;
    // halflife=1 resolves alpha=0.5.
    assert_eq!(
        compute_ewma(&timestamps, &values, "span", 11.0, true).unwrap(),
        compute_ewma(&timestamps, &values, "alpha", 2.0 / 12.0, true).unwrap()
    );
    assert_eq!(
        compute_ewma(&timestamps, &values, "halflife", 1.0, false).unwrap(),
        recursive
    );
    // alpha=1 is the identity under both adjust rules.
    for adjust in [true, false] {
        assert_eq!(
            compute_ewma(&timestamps, &values, "alpha", 1.0, adjust).unwrap(),
            values.to_vec()
        );
    }
    // Opposite extremes stay finite under the convex recurrences.
    let extremes = compute_ewma(&[0, 1_000], &[1e308, -1e308], "alpha", 0.5, true).unwrap();
    assert!(extremes.iter().all(|value| value.is_finite()));
    assert_eq!(extremes[0], 1e308);
    assert!(compute_ewma(&timestamps, &values, "decay", 0.5, true).is_err());
    assert!(compute_ewma(&timestamps, &values, "alpha", 0.0, true).is_err());
}

#[test]
fn ewma_std_matches_pandas_bias_corrected_values() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    // pandas ewm(alpha=0.5, adjust=True).std(): [NaN, 7.0710...,
    // 9.6362..., ...]; this contract emits 0.0 for the first output.
    let adjusted = compute_ewma_std(&timestamps, &values, "alpha", 0.5, true).unwrap();
    let expected_adjusted = [
        0.0,
        7.071_067_811_865_475,
        9.636_241_116_594_315,
        11.771_636_613_972_952,
        13.452_425_132_127_066,
        14.709_162_008_918_4,
    ];
    for (actual, expected) in adjusted.iter().zip(expected_adjusted) {
        assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
    }
    let recursive = compute_ewma_std(&timestamps, &values, "alpha", 0.5, false).unwrap();
    let expected_recursive = [
        0.0,
        7.071_067_811_865_475_5,
        10.488_088_481_701_515,
        13.001_831_372_834_33,
        14.692_935_477_336_599,
        15.764_952_405_261_994,
    ];
    for (actual, expected) in recursive.iter().zip(expected_recursive) {
        assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
    }
    // Constant and single-point series are defined zeros.
    assert_eq!(
        compute_ewma_std(&timestamps, &[5.0; 6], "alpha", 0.5, true).unwrap(),
        vec![0.0; 6]
    );
    assert_eq!(
        compute_ewma_std(&[1_000], &[42.0], "alpha", 0.5, false).unwrap(),
        vec![0.0]
    );
    assert_eq!(
        compute_ewma(&[1_000], &[42.0], "alpha", 0.5, true).unwrap(),
        vec![42.0]
    );
    // alpha=1 (directly or via span=1) is rejected for the deviation.
    for (mode, parameter) in [("alpha", 1.0), ("span", 1.0)] {
        assert_eq!(
            compute_ewma_std(&timestamps, &values, mode, parameter, true),
            Err(SeriesError::InvalidEwmaParameter {
                mode: mode.to_owned(),
                parameter,
            })
        );
    }
}

#[test]
fn ewma_std_near_alpha_one_stays_accurate_under_both_adjust_rules() {
    // Regression for the bias-correction cancellation at alpha -> 1:
    // the direct `1 - sum w^2` denominator rounds to zero at
    // alpha = 0.9999999999999999 (adjust = true) and loses roughly
    // eps/beta of its value at alpha = 0.999999999999, while pandas
    // `ewm(...).std()` stays finite and accurate there. Expected
    // values are pandas' output for this series (first NaN -> 0.0);
    // the West recurrence must match well inside the 1e-8 relative
    // tolerance (asserted here at 1e-9 absolute on values ~7).
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let cases: [(f64, bool, [f64; 6]); 4] = [
        (
            0.999_999_999_999,
            true,
            [
                0.0,
                7.071_067_811_865_475_5,
                7.071_067_811_879_619,
                7.071_067_811_879_619,
                7.071_067_811_879_616,
                7.071_067_811_879_616,
            ],
        ),
        (
            0.999_999_999_999,
            false,
            [
                0.0,
                7.071_067_811_861_94,
                7.071_067_811_872_547,
                7.071_067_811_872_547,
                7.071_067_811_872_55,
                7.071_067_811_872_55,
            ],
        ),
        (
            0.999_999_999_999_999_9,
            true,
            [
                0.0,
                7.071_067_811_865_475_5,
                7.071_067_811_865_477,
                7.071_067_811_865_48,
                7.071_067_811_865_481,
                7.071_067_811_865_483,
            ],
        ),
        (
            0.999_999_999_999_999_9,
            false,
            [
                0.0,
                7.071_067_811_865_475_5,
                7.071_067_811_865_475_5,
                7.071_067_811_865_479,
                7.071_067_811_865_479,
                7.071_067_811_865_481,
            ],
        ),
    ];
    for (alpha, adjust, expected) in cases {
        let actual = compute_ewma_std(&timestamps, &values, "alpha", alpha, adjust)
            .unwrap_or_else(|error| panic!("alpha={alpha} adjust={adjust}: {error:?}"));
        assert_eq!(
            actual.len(),
            expected.len(),
            "alpha={alpha} adjust={adjust}"
        );
        for (index, (&actual_value, &expected_value)) in
            actual.iter().zip(expected.iter()).enumerate()
        {
            assert!(
                (actual_value - expected_value).abs() < 1e-9,
                "alpha={alpha} adjust={adjust} index={index}: {actual_value} vs {expected_value}"
            );
        }
    }
}

#[test]
fn lag_lead_features_select_non_contiguous_offsets_in_caller_order() {
    let timestamps = [0, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000];
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    // Lags [2, 1] then lead [1]: rows t = 2..7, e.g. t=2 -> [x0, x1, x3].
    let matrix = compute_lag_lead_features(&timestamps, &values, &[2, 1], &[1]).unwrap();
    assert_eq!(
        matrix,
        vec![
            1.0, 2.0, 4.0, //
            2.0, 3.0, 5.0, //
            3.0, 4.0, 6.0, //
            4.0, 5.0, 7.0, //
            5.0, 6.0, 8.0,
        ]
    );
    // Pure contiguous lags reproduce lag_features_series exactly (the
    // default past-only matrix is unchanged; leads never appear there).
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[1, 2, 3], &[]).unwrap(),
        compute_lag_features(&timestamps, &values, 3).unwrap()
    );
    // Pure leads: rows t = 0..n-2.
    let leads_only = compute_lag_lead_features(&timestamps, &values, &[], &[2]).unwrap();
    assert_eq!(leads_only, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
}

#[test]
fn lag_lead_features_reject_bad_selections() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[], &[]),
        Err(SeriesError::EmptyFeatureSelection)
    );
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[0], &[]),
        Err(SeriesError::InvalidLag { lag: 0 })
    );
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[1], &[0]),
        Err(SeriesError::InvalidLag { lag: 0 })
    );
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[2, 2], &[]),
        Err(SeriesError::DuplicateLagOffset {
            lag: 2,
            lead: false
        })
    );
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[], &[1, 1]),
        Err(SeriesError::DuplicateLagOffset { lag: 1, lead: true })
    );
    // max_lag 3 + max_lead 1 = 4 >= n: no complete row.
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[3], &[1]),
        Err(SeriesError::InvalidOffsetSelection {
            max_lag: 3,
            max_lead: 1,
            observations: 4,
        })
    );
    // Absurd offsets cannot wrap the domain check.
    assert!(matches!(
        compute_lag_lead_features(&timestamps, &values, &[u32::MAX], &[u32::MAX]),
        Err(SeriesError::InvalidOffsetSelection { .. })
    ));
}

#[test]
fn calendar_features_derive_zone_local_fields_and_cyclic_encodings() {
    // 2024-01-15 (Monday) 00:00 and 06:00 UTC.
    let timestamps = [1_705_276_800_000_i64, 1_705_298_400_000];
    let features = compute_calendar_features(
        &timestamps,
        "hour,day,month,dayofweek,quarter,weekend,hour_sin,month_cos",
        "UTC",
    )
    .unwrap();
    assert_eq!(features.len(), 16);
    // Row 0 (midnight): hour 0, day 15, month 1, Monday=0, Q1, weekday.
    assert_eq!(&features[..6], &[0.0, 15.0, 1.0, 0.0, 1.0, 0.0]);
    assert_eq!(features[6], 0.0);
    assert_eq!(features[7], 1.0);
    // Row 1 (06:00): hour_sin = sin(pi/2) = 1.
    assert_eq!(features[8], 6.0);
    assert!((features[14] - 1.0).abs() < 1e-12, "{features:?}");
    // The same instant in America/New_York on 2024-03-10 07:30 UTC is
    // 03:30 EDT (spring-forward day): hour 3, Sunday = 6, weekend 1.
    let dst = compute_calendar_features(
        &[1_710_055_800_000],
        "hour,minute,dayofweek,weekend",
        "America/New_York",
    )
    .unwrap();
    assert_eq!(dst, vec![3.0, 30.0, 6.0, 1.0]);
    // A fixed offset shifts the same instant the other way.
    let fixed = compute_calendar_features(&[1_705_276_800_000], "hour", "+05:30").unwrap();
    assert_eq!(fixed, vec![5.0]);
}

#[test]
fn calendar_features_reject_bad_lists_and_zones_in_order() {
    let timestamps = [0_i64, 1_000];
    // Zone is validated before the feature list (calendar_sine order).
    assert_eq!(
        compute_calendar_features(&timestamps, "bogus", "Asia/Tokyo"),
        Err(SeriesError::UnknownTimeZone("Asia/Tokyo".to_owned()))
    );
    assert_eq!(
        compute_calendar_features(&timestamps, "bogus", "UTC"),
        Err(SeriesError::UnknownCalendarFeature("bogus".to_owned()))
    );
    assert_eq!(
        compute_calendar_features(&timestamps, "", "UTC"),
        Err(SeriesError::EmptyFeatureSelection)
    );
    assert_eq!(
        compute_calendar_features(&timestamps, "hour,,day", "UTC"),
        Err(SeriesError::UnknownCalendarFeature(String::new()))
    );
    assert_eq!(
        compute_calendar_features(&timestamps, "hour,hour", "UTC"),
        Err(SeriesError::DuplicateFeatureName("hour".to_owned()))
    );
    assert_eq!(parse_calendar_features(" hour , day ").unwrap().len(), 2);
}

#[test]
fn calendar_features_are_capped_at_max_feature_entries() {
    // Regression: `calendar_features` was the one new matrix export
    // with no `MAX_FEATURE_ENTRIES` cap, so a >1,000,000-entry
    // `n x k` output allocated unchecked. One feature over
    // 1,000,000 timestamps is 1,000,001 entries.
    let timestamps: Vec<i64> = (0_i64..=1_000_000).map(|index| index * 1_000).collect();
    assert_eq!(
        compute_calendar_features(&timestamps, "hour", "UTC"),
        Err(SeriesError::TooManyFeatures {
            count: 1_000_001,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
    // The cap is checked after the feature list (and zone), so a
    // bogus token on the same over-cap axis still reports the list
    // error, not the cap.
    assert_eq!(
        compute_calendar_features(&timestamps, "bogus", "UTC"),
        Err(SeriesError::UnknownCalendarFeature("bogus".to_owned()))
    );
}

#[test]
fn scale_matrix_matches_sklearn_standard_and_minmax() {
    // Rows [1,10], [3,10], [5,20] fitted; sklearn reference values.
    let fit = [1.0, 10.0, 3.0, 10.0, 5.0, 20.0];
    let standard = compute_scale_matrix(&fit, &fit, 2, "standard").unwrap();
    let expected_standard = [
        -1.224_744_871_391_589,
        -0.707_106_781_186_547_5,
        0.0,
        -0.707_106_781_186_547_5,
        1.224_744_871_391_589,
        core::f64::consts::SQRT_2,
    ];
    for (&actual, &expected) in standard.iter().zip(expected_standard.iter()) {
        assert!((actual - expected).abs() < 1e-12, "{standard:?}");
    }
    // Fit-on-train: a held-out row extrapolates linearly (no clip).
    let held_out = compute_scale_matrix(&fit, &[7.0, 30.0], 2, "standard").unwrap();
    assert!(
        (held_out[0] - 2.449_489_742_783_178).abs() < 1e-12,
        "{held_out:?}"
    );
    assert!(
        (held_out[1] - 3.535_533_905_932_737_8).abs() < 1e-12,
        "{held_out:?}"
    );
    let minmax_fit = compute_scale_matrix(&fit, &fit, 2, "minmax").unwrap();
    assert_eq!(minmax_fit, vec![0.0, 0.0, 0.5, 0.0, 1.0, 1.0]);
    let minmax_held = compute_scale_matrix(&fit, &[7.0, 30.0], 2, "minmax").unwrap();
    assert_eq!(minmax_held, vec![1.5, 2.0]);
    // Constant fit columns: sklearn zero-scale handling (scale 1), so
    // the fit value maps to 0 and other values shift by the difference.
    assert_eq!(
        compute_scale_matrix(&[2.0, 2.0], &[2.0, 5.0], 1, "standard").unwrap(),
        vec![0.0, 3.0]
    );
    assert_eq!(
        compute_scale_matrix(&[2.0, 2.0], &[2.0, 5.0], 1, "minmax").unwrap(),
        vec![0.0, 3.0]
    );
}

#[test]
fn scale_matrix_and_one_hot_reject_bad_shapes_methods_and_categories() {
    let fit = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        compute_scale_matrix(&fit, &fit, 0, "standard"),
        Err(SeriesError::InvalidFeatureShape {
            entries: 4,
            rows: 4,
            n_features: 0,
        })
    );
    assert_eq!(
        compute_scale_matrix(&fit, &[1.0, 2.0, 3.0], 2, "standard"),
        Err(SeriesError::InvalidFeatureShape {
            entries: 3,
            rows: 1,
            n_features: 2,
        })
    );
    assert_eq!(
        compute_scale_matrix(&[], &fit, 1, "standard"),
        Err(SeriesError::EmptyInput)
    );
    assert_eq!(
        compute_scale_matrix(&[1.0, f64::NAN], &fit, 1, "standard"),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        compute_scale_matrix(&fit, &fit, 2, "robust"),
        Err(SeriesError::UnknownScaler("robust".to_owned()))
    );
    // One-hot: categories are the fit columns' distinct values ascending.
    let fit_values = [0.0, 1.0, 1.0, 1.0, 0.0, 2.0];
    let encoded = compute_one_hot_encode(&fit_values, &[1.0, 2.0, 0.0, 1.0], 2).unwrap();
    assert_eq!(encoded, vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
    assert_eq!(
        compute_one_hot_encode(&fit_values, &[2.0, 1.0], 2),
        Err(SeriesError::UnknownCategory {
            column: 0,
            value: 2.0
        })
    );
}

#[test]
fn one_hot_encode_merges_negative_and_positive_zero_like_sklearn() {
    // Regression: scikit-learn's `OneHotEncoder` treats `-0.0` and
    // `0.0` as one category (they compare/hash equal) and matches
    // either sign at transform time. The total-order category
    // search used to keep the signs apart, so e.g. a `+0.0` value
    // was wrongly `UnknownCategory` against a `-0.0` fit category.
    let expected = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    // Fit on -0.0, transform both signs.
    assert_eq!(
        compute_one_hot_encode(&[-0.0, 1.0], &[0.0, -0.0, 1.0], 1).unwrap(),
        expected
    );
    // Fit on +0.0, transform both signs.
    assert_eq!(
        compute_one_hot_encode(&[0.0, 1.0], &[-0.0, 0.0, 1.0], 1).unwrap(),
        expected
    );
    // Both signs in the fit matrix are still a single category:
    // the output stays two columns wide, not three.
    assert_eq!(
        compute_one_hot_encode(&[-0.0, 0.0, 1.0], &[0.0, -0.0, 1.0], 1).unwrap(),
        expected
    );
    assert_eq!(
        compute_one_hot_encode(&[0.0, -0.0, 1.0], &[0.0, -0.0, 1.0], 1).unwrap(),
        expected
    );
    // A lone zero category of either sign matches both signs.
    assert_eq!(
        compute_one_hot_encode(&[-0.0], &[0.0], 1).unwrap(),
        vec![1.0]
    );
    assert_eq!(
        compute_one_hot_encode(&[0.0], &[-0.0], 1).unwrap(),
        vec![1.0]
    );
    // Per-column: fit rows [-0.0, 0.0] / [1.0, 2.0]; both signs of
    // zero land in each column's zero category.
    assert_eq!(
        compute_one_hot_encode(&[-0.0, 0.0, 1.0, 2.0], &[0.0, 2.0, -0.0, 0.0], 2).unwrap(),
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    );
    // Canonicalisation must not widen matching: a zero with no
    // zero category in the fit column is still unseen.
    assert_eq!(
        compute_one_hot_encode(&[1.0], &[-0.0], 1),
        Err(SeriesError::UnknownCategory {
            column: 0,
            value: -0.0
        })
    );
}

#[test]
fn rolling_features_selected_picks_subset_in_caller_order() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [10.0, 20.0, 30.0, 40.0];
    // Trailing (t-2000, t] windows hold the last two samples (one at t=0).
    let selected =
        compute_rolling_features_selected(&timestamps, &values, 2_000, "median,mean").unwrap();
    assert_eq!(
        selected,
        vec![10.0, 10.0, 15.0, 15.0, 25.0, 25.0, 35.0, 35.0]
    );
    let pair =
        compute_rolling_features_selected(&timestamps, &values, 2_000, "autocorr_lag1,slope")
            .unwrap();
    // Two-sample windows: centred products give autocorr -1/2, slope 1/100.
    assert_eq!(&pair[2..4], &[-0.5, 0.01]);
    assert_eq!(&pair[..2], &[0.0, 0.0]);
    // All seven in canonical order reproduce the fixed export exactly.
    let all = compute_rolling_features_selected(
        &timestamps,
        &values,
        2_000,
        "mean,std,min,max,median,slope,autocorr_lag1",
    )
    .unwrap();
    assert_eq!(
        all,
        compute_rolling_features(&timestamps, &values, 2_000).unwrap()
    );
    // Count-window counterpart over emitted trailing windows of 2.
    let counted = compute_rolling_features_window_selected(
        &timestamps,
        &values,
        "trailing_count",
        2,
        2,
        "max,mean",
    )
    .unwrap();
    assert_eq!(counted, vec![20.0, 15.0, 30.0, 25.0, 40.0, 35.0]);
    let counted_all = compute_rolling_features_window_selected(
        &timestamps,
        &values,
        "centred",
        3,
        3,
        "mean,std,min,max,median,slope,autocorr_lag1",
    )
    .unwrap();
    assert_eq!(
        counted_all,
        compute_rolling_features_window(&timestamps, &values, "centred", 3, 3).unwrap()
    );
}

#[test]
fn rolling_features_selected_rejects_bad_column_lists() {
    let timestamps = [0, 1_000, 2_000];
    let values = [1.0, 2.0, 3.0];
    assert_eq!(
        compute_rolling_features_selected(&timestamps, &values, 1_000, ""),
        Err(SeriesError::EmptyFeatureSelection)
    );
    assert_eq!(
        compute_rolling_features_selected(&timestamps, &values, 1_000, "variance"),
        Err(SeriesError::UnknownRollingFeature("variance".to_owned()))
    );
    assert_eq!(
        compute_rolling_features_selected(&timestamps, &values, 1_000, "mean,mean"),
        Err(SeriesError::DuplicateFeatureName("mean".to_owned()))
    );
    assert_eq!(
        compute_rolling_features_window_selected(
            &timestamps,
            &values,
            "trailing_count",
            2,
            1,
            "mean,,std"
        ),
        Err(SeriesError::UnknownRollingFeature(String::new()))
    );
}

#[test]
fn spectral_window_values_match_scipy_periodic_definitions() {
    let close = |actual: &[f64], expected: &[f64]| {
        assert_eq!(actual.len(), expected.len(), "{actual:?}");
        for (&a, &e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "{actual:?} vs {expected:?}");
        }
    };
    close(
        &spectral_window_values(SpectralWindow::Hann, 4),
        &[0.0, 0.5, 1.0, 0.5],
    );
    close(
        &spectral_window_values(SpectralWindow::Hamming, 4),
        &[0.08, 0.54, 1.0, 0.54],
    );
    close(
        &spectral_window_values(SpectralWindow::Blackman, 4),
        &[0.0, 0.34, 1.0, 0.34],
    );
    close(
        &spectral_window_values(SpectralWindow::Bartlett, 8),
        &[0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25],
    );
    close(
        &spectral_window_values(SpectralWindow::Boxcar, 3),
        &[1.0, 1.0, 1.0],
    );
    let flattop = spectral_window_values(SpectralWindow::Flattop, 8);
    assert!((flattop[0] + 0.000_421_051).abs() < 1e-12, "{flattop:?}");
    // SciPy's flattop coefficients sum to 1.000000003 at the peak.
    assert!((flattop[4] - 1.000_000_003).abs() < 1e-9, "{flattop:?}");
    assert_eq!(
        parse_spectral_window("kaiser"),
        Err(SeriesError::UnknownSpectralWindow("kaiser".to_owned()))
    );
    assert_eq!(
        parse_spectral_scaling("power"),
        Err(SeriesError::UnknownSpectralScaling("power".to_owned()))
    );
}

#[test]
fn welch_and_spectrogram_match_scipy_segment_values() {
    let timestamps = [0, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000];
    let values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    // SciPy welch(boxcar, nperseg=4, noverlap=2, fs=1): density
    // [0, 4, 1], spectrum [0, 1, 0.25] at frequencies [0, 0.25, 0.5].
    let density =
        compute_welch_psd(&timestamps, &values, 1.0, "boxcar", 4, 2, "density", false).unwrap();
    assert_eq!(density.len(), 6);
    for (&actual, expected) in density.iter().zip([0.0, 0.25, 0.5, 0.0, 4.0, 1.0]) {
        assert!((actual - expected).abs() < 1e-12, "{density:?}");
    }
    let spectrum =
        compute_welch_psd(&timestamps, &values, 1.0, "boxcar", 4, 2, "spectrum", false).unwrap();
    assert_eq!(spectrum.len(), 6);
    for (&actual, expected) in spectrum.iter().zip([0.0, 0.25, 0.5, 0.0, 1.0, 0.25]) {
        assert!((actual - expected).abs() < 1e-12, "{spectrum:?}");
    }
    // Hann density (SciPy): [2/3, 5/3, ~0] — the Nyquist bin of a
    // detrended ramp segment under this window.
    let hann =
        compute_welch_psd(&timestamps, &values, 1.0, "hann", 4, 2, "density", false).unwrap();
    assert!((hann[3] - 2.0 / 3.0).abs() < 1e-12, "{hann:?}");
    assert!((hann[4] - 5.0 / 3.0).abs() < 1e-12, "{hann:?}");
    assert!(hann[5].abs() < 1e-12, "{hann:?}");
    // Normalised bins sum to 1.
    let normalised =
        compute_welch_psd(&timestamps, &values, 1.0, "boxcar", 4, 2, "density", true).unwrap();
    assert!((normalised[3] - 0.0).abs() < 1e-12, "{normalised:?}");
    assert!((normalised[4] - 0.8).abs() < 1e-12, "{normalised:?}");
    assert!((normalised[5] - 0.2).abs() < 1e-12, "{normalised:?}");
    // A constant series has an all-zero (defined) density PSD, and
    // normalising it is a ZeroVariance error.
    let constant = [3.0; 8];
    let zero =
        compute_welch_psd(&timestamps, &constant, 1.0, "hann", 4, 2, "density", false).unwrap();
    assert_eq!(&zero[3..], &[0.0, 0.0, 0.0]);
    assert_eq!(
        compute_welch_psd(&timestamps, &constant, 1.0, "hann", 4, 2, "density", true),
        Err(SeriesError::ZeroVariance)
    );
    // Spectrogram: [freqs, centres, freq-major sxx]; centres are
    // (start + nperseg/2)/fs = 2, 4, 6 and every segment of the ramp
    // has the same boxcar density spectrum [0, 4, 1].
    let spectrogram =
        compute_spectrogram(&timestamps, &values, 1.0, "boxcar", 4, 2, "density", false).unwrap();
    let expected_spectrogram = [
        0.0, 0.25, 0.5, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0,
    ];
    assert_eq!(spectrogram.len(), expected_spectrogram.len());
    for (&actual, expected) in spectrogram.iter().zip(expected_spectrogram) {
        assert!((actual - expected).abs() < 1e-12, "{spectrogram:?}");
    }
}

#[test]
fn spectral_exports_reject_bad_fs_windows_scalings_and_segments() {
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        compute_welch_psd(&timestamps, &values, 0.0, "hann", 2, 1, "density", false),
        Err(SeriesError::InvalidSamplingFrequency { fs: 0.0 })
    );
    assert!(matches!(
        compute_welch_psd(
            &timestamps,
            &values,
            f64::NAN,
            "hann",
            2,
            1,
            "density",
            false
        ),
        Err(SeriesError::InvalidSamplingFrequency { fs }) if fs.is_nan()
    ));
    assert_eq!(
        compute_welch_psd(&timestamps, &values, 1.0, "hann", 1, 0, "density", false),
        Err(SeriesError::InvalidSpectralSegment {
            nperseg: 1,
            noverlap: 0,
            observations: 4,
        })
    );
    assert_eq!(
        compute_welch_psd(&timestamps, &values, 1.0, "hann", 8, 0, "density", false),
        Err(SeriesError::InvalidSpectralSegment {
            nperseg: 8,
            noverlap: 0,
            observations: 4,
        })
    );
    assert_eq!(
        compute_spectrogram(&timestamps, &values, 1.0, "hann", 2, 2, "density", false),
        Err(SeriesError::InvalidSpectralSegment {
            nperseg: 2,
            noverlap: 2,
            observations: 4,
        })
    );
    assert_eq!(
        compute_welch_psd(&timestamps, &values, 1.0, "hann", 2, 1, "power", false),
        Err(SeriesError::UnknownSpectralScaling("power".to_owned()))
    );
}

#[test]
fn spectrogram_cap_counts_total_output_entries() {
    // Regression: the spectrogram cap used to count only `sxx`
    // (`bins x segments`), so the returned
    // `[frequencies, centres, sxx]` vector could exceed the stated
    // 1,000,000-entry cap by `bins + segments`. Heavy overlap
    // (step 1) reaches the boundary with a short series:
    // `nperseg = 1998` gives 1,000 bins, and `n = 2996` gives 999
    // segments, so `sxx` is 999,000 entries (under the old
    // `sxx`-only cap) but the total output is
    // 1,000 + 999 + 999,000 = 1,000,999 entries.
    let timestamps: Vec<i64> = (0_i64..2_996).map(|index| index * 1_000).collect();
    let values: Vec<f64> = (0..2_996).map(|index| index as f64).collect();
    assert_eq!(
        compute_spectrogram(
            &timestamps,
            &values,
            1.0,
            "hann",
            1_998,
            1_997,
            "density",
            false,
        ),
        Err(SeriesError::TooManyFeatures {
            count: 1_000_999,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
}

#[test]
fn dominant_windowed_fft_reports_phase_and_normalised_power() {
    let timestamps = [0, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000];
    // One full sine period over 8 samples: bin 1, phase -pi/2.
    let values: Vec<f64> = (0..8)
        .map(|t| (2.0 * core::f64::consts::PI * t as f64 / 8.0).sin())
        .collect();
    let boxcar = compute_dominant_windowed_fft(&timestamps, &values, "boxcar", false).unwrap();
    assert_eq!(boxcar[0], 8.0);
    assert!((boxcar[1] - 16.0).abs() < 1e-9, "{boxcar:?}");
    assert_eq!(boxcar[2], 1.0);
    assert_eq!(boxcar[3], 0.125);
    assert!(
        (boxcar[4] + core::f64::consts::FRAC_PI_2).abs() < 1e-9,
        "{boxcar:?}"
    );
    assert!((boxcar[5] - 1.0).abs() < 1e-9, "{boxcar:?}");
    // Hann tapering spreads power to bin 2: raw 4, normalised 0.8.
    let hann = compute_dominant_windowed_fft(&timestamps, &values, "hann", false).unwrap();
    assert!((hann[1] - 4.0).abs() < 1e-9, "{hann:?}");
    assert!(
        (hann[4] + core::f64::consts::FRAC_PI_2).abs() < 1e-9,
        "{hann:?}"
    );
    assert!((hann[5] - 0.8).abs() < 1e-9, "{hann:?}");
    // Normalised mode reports the share in the power slot.
    let normalised = compute_dominant_windowed_fft(&timestamps, &values, "hann", true).unwrap();
    assert!((normalised[1] - 0.8).abs() < 1e-9, "{normalised:?}");
    assert_eq!(normalised[5], hann[5]);
    // Constant series and unknown windows error.
    assert_eq!(
        compute_dominant_windowed_fft(&timestamps, &[1.0; 8], "hann", false),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_dominant_windowed_fft(&timestamps, &values, "kaiser", false),
        Err(SeriesError::UnknownSpectralWindow("kaiser".to_owned()))
    );
    assert_eq!(
        compute_dominant_windowed_fft(&timestamps[..1], &values[..1], "hann", false),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1,
        })
    );
}

#[test]
fn lomb_scargle_matches_scipy_reference_values() {
    // x maps to seconds since the first sample: [0, 1, 2.5, 5].
    let timestamps = [0, 1_000, 2_500, 5_000];
    let values = [1.0, 3.0, 2.0, 5.0];
    let frequencies = [0.5, 1.25, 2.0];
    // scipy.signal.lombscargle(x, y, freqs) at the default
    // precenter=False / floating_mean=False.
    let raw = compute_lomb_scargle(
        &timestamps,
        &values,
        &frequencies,
        0.0,
        0.0,
        0.0,
        false,
        true,
    )
    .unwrap();
    assert_eq!(raw.len(), 8);
    assert_eq!(&raw[..3], frequencies.as_slice());
    for (&actual, expected) in
        raw[3..6]
            .iter()
            .zip([13.571046749881049, 6.985709946419844, 5.138650637183121])
    {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs(),
            "{raw:?}"
        );
    }
    // Peak: first maximum in caller order.
    assert_eq!(raw[6], 0.5);
    assert_eq!(raw[7], raw[3]);
    // scipy.signal.lombscargle(..., normalize=True).
    let normalised = compute_lomb_scargle(
        &timestamps,
        &values,
        &frequencies,
        0.0,
        0.0,
        0.0,
        true,
        false,
    )
    .unwrap();
    assert_eq!(normalised.len(), 6);
    for (&actual, expected) in
        normalised[3..]
            .iter()
            .zip([0.6959511153785153, 0.35824153571383816, 0.2635205454965703])
    {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs(),
            "{normalised:?}"
        );
    }
}

#[test]
fn lomb_scargle_range_mode_matches_an_explicit_grid() {
    let timestamps = [0, 1_000, 2_500, 5_000];
    let values = [1.0, 3.0, 2.0, 5.0];
    let explicit = compute_lomb_scargle(
        &timestamps,
        &values,
        &[1.0, 1.5, 2.0, 2.5],
        0.0,
        0.0,
        0.0,
        false,
        true,
    )
    .unwrap();
    // Half-open [start, end): 1, 1.5, 2, 2.5.
    let ranged =
        compute_lomb_scargle(&timestamps, &values, &[], 1.0, 3.0, 0.5, false, true).unwrap();
    assert_eq!(explicit, ranged);
    // The mapping is relative to the first timestamp, so shifting the
    // whole axis leaves every power bit-identical.
    let shifted = [
        1_700_000_000_000_i64,
        1_700_000_001_000,
        1_700_000_002_500,
        1_700_000_005_000,
    ];
    assert_eq!(
        compute_lomb_scargle(
            &shifted,
            &values,
            &[1.0, 1.5, 2.0, 2.5],
            0.0,
            0.0,
            0.0,
            false,
            true,
        )
        .unwrap(),
        explicit
    );
}

#[test]
fn lomb_scargle_rejects_bad_series_and_frequency_grids() {
    let timestamps = [0, 1_000, 2_500, 5_000];
    let values = [1.0, 3.0, 2.0, 5.0];
    let grid = [1.0, 2.0];
    let call = |timestamps: &[i64],
                values: &[f64],
                frequencies: &[f64],
                start: f64,
                end: f64,
                step: f64| {
        compute_lomb_scargle(
            timestamps,
            values,
            frequencies,
            start,
            end,
            step,
            false,
            false,
        )
    };
    assert_eq!(
        call(&timestamps[..1], &values[..1], &grid, 0.0, 0.0, 0.0),
        Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: 1,
        })
    );
    // All-equal timestamps are the duplicate-timestamp case.
    assert_eq!(
        call(&[5, 5], &values[..2], &grid, 0.0, 0.0, 0.0),
        Err(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 5,
        })
    );
    assert_eq!(
        call(
            &timestamps,
            &[1.0, f64::NAN, 2.0, 5.0],
            &grid,
            0.0,
            0.0,
            0.0
        ),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    assert_eq!(
        call(&timestamps, &values, &[], 0.0, 0.0, 0.0),
        Err(SeriesError::EmptyFrequencyGrid)
    );
    assert_eq!(
        call(&timestamps, &values, &[0.0, 1.0], 0.0, 0.0, 0.0),
        Err(SeriesError::InvalidFrequency {
            index: 0,
            frequency: 0.0,
        })
    );
    assert_eq!(
        call(&timestamps, &values, &[-1.0, 1.0], 0.0, 0.0, 0.0),
        Err(SeriesError::InvalidFrequency {
            index: 0,
            frequency: -1.0,
        })
    );
    assert!(matches!(
        call(&timestamps, &values, &[1.0, f64::INFINITY], 0.0, 0.0, 0.0),
        Err(SeriesError::InvalidFrequency { index: 1, frequency }) if frequency.is_infinite()
    ));
    assert_eq!(
        call(&timestamps, &values, &[1.0, 1.0], 0.0, 0.0, 0.0),
        Err(SeriesError::TooFewDistinctFrequencies { distinct: 1 })
    );
    assert_eq!(
        call(&timestamps, &values, &[], 0.0, 1.0, 1.0),
        Err(SeriesError::InvalidFrequencyRange {
            start: 0.0,
            end: 1.0,
            step: 1.0,
        })
    );
    assert_eq!(
        call(&timestamps, &values, &[], 1.0, 1.0, 1.0),
        Err(SeriesError::InvalidFrequencyRange {
            start: 1.0,
            end: 1.0,
            step: 1.0,
        })
    );
    assert_eq!(
        call(&timestamps, &values, &[], 1.0, 2.0, 0.0),
        Err(SeriesError::InvalidFrequencyRange {
            start: 1.0,
            end: 2.0,
            step: 0.0,
        })
    );
    // A one-point range is not a spectrum.
    assert_eq!(
        call(&timestamps, &values, &[], 1.0, 2.0, 1.0),
        Err(SeriesError::TooFewDistinctFrequencies { distinct: 1 })
    );
    // Two range entries that round to the same f64 (start + eps/2 ties
    // to even, back to start) are a degenerate grid, rejected exactly
    // like the explicit [1.0, 1.0] grid above.
    assert_eq!(
        call(
            &timestamps,
            &values,
            &[],
            1.0,
            1.0 + f64::EPSILON,
            f64::EPSILON / 2.0
        ),
        Err(SeriesError::TooFewDistinctFrequencies { distinct: 1 })
    );
    assert_eq!(
        call(&timestamps, &[0.0, 0.0, 0.0, 0.0], &grid, 0.0, 0.0, 0.0),
        Ok(vec![1.0, 2.0, 0.0, 0.0])
    );
    assert_eq!(
        compute_lomb_scargle(&timestamps, &[0.0; 4], &grid, 0.0, 0.0, 0.0, true, false),
        Err(SeriesError::ZeroVariance)
    );
    assert_eq!(
        compute_lomb_scargle(
            &timestamps,
            &[1e308, 1e308, 1e308, 1e308],
            &grid,
            0.0,
            0.0,
            0.0,
            true,
            false
        ),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn lomb_scargle_work_budget_and_output_cap() {
    let timestamps: Vec<i64> = (0..1_000).map(|index| index * 1_000).collect();
    let values: Vec<f64> = (0..1_000).map(|index| (index as f64).sin()).collect();
    let frequencies: Vec<f64> = (0..40_001).map(|index| 0.5 + index as f64 * 1e-3).collect();
    assert_eq!(
        compute_lomb_scargle(
            &timestamps,
            &values,
            &frequencies,
            0.0,
            0.0,
            0.0,
            false,
            false
        ),
        Err(SeriesError::TooMuchWork {
            operation: "lomb_scargle_series",
            work: 40_001_000,
            limit: MAX_LOMB_SCARGLE_VISITS,
        })
    );
    // The range path is budgeted before allocating the grid.
    assert_eq!(
        compute_lomb_scargle(&timestamps, &values, &[], 1.0, 100.0, 0.001, false, false),
        Err(SeriesError::TooMuchWork {
            operation: "lomb_scargle_series",
            work: 99_000_000,
            limit: MAX_LOMB_SCARGLE_VISITS,
        })
    );
    // Both echoed frequencies and powers (plus the peak) count
    // towards the flat-output cap.
    assert_eq!(
        compute_lomb_scargle(
            &timestamps[..2],
            &values[..2],
            &[],
            1.0,
            600_001.0,
            1.0,
            false,
            true
        ),
        Err(SeriesError::TooManyFeatures {
            count: 1_200_002,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
    // A range whose span/step ratio overflows f64 is rejected before
    // conversion or allocation.
    assert_eq!(
        compute_lomb_scargle(
            &timestamps[..2],
            &values[..2],
            &[],
            1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            false,
            false
        ),
        Err(SeriesError::TooMuchWork {
            operation: "lomb_scargle_series",
            work: u128::MAX,
            limit: MAX_LOMB_SCARGLE_VISITS,
        })
    );
    // Two samples are fitted exactly, so every frequency has raw
    // power Σy²/2 = 2.5 for y = [1, 2] and normalised power 1.
    let raw = compute_lomb_scargle(
        &[0, 1_000],
        &[1.0, 2.0],
        &[0.1, 0.2],
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap();
    assert_eq!(&raw[..2], &[0.1, 0.2]);
    for &power in &raw[2..] {
        assert!((power - 2.5).abs() < 1e-12, "{raw:?}");
    }
    let normalised = compute_lomb_scargle(
        &[0, 1_000],
        &[1.0, 2.0],
        &[0.1, 0.2],
        0.0,
        0.0,
        0.0,
        true,
        false,
    )
    .unwrap();
    assert_eq!(&normalised[..2], &[0.1, 0.2]);
    for &power in &normalised[2..] {
        assert!((power - 1.0).abs() < 1e-12, "{normalised:?}");
    }
}

#[test]
fn calendar_features_cover_every_documented_token() {
    // 2024-01-15T06:30:45.123Z: every token in one call (the golden
    // cases exercise a subset; this pins the remaining fields/arms).
    let timestamps = [1_705_300_245_123_i64];
    let all = compute_calendar_features(
        &timestamps,
        "hour,minute,second,millisecond,day,month,year,dayofyear,dayofweek,quarter,weekend,hour_sin,hour_cos,dayofweek_sin,dayofweek_cos,month_sin,month_cos,dayofyear_sin,dayofyear_cos",
        "UTC",
    )
    .unwrap();
    assert_eq!(all.len(), 19);
    assert_eq!(
        &all[..11],
        &[6.0, 30.0, 45.0, 123.0, 15.0, 1.0, 2024.0, 15.0, 0.0, 1.0, 0.0]
    );
    assert!((all[11] - 1.0).abs() < 1e-12, "{all:?}"); // sin(2*pi*6/24)
    assert!(all[12].abs() < 1e-12, "{all:?}"); // cos(2*pi*6/24)
    assert_eq!(all[13], 0.0); // sin(0) for Monday
    assert_eq!(all[14], 1.0); // cos(0)
    assert_eq!(all[15], 0.0); // sin(0) for January
    assert_eq!(all[16], 1.0); // cos(0)
                              // 2024 is a leap year: dayofyear_sin uses the 366-day period.
    let expected_sin = (2.0 * core::f64::consts::PI * 14.0 / 366.0).sin();
    assert!((all[17] - expected_sin).abs() < 1e-12, "{all:?}");
}

#[test]
fn dominant_windowed_fft_large_series_uses_fft_path() {
    // n = 2,000 > FFT_DIRECT_MAX_POINTS: Bluestein path, 10 cycles.
    let n = 2_000_i64;
    let timestamps: Vec<i64> = (0..n).map(|t| t * 1_000).collect();
    let values: Vec<f64> = (0..n)
        .map(|t| (2.0 * core::f64::consts::PI * 10.0 * t as f64 / n as f64).sin())
        .collect();
    let dominant = compute_dominant_windowed_fft(&timestamps, &values, "boxcar", false).unwrap();
    assert_eq!(dominant[2], 10.0);
    assert_eq!(dominant[0], 200.0);
    assert!(
        (dominant[4] + core::f64::consts::FRAC_PI_2).abs() < 1e-6,
        "{dominant:?}"
    );
    assert!(dominant[5] > 0.999, "{dominant:?}");
}

#[test]
fn scale_and_spectral_overflow_branches_error() {
    // Opposite-extremes fit columns overflow their differences /
    // ranges: NonFiniteResult where scikit-learn emits inf.
    assert_eq!(
        compute_scale_matrix(&[-1e308, 1e308], &[-1e308], 1, "standard"),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_scale_matrix(&[-1e308, 1e308], &[-1e308], 1, "minmax"),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_scale_matrix(&[0.0, 1.0], &[1e308], 1, "standard"),
        Err(SeriesError::NonFiniteResult)
    );
    // A segment whose sequential sum overflows errors the Welch call.
    let timestamps = [0, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000];
    assert_eq!(
        compute_welch_psd(
            &timestamps,
            &[1e308; 8],
            1.0,
            "hann",
            4,
            2,
            "density",
            false
        ),
        Err(SeriesError::NonFiniteResult)
    );
    // Normalising a zero-power spectrogram segment errors.
    assert_eq!(
        compute_spectrogram(&timestamps, &[3.0; 8], 1.0, "hann", 4, 2, "density", true),
        Err(SeriesError::ZeroVariance)
    );
}

#[test]
fn lag_lead_domain_and_entry_caps_precede_duplicate_scan() {
    // Regression: the duplicate scan used to run (quadratically)
    // before the row-domain and entry caps, so a huge duplicate list
    // that the cheap caps would reject anyway still paid the scan.
    let timestamps = [0, 1_000, 2_000, 3_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    // Domain failure wins over the duplicate: max_lag 4 >= n.
    assert_eq!(
        compute_lag_lead_features(&timestamps, &values, &[4, 4], &[]),
        Err(SeriesError::InvalidOffsetSelection {
            max_lag: 4,
            max_lead: 0,
            observations: 4,
        })
    );
    // Entry-cap failure wins over the duplicate: 1 row x 1,000,001
    // columns of a repeated lag 1 exceeds MAX_FEATURE_ENTRIES.
    let repeated = vec![1_u32; MAX_FEATURE_ENTRIES + 1];
    assert_eq!(
        compute_lag_lead_features(&timestamps[..2], &values[..2], &repeated, &[]),
        Err(SeriesError::TooManyFeatures {
            count: (MAX_FEATURE_ENTRIES + 1) as u128,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
    // Within domain and cap, duplicates are still reported in
    // caller order (lags before leads): [3, 1, 3, 1] first repeats 3.
    let timestamps8: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let values8 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(
        compute_lag_lead_features(&timestamps8, &values8, &[3, 1, 3, 1], &[1, 1]),
        Err(SeriesError::DuplicateLagOffset {
            lag: 3,
            lead: false
        })
    );
}

#[test]
fn selected_rolling_columns_skip_unselected_centred_params() {
    // Regression: `rolling_window_selected_features` evaluated the
    // centred window parameters (max |x - x0|) for every call, so
    // opposite extremes overflowed that diff and poisoned columns
    // that never need centred parameters — contradicting "only
    // selected statistics are evaluated" for min/max/median/mean.
    let timestamps = [0, 1_000, 2_000];
    let values = [1e308, -1e308, 1e308];
    // Trailing 3,000 ms windows: [1e308], [1e308, -1e308], [all 3].
    let extremes =
        compute_rolling_features_selected(&timestamps, &values, 3_000, "min,max").unwrap();
    assert_eq!(extremes, vec![1e308, 1e308, -1e308, 1e308, -1e308, 1e308]);
    let median = compute_rolling_features_selected(&timestamps, &values, 3_000, "median").unwrap();
    assert_eq!(median, vec![1e308, 0.0, 1e308]);
    let mean = compute_rolling_features_selected(&timestamps, &values, 3_000, "mean").unwrap();
    assert_eq!(mean[1], 0.0);
    assert!(
        (mean[2] - 1e308 / 3.0).abs() <= 1e308 / 3.0 * 1e-12,
        "{mean:?}"
    );
    // The count-window selected export shares the same row evaluator.
    let counted = compute_rolling_features_window_selected(
        &timestamps,
        &values,
        "trailing_count",
        2,
        1,
        "min,max,median",
    )
    .unwrap();
    assert_eq!(
        counted,
        vec![1e308, 1e308, 1e308, -1e308, 1e308, 0.0, -1e308, 1e308, 0.0]
    );
    // Statistics that do need the centred parameters still error on
    // the overflowing diff instead of fabricating a value.
    assert_eq!(
        compute_rolling_features_selected(&timestamps, &values, 3_000, "std"),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_rolling_features_selected(&timestamps, &values, 3_000, "slope"),
        Err(SeriesError::NonFiniteResult)
    );
}

#[test]
fn scale_matrix_entry_cap_precedes_fitting() {
    // Regression: the scaler was fitted before the output entry cap,
    // so an over-cap transform matrix reported the fit overflow
    // (opposite extremes) instead of the documented cap error.
    let features = vec![0.0_f64; MAX_FEATURE_ENTRIES + 1];
    assert_eq!(
        compute_scale_matrix(&[-1e308, 1e308], &features, 1, "standard"),
        Err(SeriesError::TooManyFeatures {
            count: (MAX_FEATURE_ENTRIES + 1) as u128,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
    assert_eq!(
        compute_scale_matrix(&[-1e308, 1e308], &features, 1, "minmax"),
        Err(SeriesError::TooManyFeatures {
            count: (MAX_FEATURE_ENTRIES + 1) as u128,
            limit: MAX_FEATURE_ENTRIES,
        })
    );
}

#[test]
fn dominant_windowed_phase_is_in_documented_half_open_range() {
    // Regression: the Hann-windowed zig-zag's dominant bin (4) is
    // real-negative, and `atan2` of its tiny negative imaginary
    // residual returned exactly -pi — outside the documented
    // (-pi, pi]. The branch-cut value is canonicalised to +pi.
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let zigzag = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0];
    let windowed = compute_dominant_windowed_fft(&timestamps, &zigzag, "hann", false).unwrap();
    assert_eq!(windowed[2], 4.0);
    assert!(
        windowed[4] > -core::f64::consts::PI && windowed[4] <= core::f64::consts::PI,
        "{windowed:?}"
    );
    assert_eq!(windowed[4], core::f64::consts::PI);
}

/// Deterministic innovations shared by the §10.13 constructed-series
/// tests (exact small integers scaled by 0.3 in f64).
fn arima_test_innovations(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 37) % 11) as f64 - 5.0) * 0.3)
        .collect()
}

#[test]
fn arima_css_forecast_matches_statsmodels_on_constructed_arma() {
    // y_t = 1 + 0.6 y_{t-1} + e_t + 0.4 e_{t-1} (n=60); statsmodels
    // SARIMAX(1,0,1, trend="c") forecasts [1.9526, 2.2180, 2.4069]
    // (see harness). CSS is a documented deviation from the MLE, so
    // the unit tolerance is loose (this short constructed series'
    // CSS optimum sits apart from the MLE optimum) while the
    // golden airline cases carry the per-case tolerance table
    // (§10.13).
    let n = 60;
    let innovations = arima_test_innovations(n);
    let mut values = vec![0.0_f64; n];
    values[0] = 10.0 + innovations[0];
    for t in 1..n {
        values[t] = 1.0 + 0.6 * values[t - 1] + innovations[t] + 0.4 * innovations[t - 1];
    }
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let flat = compute_arima_forecast(
        &timestamps,
        &values,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        3,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    // [forecasts(3), mae, rmse, mape, aic, bic, p, q, P, Q]
    assert_eq!(flat.len(), 12);
    assert_close_slice(
        &flat[..3],
        &[1.952_622_55, 2.218_017_85, 2.406_863_66],
        0.25,
        "arma11 css forecasts vs sarimax",
    );
    assert_eq!(&flat[8..], &[1.0, 1.0, 0.0, 0.0]);
}

#[test]
fn arima_seasonal_css_forecasts_are_finite_and_integrated() {
    // Trend + annual sine + deterministic noise (n=72): the
    // airline-form (0,1,1)(0,1,1,12) integration must stay on the
    // seasonal pattern's scale for a full year ahead.
    let n = 72;
    let values: Vec<f64> = (0..n)
        .map(|t| {
            50.0 + 0.3 * t as f64
                + 10.0 * (2.0 * core::f64::consts::PI * t as f64 / 12.0).sin()
                + (((t * 29) % 7) as f64 - 3.0) * 0.4
        })
        .collect();
    let timestamps: Vec<i64> = (0..72).map(|i| i * 1_000).collect();
    let flat = compute_arima_forecast(
        &timestamps,
        &values,
        0,
        1,
        1,
        0,
        1,
        1,
        12,
        12,
        "",
        0,
        &[],
        &[],
        0,
        0.05,
    )
    .unwrap();
    // [fc(12), lower(12), upper(12), metrics(3), aic, bic, orders(4)]
    assert_eq!(flat.len(), 45);
    for step in 0..12 {
        let forecast = flat[step];
        assert!(forecast.is_finite());
        assert!(
            (40.0..110.0).contains(&forecast),
            "seasonal forecast {forecast} off pattern"
        );
        assert!(flat[12 + step] < forecast && forecast < flat[24 + step]);
    }
    assert_eq!(&flat[41..], &[0.0, 1.0, 0.0, 1.0]);
}

#[test]
fn ar_exog_forecast_matches_autoreg_ols() {
    // AutoReg(lags=2, exog=x, trend="c") reference forecasts
    // [16.14147537, 19.25908166, 18.29115042] (harness).
    let values = [
        3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0,
    ];
    let exog = [
        0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, 0.25, -2.0, 1.0, 0.75, -1.25, 2.5, 0.1,
    ];
    let future_exog = [0.3, -0.7, 1.2];
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let flat =
        compute_ar_exog_forecast(&timestamps, &values, 2, 3, &exog, 1, &future_exog, 0.0).unwrap();
    assert_eq!(flat.len(), 6);
    assert_close_slice(
        &flat[..3],
        &[16.141_475_37, 19.259_081_66, 18.291_150_42],
        1e-9,
        "ar exog forecasts",
    );
    // Without exog the export reproduces the legacy AR fit exactly.
    let legacy = compute_ar_forecast(&timestamps, &values, 2, 3).unwrap();
    let plain_flat =
        compute_ar_exog_forecast(&timestamps, &values, 2, 3, &[], 0, &[], 0.0).unwrap();
    assert_eq!(&plain_flat[..3], &legacy.forecasts[..]);
}

#[test]
fn ar_direct_forecast_matches_direct_ols_and_differs_from_recursive() {
    // NumPy direct-OLS recomputation (harness): per-step models
    // y_t ~ [1, y_{t-h}, y_{t-h-1}] (and the exog variant with x_t).
    let values = [
        3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0,
    ];
    let exog = [
        0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, 0.25, -2.0, 1.0, 0.75, -1.25, 2.5, 0.1,
    ];
    let future_exog = [0.3, -0.7, 1.2];
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let plain = compute_ar_direct_forecast(&timestamps, &values, 2, 3, &[], 0, &[], 0.0).unwrap();
    assert_close_slice(
        &plain[..3],
        &[16.107_302_533_532_042, 19.0, 18.226_415_094_339_615],
        1e-9,
        "direct forecasts",
    );
    let with_exog =
        compute_ar_direct_forecast(&timestamps, &values, 2, 3, &exog, 1, &future_exog, 0.0)
            .unwrap();
    assert_close_slice(
        &with_exog[..3],
        &[16.141_475_366_975_158, 19.0, 18.221_618_378_441_644],
        1e-9,
        "direct exog forecasts",
    );
    // The direct h=1 model is the recursive AR OLS exactly.
    let legacy = compute_ar_forecast(&timestamps, &values, 2, 1).unwrap();
    assert_close(
        plain[0],
        legacy.forecasts[0],
        1e-12,
        "direct h=1 equals recursive",
    );
}

#[test]
fn arima_prediction_intervals_are_ordered_and_widen() {
    let values = [
        3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0,
    ];
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let flat = compute_ar_exog_forecast(&timestamps, &values, 2, 3, &[], 0, &[], 0.05).unwrap();
    // [fc(3), lower(3), upper(3), metrics(3)]
    assert_eq!(flat.len(), 12);
    let mut previous_half = 0.0_f64;
    for step in 0..3 {
        assert!(flat[3 + step] < flat[step] && flat[step] < flat[6 + step]);
        let half = (flat[6 + step] - flat[3 + step]) / 2.0;
        assert!(half >= previous_half - 1e-12, "psi widths must not shrink");
        previous_half = half;
    }
    // alpha = 0 is the no-intervals sentinel (legacy layout).
    let plain = compute_ar_exog_forecast(&timestamps, &values, 2, 3, &[], 0, &[], 0.0).unwrap();
    assert_eq!(plain.len(), 6);
}

#[test]
fn arima_search_winner_equals_explicit_fit_at_selected_orders() {
    // Constructed AR(2) + small noise; the AIC search over
    // p, q <= 2 must return exactly the explicit fit at the
    // selected orders (retained winner, §10.12 precedent).
    let n = 60;
    let innovations = arima_test_innovations(n);
    let mut values = vec![0.0_f64; n];
    values[0] = 2.0;
    values[1] = 3.0;
    for t in 2..n {
        values[t] = 1.0 + 0.5 * values[t - 1] - 0.25 * values[t - 2] + 0.1 * innovations[t];
    }
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let searched = compute_arima_forecast(
        &timestamps,
        &values,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        3,
        "AIC",
        2,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    let selected = &searched[searched.len() - 4..];
    assert!(selected[0] <= 2.0 && selected[1] <= 2.0);
    assert_eq!(&selected[2..], &[0.0, 0.0]);
    let explicit = compute_arima_forecast(
        &timestamps,
        &values,
        selected[0] as u32,
        0,
        selected[1] as u32,
        0,
        0,
        0,
        0,
        3,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    assert_eq!(searched, explicit);
}

#[test]
fn arima_search_defers_candidate_metrics_until_winner_selected() {
    // Regression (§10.13 review): the search used to score every
    // candidate's raw-scale metrics inside its fit, so the first
    // (0,0) candidate aborted the whole AIC search with
    // `ZeroActualValue` when a zero actual sat in its window but
    // before the common scoring window. Metrics are now deferred
    // until the winner is selected; only the winner's metrics can
    // error, preserving winner-equals-explicit-fit.
    let n = 60;
    let innovations = arima_test_innovations(n);
    let mut values = vec![0.0_f64; n];
    values[0] = 2.0;
    values[1] = 3.0;
    for t in 2..n {
        values[t] = 1.0 + 0.5 * values[t - 1] - 0.25 * values[t - 2] + 0.1 * innovations[t];
    }
    // Zero at index 1: between total_lag (0, at d = D = 0) and
    // total_lag + t0_common (2, at max_order = 2). The (0,0) and
    // degree-1 explicit fits include it in their metric windows and
    // error; every degree-2 fit (and the common window) excludes it.
    values[1] = 0.0;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    for (p, q) in [(0_u32, 0_u32), (1, 0), (1, 1)] {
        assert_eq!(
            compute_arima_forecast(
                &timestamps,
                &values,
                p,
                0,
                q,
                0,
                0,
                0,
                0,
                3,
                "",
                0,
                &[],
                &[],
                0,
                0.0,
            ),
            Err(SeriesError::ZeroActualValue { index: 1 }),
            "explicit ({p},{q}) window includes the zero"
        );
    }
    for (p, q) in [(2_u32, 0_u32), (2, 1), (0, 2)] {
        assert!(
            compute_arima_forecast(
                &timestamps,
                &values,
                p,
                0,
                q,
                0,
                0,
                0,
                0,
                3,
                "",
                0,
                &[],
                &[],
                0,
                0.0,
            )
            .is_ok(),
            "explicit ({p},{q}) window excludes the zero"
        );
    }
    let searched = compute_arima_forecast(
        &timestamps,
        &values,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        3,
        "AIC",
        2,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    let selected = &searched[searched.len() - 4..];
    // The winner's own degree reaches the common window, so its
    // deferred metrics exclude the zero and it equals its explicit
    // fit exactly.
    assert!(
        selected[0] >= 2.0 || selected[1] >= 2.0,
        "winner should reach t0_common: {selected:?}"
    );
    let explicit = compute_arima_forecast(
        &timestamps,
        &values,
        selected[0] as u32,
        0,
        selected[1] as u32,
        0,
        0,
        0,
        0,
        3,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    assert_eq!(searched, explicit);
    // A zero inside the common window (hence every candidate's and
    // the winner's metric window) still errors the search with the
    // winner's `ZeroActualValue` — deferred, not skipped.
    values[1] = 3.0;
    values[30] = 0.0;
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            3,
            "AIC",
            2,
            &[],
            &[],
            0,
            0.0,
        ),
        Err(SeriesError::ZeroActualValue { index: 30 })
    );
}

#[test]
fn ar_direct_max_order_reports_insufficient_observations() {
    // Regression (§10.13 review): `horizon + order` overflowed
    // `usize` on wasm32 for `u32::MAX` orders, reporting
    // `ArithmeticOverflow` instead of the documented domain error.
    // The worst-case row count is formed in `u128`, so both targets
    // report `InsufficientObservations` (the `parameters` count is
    // clamped to `usize::MAX` where `1 + u32::MAX` does not fit).
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=14).map(f64::from).collect();
    let parameters = usize::try_from(1_u128 + u128::from(u32::MAX)).unwrap_or(usize::MAX);
    for horizon in [1_u32, 3] {
        assert_eq!(
            compute_ar_direct_forecast(&timestamps, &values, u32::MAX, horizon, &[], 0, &[], 0.0,),
            Err(SeriesError::InsufficientObservations {
                observations: 0,
                parameters,
            }),
            "horizon {horizon}"
        );
    }
}

#[test]
fn residual_diagnostics_matches_statsmodels_ljungbox() {
    // statsmodels acf(adjusted=False) + acorr_ljungbox(lags=5,
    // model_df=2): rho = [-0.5388428, 0.17689656, -0.13344761,
    // 0.01240537, 0.10206613], Q = 8.259588, p = 0.040941 (df=3).
    let residuals = [
        1.0, -2.0, 0.5, 3.0, -1.0, 2.0, -0.5, 0.0, 1.5, -2.5, 0.75, -0.25, 2.25, -1.75, 0.3, -0.8,
        1.2, -0.4, 0.9, -1.1,
    ];
    let timestamps: Vec<i64> = (0..20).map(|i| i * 1_000).collect();
    let out = compute_residual_diagnostics(&timestamps, &residuals, 5, 2).unwrap();
    assert_eq!(out.len(), 8);
    assert_close_slice(
        &out[..5],
        &[
            -0.538_842_8,
            0.176_896_56,
            -0.133_447_61,
            0.012_405_37,
            0.102_066_13,
        ],
        1e-6,
        "residual acf",
    );
    assert_close(out[5], 8.259_588, 1e-5, "ljung-box Q");
    assert_close(out[6], 0.040_941, 1e-5, "ljung-box p");
    assert_eq!(out[7], 3.0);
}

#[test]
fn gamma_q_matches_chi_square_survival_values() {
    // Q(1, x) = exp(-x); chi-square df=10 upper 5% point is
    // 18.307038053677146, so Q(5, 9.153519026838573) = 0.05.
    assert_close(gamma_q(1.0, 2.0), (-2.0_f64).exp(), 1e-12, "gamma_q(1,2)");
    assert_close(
        gamma_q(5.0, 9.153_519_026_838_573),
        0.05,
        1e-9,
        "chi2 df10 sf",
    );
    // Large-a Stirling path (SciPy gammaincc(10, 15) / chi2 df=20 sf at 30).
    assert_close(
        gamma_q(10.0, 15.0),
        0.069_853_660_699_409_86,
        1e-12,
        "gamma_q(10,15)",
    );
    assert_close(
        gamma_q(0.5, 0.7),
        gamma_q_half(0.7),
        1e-12,
        "gamma_q half series",
    );
    assert_close(
        gamma_q(0.5, 1.7),
        gamma_q_half(1.7),
        1e-12,
        "gamma_q half cf",
    );
    assert_eq!(gamma_q(3.0, 0.0), 1.0);
}

#[test]
fn arima_family_rejects_invalid_specs_exog_and_intervals() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    // Seasonal term with s = 1.
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::InvalidSeasonalArimaPeriod { period: 1 })
    );
    // Differencing that consumes the whole series.
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            10,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::InvalidDifferencingOrder {
            d: 10,
            seasonal_d: 0
        })
    );
    // Training exog shape, then future-exog shape.
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[0.0; 5],
            &[],
            1,
            0.0
        ),
        Err(SeriesError::InvalidExogShape {
            entries: 5,
            observations: 10,
            n_exog: 1
        })
    );
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[0.0; 10],
            &[0.0],
            1,
            0.0
        ),
        Err(SeriesError::InvalidFutureExogShape {
            entries: 1,
            horizon: 2,
            n_exog: 1
        })
    );
    // Non-finite exog entries (training and future), flat index reported.
    let mut bad_exog = vec![0.0_f64; 10];
    bad_exog[3] = f64::NAN;
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &bad_exog,
            &[0.0, 0.0],
            1,
            0.0
        ),
        Err(SeriesError::NonFiniteValue { index: 3 })
    );
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[0.0; 10],
            &[0.0, f64::INFINITY],
            1,
            0.0
        ),
        Err(SeriesError::NonFiniteValue { index: 1 })
    );
    // Alpha and criterion parsing.
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[],
            &[],
            0,
            1.5
        ),
        Err(SeriesError::InvalidConfintAlpha { alpha: 1.5 })
    );
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "aic",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::UnknownForecastCriterion("aic".to_owned()))
    );
    // A perfect white-noise fit has zero CSS variance: an error,
    // never a -inf AIC or a NaN interval.
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values.iter().map(|_| 5.0).collect::<Vec<_>>(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::ZeroResidualVariance)
    );
    // Direct AR horizon consuming all rows.
    assert_eq!(
        compute_ar_direct_forecast(&timestamps, &values, 2, 8, &[], 0, &[], 0.0),
        Err(SeriesError::InsufficientObservations {
            observations: 1,
            parameters: 3
        })
    );
    assert_eq!(
        compute_ar_exog_forecast(&timestamps, &values, 0, 2, &[], 0, &[], 0.0),
        Err(SeriesError::InvalidOrder { order: 0 })
    );
    // Diagnostics domains.
    assert_eq!(
        compute_residual_diagnostics(&timestamps, &values, 0, 0),
        Err(SeriesError::InvalidLag { lag: 0 })
    );
    assert_eq!(
        compute_residual_diagnostics(&timestamps, &values, 5, 5),
        Err(SeriesError::InvalidModelDf {
            max_lag: 5,
            model_df: 5
        })
    );
    assert_eq!(
        compute_residual_diagnostics(&timestamps, &values, 10, 0),
        Err(SeriesError::LagTooLarge {
            max_lag: 10,
            max_allowed: 9
        })
    );
    let constant: Vec<f64> = vec![1.0; 10];
    assert_eq!(
        compute_residual_diagnostics(&timestamps, &constant, 2, 0),
        Err(SeriesError::ZeroVariance)
    );
    // Diagnostics pair-visit budget: 7000 * 6000 > 40,000,000.
    let big_ts: Vec<i64> = (0..7_000).map(|i| i * 1_000).collect();
    let big_residuals: Vec<f64> = (0..7_000).map(|i| (i % 5) as f64 - 2.0).collect();
    assert_eq!(
        compute_residual_diagnostics(&big_ts, &big_residuals, 6_000, 0),
        Err(SeriesError::TooMuchWork {
            operation: "residual_diagnostics_series",
            work: 42_000_000,
            limit: MAX_AUTOCORRELATION_PAIR_VISITS,
        })
    );
}

#[test]
fn arima_differencing_work_and_stage_memory_are_budgeted() {
    // A caller-controlled differencing order is charged against the
    // ARIMA work budget (differencing/alignment/integration) and the
    // aligned-stage allocation cap before any stage is materialised.
    let n = 30_000_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let work = compute_arima_forecast(
        &timestamps,
        &values,
        0,
        (n - 1) as u32,
        0,
        0,
        0,
        0,
        0,
        1,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    );
    assert!(
        matches!(
            work,
            Err(SeriesError::TooMuchWork {
                operation: "arima_forecast_series",
                limit: MAX_ARIMA_FIT_VISITS,
                ..
            })
        ),
        "expected the differencing work budget to reject d = n - 1, got {work:?}"
    );

    // Below the work budget the stage-entry memory cap still rejects
    // an order whose aligned stages would be too large to allocate.
    let n = 5_000_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let stage_entries = 5_000_u128 * 5_001;
    assert_eq!(
        compute_arima_forecast(
            &timestamps,
            &values,
            0,
            (n - 1) as u32,
            0,
            0,
            0,
            0,
            0,
            1,
            "",
            0,
            &[],
            &[],
            0,
            0.0,
        ),
        Err(SeriesError::TooMuchWork {
            operation: "arima_forecast_series",
            work: stage_entries,
            limit: MAX_ARIMA_STAGE_ENTRIES,
        })
    );

    // The same order on a short series still fits and runs.
    let n = 64_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..n).map(|i| (i % 7) as f64 + 1.0).collect();
    let flat = compute_arima_forecast(
        &timestamps,
        &values,
        0,
        10,
        0,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .expect("a short high-order differencing fit stays inside both budgets");
    assert_eq!(flat.len(), 2 + 3 + 2 + 4);
}

#[test]
fn arima_search_work_budget_sums_over_candidates() {
    // Regression (§10.13 review): the order cap bounds the enumerated
    // grid but not the summed work. Each candidate is a full
    // explicit-order CSS fit, so a seasonal AIC search at
    // max_order = 2 on a CO2-length split is rejected with
    // `TooMuchWork` before any candidate is fitted (the check runs
    // over the whole candidate list up front).
    let n = 444_usize;
    let timestamps: Vec<i64> = (0..n as i64).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..n)
        .map(|i| 300.0 + 0.1 * i as f64 + (i % 12) as f64)
        .collect();
    let error = compute_arima_forecast(
        &timestamps,
        &values,
        0,
        1,
        0,
        0,
        1,
        0,
        12,
        2,
        "AIC",
        2,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            SeriesError::TooMuchWork {
                operation: "arima_forecast_series",
                limit: MAX_ARIMA_FIT_VISITS,
                ..
            }
        ),
        "expected the summed search work to exceed the ARIMA budget, got {error:?}"
    );
}

#[test]
fn arima_family_error_and_interval_branches() {
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let values = [
        3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0,
    ];
    let exog = [
        0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, 0.25, -2.0, 1.0, 0.75, -1.25, 2.5, 0.1,
    ];
    // Direct AR with exog and intervals (per-step residual sds).
    let direct = compute_ar_direct_forecast(
        &timestamps,
        &values,
        2,
        3,
        &exog,
        1,
        &[0.3, -0.7, 1.2],
        0.05,
    )
    .unwrap();
    assert_eq!(direct.len(), 3 + 6 + 3);
    for step in 0..3 {
        assert!(direct[3 + step] < direct[step] && direct[step] < direct[6 + step]);
    }
    // AR-exog domains: order at/over n, and rows <= parameters.
    assert_eq!(
        compute_ar_exog_forecast(&timestamps, &values, 14, 1, &[], 0, &[], 0.0),
        Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: 15,
        })
    );
    let ts10: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let vs10: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(
        compute_ar_exog_forecast(&ts10, &vs10, 5, 1, &[], 0, &[], 0.0),
        Err(SeriesError::InsufficientObservations {
            observations: 5,
            parameters: 6,
        })
    );
    // Scored-window domain for an explicit ARMA(2,2) on n=6.
    let ts6: Vec<i64> = (0..6).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_arima_forecast(
            &ts6,
            &[1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
            2,
            0,
            2,
            0,
            0,
            0,
            0,
            1,
            "",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::InsufficientObservations {
            observations: 4,
            parameters: 5,
        })
    );
    // Degree past the series length (u64-domain path).
    assert_eq!(
        compute_arima_forecast(
            &ts10,
            &vs10,
            100,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            "",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: 100,
        })
    );
    // Search with no feasible candidate (exog parameters alone
    // exhaust the scored window) and with the common window past
    // the differenced length.
    let ts8: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let vs8: Vec<f64> = (1..=8).map(f64::from).collect();
    assert_eq!(
        compute_arima_forecast(
            &ts8, &vs8, 0, 0, 0, 0, 0, 0, 0, 1, "AIC", 1, &[0.0; 56], &[0.0; 7], 7, 0.0
        ),
        Err(SeriesError::InsufficientObservations {
            observations: 7,
            parameters: 8,
        })
    );
    let ts30: Vec<i64> = (0..30).map(|i| i * 1_000).collect();
    let vs30: Vec<f64> = (1..=30).map(f64::from).collect();
    assert_eq!(
        compute_arima_forecast(
            &ts30,
            &vs30,
            0,
            1,
            0,
            0,
            1,
            0,
            12,
            1,
            "AIC",
            10,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::InsufficientObservations {
            observations: 17,
            parameters: 22,
        })
    );
    // Design-entry caps precede any design allocation.
    let big_ts: Vec<i64> = (0..2_200).map(|i| i * 1_000).collect();
    let big_values: Vec<f64> = (1..=2_200).map(f64::from).collect();
    assert_eq!(
        compute_ar_exog_forecast(&big_ts, &big_values, 699, 1, &[], 0, &[], 0.0),
        Err(SeriesError::DesignTooLarge {
            entries: 1_050_700,
            limit: MAX_DESIGN_ENTRIES,
        })
    );
    assert_eq!(
        compute_ar_direct_forecast(&big_ts, &big_values, 699, 1, &[], 0, &[], 0.0),
        Err(SeriesError::DesignTooLarge {
            entries: 1_050_700,
            limit: MAX_DESIGN_ENTRIES,
        })
    );
    // BIC search path (winner still equals its explicit fit).
    let innovations = arima_test_innovations(60);
    let mut ar2_values = vec![0.0_f64; 60];
    ar2_values[0] = 2.0;
    ar2_values[1] = 3.0;
    for t in 2..60 {
        ar2_values[t] =
            1.0 + 0.5 * ar2_values[t - 1] - 0.25 * ar2_values[t - 2] + 0.1 * innovations[t];
    }
    let ts60: Vec<i64> = (0..60).map(|i| i * 1_000).collect();
    let searched = compute_arima_forecast(
        &ts60,
        &ar2_values,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        2,
        "BIC",
        2,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    let selected = &searched[searched.len() - 4..];
    let explicit = compute_arima_forecast(
        &ts60,
        &ar2_values,
        selected[0] as u32,
        0,
        selected[1] as u32,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap();
    assert_eq!(searched, explicit);
    // Explosive recursive forecasts overflow to the documented
    // non-finite error (ARIMA fitted/forecast paths and AR-exog).
    let growing: Vec<f64> = (0..20).map(|t| 8.0e306 * (t as f64 + 1.0)).collect();
    let growing_ts: Vec<i64> = (0..20).map(|i| i * 1_000).collect();
    assert_eq!(
        compute_arima_forecast(
            &growing_ts,
            &growing,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            24,
            "",
            0,
            &[],
            &[],
            0,
            0.0
        ),
        Err(SeriesError::NonFiniteResult)
    );
    assert_eq!(
        compute_ar_exog_forecast(&growing_ts, &growing, 2, 24, &[], 0, &[], 0.0),
        Err(SeriesError::NonFiniteResult)
    );
    // Direct intervals without exog (the empty-row branch).
    let direct_plain =
        compute_ar_direct_forecast(&timestamps, &values, 2, 2, &[], 0, &[], 0.05).unwrap();
    assert_eq!(direct_plain.len(), 2 + 4 + 3);
    // gamma_q out-of-domain guards.
    assert!(gamma_q(2.0, -1.0).is_nan());
    assert!(gamma_q(-1.0, 1.0).is_nan());
    assert!(gamma_q(2.0, f64::INFINITY).is_nan());
}

#[test]
fn arima_family_wrappers_ok_paths_run_natively() {
    // The #[wasm_bindgen] wrappers' Ok paths are plain compute
    // calls (the JsValue error path is WASM-only), so they run
    // natively here; the WASM suite covers the error paths.
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let values = [
        3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0,
    ];
    let exog = [
        0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, 0.25, -2.0, 1.0, 0.75, -1.25, 2.5, 0.1,
    ];
    let arima = arima_forecast_series(
        &timestamps,
        &values,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.05,
    )
    .unwrap();
    assert_eq!(arima.len(), 15);
    let ar_exog =
        ar_exog_forecast_series(&timestamps, &values, 2, 2, &exog, 1, &[0.3, -0.7], 0.0).unwrap();
    assert_eq!(ar_exog.len(), 5);
    let direct =
        ar_direct_forecast_series(&timestamps, &values, 2, 2, &exog, 1, &[0.3, -0.7], 0.0).unwrap();
    assert_eq!(direct.len(), 5);
    let diagnostics = residual_diagnostics_series(&timestamps, &values, 5, 2).unwrap();
    assert_eq!(diagnostics.len(), 8);
}

#[test]
fn arima_error_codes_and_messages_are_stable() {
    let cases = [
        (
            SeriesError::InvalidSeasonalArimaPeriod { period: 1 },
            "INVALID_SEASONAL_ARIMA_PERIOD",
        ),
        (
            SeriesError::InvalidDifferencingOrder {
                d: 3,
                seasonal_d: 1,
            },
            "INVALID_DIFFERENCING_ORDER",
        ),
        (
            SeriesError::InvalidModelDf {
                max_lag: 5,
                model_df: 5,
            },
            "INVALID_MODEL_DF",
        ),
        (
            SeriesError::InvalidFutureExogShape {
                entries: 1,
                horizon: 2,
                n_exog: 1,
            },
            "INVALID_FUTURE_EXOG_SHAPE",
        ),
    ];
    for (error, code) in cases {
        assert!(
            error.boundary_message().starts_with(&format!("[{code}] ")),
            "{error:?} -> {}",
            error.boundary_message()
        );
        assert!(!error.to_string().is_empty());
    }
}

// ---------------------------------------------------------------------
// State-space core (§10.13): exact diffuse Kalman filter and bounded
// optimiser.
// ---------------------------------------------------------------------

/// Local-level model `y_t = x_t + eps`, `x_t = x_{t-1}` (Q = 0) with a
/// diffuse prior on the level. The exact diffuse likelihood reduces to
/// `-1/2 sum_{t=2..n} (log(2 pi F_t) + v_t^2 / F_t)` with
/// `F_t = 1 + 1/(t-1)` (in units of H) and `v_t` the deviation from the
/// running mean of the previous observations: the first observation is
/// consumed by the diffuse state and leaves a unit proper variance,
/// which the observations shrink as `1/(t-1)`. The closed form is
/// derived here independently of the filter recursion.
#[test]
fn kalman_filter_diffuse_local_level_matches_closed_form() {
    let observations = [1.0, 2.0, 1.5, 3.0, 2.5];
    let model = StateSpaceModel {
        state_dim: 1,
        transition: vec![1.0],
        state_intercept: vec![0.0],
        observation: vec![1.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0],
        state_variance: vec![0.0],
        observation_variance: 1.0,
        initial_state: vec![0.0],
        initial_covariance: vec![0.0],
        diffuse_states: 1,
    };
    let outcome = kalman_filter(&model, &observations).unwrap();
    let mut expected = 0.0_f64;
    for index in 1..observations.len() {
        #[allow(clippy::cast_precision_loss)]
        let t = index as f64;
        let f = 1.0 + 1.0 / t;
        let mean = observations[..index].iter().sum::<f64>() / t;
        let v = observations[index] - mean;
        expected += -0.5 * ((2.0 * std::f64::consts::PI * f).ln() + v * v / f);
    }
    assert!((outcome.log_likelihood - expected).abs() < 1e-12);
    assert!(!outcome.steady_state);
    assert_eq!(outcome.predicted_states.len(), observations.len());
}

/// An observation orthogonal to the unresolved diffuse direction
/// (`F_inf = 0`) must not discard `P_inf`: a later observation can still
/// resolve it. The transition swaps the two states, so with the
/// observation on state 2 the first step sees no diffuse information
/// while the second one (after the swap) does.
#[test]
fn kalman_filter_keeps_diffuse_covariance_until_it_resolves() {
    let model = StateSpaceModel {
        state_dim: 2,
        transition: vec![0.0, 1.0, 1.0, 0.0],
        state_intercept: vec![0.0, 0.0],
        observation: vec![0.0, 1.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0, 0.0, 0.0, 1.0],
        state_variance: vec![0.0, 0.0, 0.0, 0.0],
        observation_variance: 1.0,
        initial_state: vec![0.0, 0.0],
        initial_covariance: vec![0.0; 4],
        diffuse_states: 1,
    };
    let outcome = kalman_filter(&model, &[0.5, 0.3]).unwrap();
    // Step 1: F_inf = 0, proper density -1/2 (log(2 pi) + 0.5^2).
    // Step 2: F_inf = 1, diffuse contribution -1/2 log(1) = 0.
    let expected = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 0.25);
    assert!((outcome.log_likelihood - expected).abs() < 1e-12);
    assert_eq!(outcome.diffuse_observations, 1);
}

/// A proper-prior one-state model must agree with the direct
/// multivariate-normal log-density of the observations.
#[test]
fn kalman_filter_proper_prior_matches_multivariate_normal_density() {
    let observations = [0.5, -0.2, 1.1, 0.3];
    let (phi, q, h) = (0.6_f64, 0.4_f64, 0.8_f64);
    // Stationary prior variance solves P = phi^2 P + q.
    let prior = q / (1.0 - phi * phi);
    let model = StateSpaceModel {
        state_dim: 1,
        transition: vec![phi],
        state_intercept: vec![0.0],
        observation: vec![1.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0],
        state_variance: vec![q],
        observation_variance: h,
        initial_state: vec![0.0],
        initial_covariance: vec![prior],
        diffuse_states: 0,
    };
    let outcome = kalman_filter(&model, &observations).unwrap();
    // Cov(y) = Toeplitz: Cov(y_i, y_j) = phi^|i-j| P + (i == j) H.
    let n = observations.len();
    let mut covariance = vec![0.0_f64; n * n];
    for row in 0..n {
        for column in 0..n {
            let distance = row.abs_diff(column);
            let mut power = prior;
            for _ in 0..distance {
                power *= phi;
            }
            covariance[row * n + column] = if row == column { power + h } else { power };
        }
    }
    // Exact determinant and quadratic form for a 4x4 symmetric matrix
    // via the test-only Gaussian elimination.
    let mut matrix = covariance.clone();
    let mut determinant = 1.0_f64;
    let mut rhs = observations.to_vec();
    for pivot in 0..n {
        let mut best = pivot;
        for row in pivot + 1..n {
            if matrix[row * n + pivot].abs() > matrix[best * n + pivot].abs() {
                best = row;
            }
        }
        if best != pivot {
            for column in 0..n {
                matrix.swap(pivot * n + column, best * n + column);
            }
            rhs.swap(pivot, best);
            determinant = -determinant;
        }
        let diagonal = matrix[pivot * n + pivot];
        determinant *= diagonal;
        for row in pivot + 1..n {
            let factor = matrix[row * n + pivot] / diagonal;
            for column in pivot..n {
                matrix[row * n + column] -= factor * matrix[pivot * n + column];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    let mut solution = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut total = rhs[row];
        for column in row + 1..n {
            total -= matrix[row * n + column] * solution[column];
        }
        solution[row] = total / matrix[row * n + row];
    }
    let mut quadratic = 0.0_f64;
    for row in 0..n {
        quadratic += observations[row] * solution[row];
    }
    let expected =
        -0.5 * ((2.0 * std::f64::consts::PI).ln() * n as f64 + determinant.ln() + quadratic);
    assert!((outcome.log_likelihood - expected).abs() < 1e-12);
}

#[test]
fn kalman_filter_rejects_bad_shapes_and_charges_its_budget() {
    let base = StateSpaceModel {
        state_dim: 2,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        state_intercept: vec![0.0, 0.0],
        observation: vec![1.0, 0.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0, 0.0, 0.0, 1.0],
        state_variance: vec![1.0, 0.0, 0.0, 1.0],
        observation_variance: 1.0,
        initial_state: vec![0.0, 0.0],
        initial_covariance: vec![0.0; 4],
        diffuse_states: 2,
    };
    assert_eq!(
        kalman_filter(&base, &[]).unwrap_err(),
        SeriesError::EmptyInput
    );
    assert_eq!(
        kalman_filter(&base, &[1.0, f64::NAN]).unwrap_err(),
        SeriesError::NonFiniteValue { index: 1 }
    );
    let mut broken = base.clone();
    broken.transition.pop();
    assert_eq!(
        kalman_filter(&broken, &[1.0]).unwrap_err(),
        SeriesError::ArithmeticOverflow
    );
    // A 100-state model over 1,000 observations costs 1e9 visits.
    let m = 100;
    let big = StateSpaceModel {
        state_dim: m,
        transition: {
            let mut matrix = vec![0.0_f64; m * m];
            for index in 0..m {
                matrix[index * m + index] = 1.0;
            }
            matrix
        },
        state_intercept: vec![0.0; m],
        observation: {
            let mut row = vec![0.0_f64; m];
            row[0] = 1.0;
            row
        },
        observation_intercept: 0.0,
        state_disturbance: {
            let mut selection = vec![0.0_f64; m * m];
            for index in 0..m {
                selection[index * m + index] = 1.0;
            }
            selection
        },
        state_variance: {
            let mut variance = vec![0.0_f64; m * m];
            for index in 0..m {
                variance[index * m + index] = 1.0;
            }
            variance
        },
        observation_variance: 1.0,
        initial_state: vec![0.0; m],
        initial_covariance: vec![0.0; m * m],
        diffuse_states: 1,
    };
    let observations = vec![1.0_f64; 1_000];
    assert!(matches!(
        kalman_filter(&big, &observations).unwrap_err(),
        SeriesError::TooMuchWork { .. }
    ));
}

#[test]
fn kalman_filter_budget_also_charges_stored_state_entries() {
    // A univariate model over 4e8 observations is only 4e8 dense
    // covariance visits (inside MAX_STATESPACE_VISITS), but it would
    // store 4e8 predicted + filtered state entries (multi-GB): the
    // entry cap rejects it before any allocation.
    assert!(matches!(
        check_filter_budget(400_000_000, 1).unwrap_err(),
        SeriesError::TooMuchWork { .. }
    ));
    // A shape inside both budgets is accepted.
    assert!(check_filter_budget(1_000, 4).is_ok());
    // The dense covariance term still rejects a wide model.
    assert!(matches!(
        check_filter_budget(1_000, 100).unwrap_err(),
        SeriesError::TooMuchWork { .. }
    ));
}

#[test]
fn optimise_bounded_finds_the_constrained_minimum() {
    let bounds = [(-1.0, 1.0), (0.0, 2.0)];
    let starts: [&[f64]; 2] = [&[0.0, 1.0], &[-0.5, 0.5]];
    // Unconstrained minimum at (2, -1), outside the box: the constrained
    // optimum is the corner (1, 0).
    let objective = |p: &[f64]| (p[0] - 2.0).powi(2) + (p[1] + 1.0).powi(2);
    let best = optimise_bounded(&starts, &bounds, 400, objective).unwrap();
    assert!((best.parameters[0] - 1.0).abs() < 1e-6);
    assert!((best.parameters[1] - 0.0).abs() < 1e-6);
    assert!((best.objective - 2.0).abs() < 1e-10);

    // All-invalid objective: explicit error, never NaN parameters.
    let invalid = |_: &[f64]| f64::INFINITY;
    assert_eq!(
        optimise_bounded(&starts, &bounds, 10, invalid).unwrap_err(),
        SeriesError::NonFiniteResult
    );
    // A start on the bound violates the documented strict-interior
    // start contract.
    let on_bound: [&[f64]; 1] = [&[1.0, 1.0]];
    assert_eq!(
        optimise_bounded(&on_bound, &bounds, 10, objective).unwrap_err(),
        SeriesError::NonFiniteResult
    );
}

// ---------------------------------------------------------------------
// ETS selection (§10.13).
// ---------------------------------------------------------------------

#[allow(
    clippy::cast_precision_loss,
    reason = "test indices are small counts, exact in f64"
)]
fn ets_f64(value: usize) -> f64 {
    value as f64
}

/// Deterministic small seasonal-ish series used by the ETS unit tests.
fn ets_test_values() -> Vec<f64> {
    (0..24)
        .map(|index| 10.0 + ets_f64(index) * 0.5 + ets_f64(index % 4))
        .collect()
}

#[test]
fn ets_heuristic_initial_state_matches_statsmodels() {
    let values = ets_test_values();
    let spec = EtsSpec {
        error: EtsError::Add,
        trend: EtsTrend::Add,
        seasonal: EtsSeasonal::Add,
    };
    let state = initial_state(&values, spec, 4).unwrap();
    // statsmodels `_initialization_heuristic` on this series:
    // level 12, trend 0.5, seasonal [-1.5, -0.5, 0.5, 1.5].
    assert!((state.level - 12.0).abs() < 1e-12);
    assert!((state.trend - 0.5).abs() < 1e-12);
    for (actual, expected) in state.seasonal.iter().zip([-1.5, -0.5, 0.5, 1.5]) {
        assert!((actual - expected).abs() < 1e-12);
    }
    assert_eq!(state.phase, 0);
}

#[test]
fn ets_smoothing_pass_matches_statsmodels_loglike() {
    let values = ets_test_values();
    let spec = EtsSpec {
        error: EtsError::Add,
        trend: EtsTrend::Add,
        seasonal: EtsSeasonal::Add,
    };
    let state = initial_state(&values, spec, 4).unwrap();
    // statsmodels ETSModel(...).loglike([0.5, 0.1, 0.2]) on this series
    // (external beta = 0.1 -> beta* = 0.2, gamma = 0.2 -> gamma* = 0.4).
    let pass = smoothing_pass(&values, spec, 4, 0.5, 0.2, 0.4, &state).unwrap();
    assert!((pass.log_likelihood - -0.605_372_628_251_167_1).abs() < 1e-12);
    let mul_spec = EtsSpec {
        error: EtsError::Mul,
        trend: EtsTrend::None,
        seasonal: EtsSeasonal::Mul,
    };
    let mul_state = initial_state(&values, mul_spec, 4).unwrap();
    // statsmodels loglike([0.4, 0.3]) for the multiplicative-error model
    // (external gamma = 0.3 -> gamma* = 0.5).
    let mul_pass = smoothing_pass(&values, mul_spec, 4, 0.4, 0.0, 0.5, &mul_state).unwrap();
    assert!((mul_pass.log_likelihood - -35.497_436_711_040_6).abs() < 1e-12);
}

#[test]
fn ets_selection_matches_statsmodels_on_small_series() {
    let values = ets_test_values();
    let timestamps: Vec<i64> = (0..values.len() as i64).collect();
    let result = compute_ets_forecast(&timestamps, &values, 4, 2, "AIC", 0.05).unwrap();
    // statsmodels multi-start reference selects AAA (code 4).
    assert_eq!(result.selected, 4);
    assert!((result.aic - -0.164_237_044_213_123_8).abs() < 0.01);
    assert!((result.forecasts[0] - 21.999_890_76).abs() < 0.01);
    assert!((result.forecasts[1] - 23.499_800_45).abs() < 0.01);
    assert_eq!(result.lower.len(), 2);
    for step in 0..2 {
        assert!(result.lower[step] <= result.forecasts[step]);
        assert!(result.forecasts[step] <= result.upper[step]);
        assert!(result.upper[step].is_finite());
    }
}

#[test]
fn ets_output_layout_and_codes_are_stable() {
    let values = ets_test_values();
    let timestamps: Vec<i64> = (0..values.len() as i64).collect();
    for criterion in ["", "AIC", "AICc", "BIC"] {
        let result = compute_ets_forecast(&timestamps, &values, 4, 3, criterion, 0.1).unwrap();
        let flat = result.into_flat();
        assert_eq!(flat.len(), 3 * 3 + 3);
        assert!(flat.iter().all(|value| value.is_finite()));
        assert!(flat[9] >= 0.0 && flat[9] <= 11.0);
        assert_eq!(flat[9].fract(), 0.0);
    }
    // Every documented code maps to its label and back.
    for error in [EtsError::Add, EtsError::Mul] {
        for trend in [EtsTrend::None, EtsTrend::Add] {
            for seasonal in [EtsSeasonal::None, EtsSeasonal::Add, EtsSeasonal::Mul] {
                let spec = EtsSpec {
                    error,
                    trend,
                    seasonal,
                };
                assert_eq!(spec.code(), {
                    let e = usize::from(matches!(error, EtsError::Mul));
                    let t = usize::from(matches!(trend, EtsTrend::Add));
                    let s = match seasonal {
                        EtsSeasonal::None => 0,
                        EtsSeasonal::Add => 1,
                        EtsSeasonal::Mul => 2,
                    };
                    (e * 6 + t * 3 + s) as u32
                });
                assert_eq!(spec.label().len(), 3);
            }
        }
    }
}

#[test]
fn ets_rejects_degenerate_inputs_instead_of_returning_nan() {
    let timestamps: Vec<i64> = (0..24).collect();
    let values = ets_test_values();
    assert_eq!(
        compute_ets_forecast(&timestamps[..8], &values[..8], 1, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::InsufficientSamples {
            required: 10,
            actual: 8
        }
    );
    assert_eq!(
        compute_ets_forecast(&timestamps, &[3.0; 24], 1, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::ZeroVariance
    );
    assert_eq!(
        compute_ets_forecast(&timestamps, &values, 1, 0, "AIC", 0.05).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    assert_eq!(
        compute_ets_forecast(&timestamps, &values, 1, 1, "HQIC", 0.05).unwrap_err(),
        SeriesError::UnknownForecastCriterion("HQIC".to_owned())
    );
    assert_eq!(
        compute_ets_forecast(&timestamps, &values, 1, 1, "AIC", 1.0).unwrap_err(),
        SeriesError::InvalidConfintAlpha { alpha: 1.0 }
    );
    assert!(matches!(
        compute_ets_forecast(&timestamps, &values, 13, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::InsufficientSamples { .. }
    ));
    // The largest representable period must be a catchable domain error,
    // not a 32-bit `usize` overflow panic in the seasonal minimum.
    assert!(matches!(
        compute_ets_forecast(&timestamps, &values, u32::MAX, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::InsufficientSamples { .. }
    ));
    let mut non_finite = values.clone();
    non_finite[3] = f64::INFINITY;
    assert_eq!(
        compute_ets_forecast(&timestamps, &non_finite, 1, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::NonFiniteValue { index: 3 }
    );
    // Extreme alternating magnitudes overflow the smoothing arithmetic:
    // every candidate is dropped and the call errors, never NaN.
    let extreme: Vec<f64> = (0..24)
        .map(|index| if index % 2 == 0 { 1e308 } else { -1e308 })
        .collect();
    let extreme_result = compute_ets_forecast(&timestamps, &extreme, 1, 1, "AIC", 0.05);
    assert!(extreme_result.is_err(), "extreme values must error");
    // A long series exceeds the per-call smoothing budget before any fit.
    let long_timestamps: Vec<i64> = (0..10_000).collect();
    let long_values: Vec<f64> = (0..10_000)
        .map(|index| 10.0 + ets_f64(index) * 0.1 + ets_f64(index % 12))
        .collect();
    assert!(matches!(
        compute_ets_forecast(&long_timestamps, &long_values, 12, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::TooMuchWork { .. }
    ));
    // The interval propagation is charged at its real O(horizon * d^3):
    // this period-600 fit stays under the smoothing budget and would have
    // passed the old O(d^2) interval charge, but the two dense d x d
    // products per step put it over the cap.
    let wide_timestamps: Vec<i64> = (0..1_300).collect();
    let wide_values: Vec<f64> = (0..1_300)
        .map(|index| 10.0 + ets_f64(index % 600) * 0.01)
        .collect();
    assert!(matches!(
        compute_ets_forecast(&wide_timestamps, &wide_values, 600, 1, "AIC", 0.05).unwrap_err(),
        SeriesError::TooMuchWork { .. }
    ));
}

#[test]
fn ets_skips_multiplicative_candidates_on_non_positive_data() {
    // A series dipping below zero: only additive-error/additive-seasonal
    // candidates are structurally valid, so the winner can carry no
    // multiplicative component.
    let values: Vec<f64> = (0..40)
        .map(|index| ets_f64(index) - 20.0 + ets_f64(index % 4))
        .collect();
    let timestamps: Vec<i64> = (0..values.len() as i64).collect();
    let result = compute_ets_forecast(&timestamps, &values, 4, 2, "AIC", 0.05).unwrap();
    let code = result.selected;
    assert_eq!(
        code / 6,
        0,
        "multiplicative error selected on non-positive data"
    );
    assert_ne!(
        code % 3,
        2,
        "multiplicative seasonal selected on non-positive data"
    );
}

#[test]
fn kalman_filter_validates_model_fields() {
    let empty = StateSpaceModel {
        state_dim: 0,
        transition: vec![],
        state_intercept: vec![],
        observation: vec![],
        observation_intercept: 0.0,
        state_disturbance: vec![],
        state_variance: vec![],
        observation_variance: 1.0,
        initial_state: vec![],
        initial_covariance: vec![],
        diffuse_states: 0,
    };
    assert_eq!(
        kalman_filter(&empty, &[1.0]).unwrap_err(),
        SeriesError::InsufficientSamples {
            required: 1,
            actual: 0
        }
    );
    let scalar_model = || StateSpaceModel {
        state_dim: 1,
        transition: vec![1.0],
        state_intercept: vec![0.0],
        observation: vec![1.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0],
        state_variance: vec![0.1],
        observation_variance: 1.0,
        initial_state: vec![0.0],
        initial_covariance: vec![0.0],
        diffuse_states: 0,
    };
    let mut non_finite = scalar_model();
    non_finite.observation[0] = f64::NAN;
    assert_eq!(
        kalman_filter(&non_finite, &[1.0]).unwrap_err(),
        SeriesError::NonFiniteResult
    );
    let mut zero_variance = scalar_model();
    zero_variance.observation_variance = 0.0;
    assert_eq!(
        kalman_filter(&zero_variance, &[1.0]).unwrap_err(),
        SeriesError::ZeroVariance
    );
    // A dimension whose square cannot be represented must be a shape
    // error, not an overflow panic (on 32-bit wasm especially).
    let unrepresentable = StateSpaceModel {
        state_dim: usize::MAX / 2 + 1,
        ..scalar_model()
    };
    assert_eq!(
        kalman_filter(&unrepresentable, &[1.0]).unwrap_err(),
        SeriesError::ArithmeticOverflow
    );
}

#[test]
fn kalman_filter_freezes_into_steady_state_on_a_stationary_model() {
    // Stationary AR(1) state: the predicted covariance converges, so the
    // filter freezes after three confirmed unchanged steps while still
    // producing the same one-step predictions.
    let (phi, q, h) = (0.5_f64, 0.5_f64, 1.0_f64);
    let prior = q / (1.0 - phi * phi);
    let model = StateSpaceModel {
        state_dim: 1,
        transition: vec![phi],
        state_intercept: vec![0.0],
        observation: vec![1.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0],
        state_variance: vec![q],
        observation_variance: h,
        initial_state: vec![0.0],
        initial_covariance: vec![prior],
        diffuse_states: 0,
    };
    let observations: Vec<f64> = (0..200)
        .map(|index| ((index as f64) * 0.37).sin())
        .collect();
    let outcome = kalman_filter(&model, &observations).unwrap();
    assert!(outcome.steady_state);
    assert!(outcome.log_likelihood.is_finite());
    assert_eq!(outcome.filtered_states.len(), observations.len());
}

#[test]
fn kalman_filter_errors_on_an_overflowing_likelihood() {
    let model = StateSpaceModel {
        state_dim: 1,
        transition: vec![1.0],
        state_intercept: vec![0.0],
        observation: vec![1.0],
        observation_intercept: 0.0,
        state_disturbance: vec![1.0],
        state_variance: vec![0.0],
        observation_variance: 1e308,
        initial_state: vec![0.0],
        initial_covariance: vec![0.0],
        diffuse_states: 0,
    };
    assert_eq!(
        kalman_filter(&model, &[1e308]).unwrap_err(),
        SeriesError::NonFiniteResult
    );
}

#[test]
fn optimise_bounded_rejects_invalid_configuration() {
    assert_eq!(
        optimise_bounded(&[], &[(0.0, 1.0)], 10, |_| 0.0).unwrap_err(),
        SeriesError::EmptyCandidateSelection
    );
    let starts: [&[f64]; 1] = [&[0.5]];
    assert_eq!(
        optimise_bounded(&starts, &[(1.0, 1.0)], 10, |_| 0.0).unwrap_err(),
        SeriesError::NonFiniteResult
    );
    assert_eq!(
        optimise_bounded(&starts, &[(0.0, 1.0), (0.0, 1.0)], 10, |_| 0.0).unwrap_err(),
        SeriesError::ArithmeticOverflow
    );
}

#[test]
fn ets_internal_guards_are_explicit_errors() {
    // First-ten OLS needs ten points.
    assert_eq!(
        first_ten_level_trend(&[1.0; 9]).unwrap_err(),
        SeriesError::InsufficientSamples {
            required: 10,
            actual: 9
        }
    );
    // Odd centred moving average (early return) keeps NaN edges.
    let average = centred_moving_average(&[1.0, 2.0, 3.0, 4.0, 5.0], 3);
    assert!(average[0].is_nan() && average[4].is_nan());
    assert!((average[1] - 2.0).abs() < 1e-12);
    // Initial-state domains.
    let non_seasonal = EtsSpec {
        error: EtsError::Add,
        trend: EtsTrend::None,
        seasonal: EtsSeasonal::None,
    };
    assert!(matches!(
        initial_state(&[1.0; 9], non_seasonal, 1).unwrap_err(),
        SeriesError::InsufficientSamples { .. }
    ));
    let seasonal = EtsSpec {
        error: EtsError::Add,
        trend: EtsTrend::None,
        seasonal: EtsSeasonal::Add,
    };
    assert!(matches!(
        initial_state(&[1.0; 20], seasonal, 12).unwrap_err(),
        SeriesError::InsufficientSamples { .. }
    ));
    // A short period-6 series forces the cycle count above n/period.
    let short_cycle: Vec<f64> = (0..16).map(|index| 10.0 + (index % 6) as f64).collect();
    assert!(initial_state(&short_cycle, seasonal, 6).is_ok());
    // Multiplicative seasonal with a zero moving average: guarded exactly.
    let multiplicative = EtsSpec {
        error: EtsError::Add,
        trend: EtsTrend::None,
        seasonal: EtsSeasonal::Mul,
    };
    let alternating: Vec<f64> = (0..12)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    assert_eq!(
        initial_state(&alternating, multiplicative, 2).unwrap_err(),
        SeriesError::ZeroDivisor
    );
    // Smoothing-pass singularities and non-finite edges.
    let zero_seasonal = EtsState {
        level: 1.0,
        trend: 0.0,
        seasonal: vec![0.0],
        phase: 0,
    };
    assert_eq!(
        smoothing_pass(
            &[1.0, 2.0],
            multiplicative,
            1,
            0.5,
            0.0,
            0.5,
            &zero_seasonal
        )
        .unwrap_err(),
        SeriesError::ZeroDivisor
    );
    let zero_level = EtsState {
        level: 0.0,
        trend: 0.0,
        seasonal: vec![1.0],
        phase: 0,
    };
    assert_eq!(
        smoothing_pass(&[0.0, 0.0], multiplicative, 1, 0.5, 0.0, 0.5, &zero_level).unwrap_err(),
        SeriesError::ZeroDivisor
    );
    let huge = EtsState {
        level: 1e308,
        trend: 1e308,
        seasonal: vec![],
        phase: 0,
    };
    let additive_trend = EtsSpec {
        error: EtsError::Add,
        trend: EtsTrend::Add,
        seasonal: EtsSeasonal::None,
    };
    assert_eq!(
        smoothing_pass(&[1e308, 1e308], additive_trend, 1, 0.5, 0.5, 0.0, &huge).unwrap_err(),
        SeriesError::NonFiniteResult
    );
    let multiplicative_error = EtsSpec {
        error: EtsError::Mul,
        trend: EtsTrend::None,
        seasonal: EtsSeasonal::None,
    };
    let tiny_level = EtsState {
        level: 1e-308,
        trend: 0.0,
        seasonal: vec![],
        phase: 0,
    };
    assert_eq!(
        smoothing_pass(
            &[1e308, 1e308],
            multiplicative_error,
            1,
            0.1,
            0.0,
            0.0,
            &tiny_level
        )
        .unwrap_err(),
        SeriesError::NonFiniteResult
    );
}

// -- VAR(p) (§10.15) -----------------------------------------------------

/// Deterministic 2-series sample with one exogenous column, used by the
/// VAR unit tests (the golden fixture covers full statsmodels parity;
/// these tests pin the documented layout, recursion and error surface).
fn var_sample() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let endog = vec![
        0.0,
        0.0,
        0.479_734_584_973_022_24,
        -0.099_080_812_035_037_16,
        0.754_008_267_658_174_4,
        -0.103_229_324_786_987_71,
        0.931_568_035_527_623_9,
        -0.043_568_609_665_312_86,
        1.096_917_138_959_928_2,
        0.052_191_556_379_785_34,
        1.279_702_921_881_262_3,
        0.084_234_031_715_605_37,
        1.439_395_114_901_184_8,
        0.140_480_687_446_821_07,
        1.534_712_872_948_731_6,
        0.253_653_049_032_636_63,
        1.557_327_942_097_285_2,
        0.299_004_011_921_758_63,
        1.527_802_854_758_387_7,
        0.319_248_373_679_056_9,
    ];
    let exog = vec![
        0.0,
        0.263_597_348_398_076_14,
        0.509_184_901_534_868_5,
        0.720_735_492_403_948_3,
        0.885_968_950_681_656_4,
        0.997_703_978_875_882_5,
        1.054_648_713_412_841,
        1.061_542_940_869_162_3,
        1.028_636_317_317_906,
        0.970_560_004_029_933_6,
    ];
    let future_exog = vec![0.2, -0.3, 0.4];
    (endog, exog, future_exog)
}

#[test]
fn var_fit_layout_and_coefficients() {
    let (endog, exog, _) = var_sample();
    let fit = compute_var_fit(&endog, 2, &exog, 1, 1).unwrap();
    assert_eq!(fit.n_series, 2);
    assert_eq!(fit.n_exog, 1);
    assert_eq!(fit.order, 1);
    assert_eq!(fit.params.len(), 8);
    assert_eq!(fit.residuals.len(), 18);
    assert_eq!(fit.sigma_u.len(), 4);
    // Regressor-major statsmodels layout: intercept row, exog row,
    // lag-1 row (series 0), lag-1 row (series 1).
    for (actual, expected) in fit.params.iter().zip([
        0.322_279_621_482_764_9,
        -0.112_585_563_218_398_88,
        0.579_470_570_573_225,
        0.011_860_978_284_392_365,
        0.339_844_076_155_889_4,
        0.163_760_889_006_526_3,
        0.471_820_464_078_571_76,
        0.585_026_741_385_760_7,
    ]) {
        assert_close(*actual, expected, 1e-8, "VAR params");
    }
    // Symmetric covariance with positive diagonal.
    assert_eq!(fit.sigma_u[1], fit.sigma_u[2]);
    assert!(fit.sigma_u[0] > 0.0 && fit.sigma_u[3] > 0.0);
    for (actual, expected) in [
        (fit.aic, -13.449_297_011_686_454),
        (fit.bic, -13.273_986_276_276_482),
        (fit.hqic, -13.827_616_997_150_198),
        (fit.fpe, 1.647_828_991_080_663e-6),
    ] {
        assert_close(actual, expected, 1e-8, "VAR criterion");
    }
}

#[test]
fn var_forecast_matches_the_documented_recursion() {
    let (endog, exog, future_exog) = var_sample();
    let actual = compute_var_forecast(&endog, 2, &exog, 1, 1, 3, &future_exog).unwrap();
    let expected = [
        1.108_016_401_146_686_6,
        0.326_749_821_906_584_3,
        0.679_158_513_133_621_7,
        0.256_463_277_740_263_34,
        0.905_880_469_893_880_7,
        0.153_416_305_643_968_08,
    ];
    assert_close_slice(&actual, &expected, 1e-8, "VAR forecast");
}

#[test]
fn var_irf_fevd_layout_and_invariants() {
    let (endog, exog, _) = var_sample();
    let irfs = compute_var_irf_fevd(&endog, 2, &exog, 1, 1, 3).unwrap();
    assert_eq!(irfs.irfs.len(), (3 + 1) * 2 * 2);
    assert_eq!(irfs.fevd.len(), 2 * 3 * 2);
    // Horizon 0 is the lower Cholesky factor of sigma_u.
    let fit = compute_var_fit(&endog, 2, &exog, 1, 1).unwrap();
    let factor = cholesky_lower(&fit.sigma_u, 2).unwrap();
    assert_close_slice(&irfs.irfs[..4], &factor, 1e-8, "VAR IRF h=0");
    // Every response/horizon FEVD row sums to one (shares of the
    // forecast-error variance).
    for response in 0..2 {
        for horizon in 0..3 {
            let row = &irfs.fevd[(response * 3 + horizon) * 2..(response * 3 + horizon + 1) * 2];
            assert_close(row.iter().sum::<f64>(), 1.0, 1e-8, "FEVD share sum");
        }
    }
    // First response, first horizon, first shock pinned exactly.
    assert_close(irfs.fevd[0], 1.0, 1e-8, "FEVD entry");
}

#[test]
fn var_rejects_invalid_inputs_with_stable_codes() {
    let (endog, exog, future_exog) = var_sample();
    // Zero columns.
    assert_eq!(
        compute_var_fit(&endog, 0, &[], 0, 1).unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: 20,
            n_series: 0
        }
    );
    // Column count does not divide the flat input.
    assert_eq!(
        compute_var_fit(&endog[..19], 2, &[], 0, 1).unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: 19,
            n_series: 2
        }
    );
    // Empty matrix.
    assert_eq!(
        compute_var_fit(&[], 2, &[], 0, 1).unwrap_err(),
        SeriesError::EmptyInput
    );
    // Non-finite entry.
    let mut bad = endog.clone();
    bad[3] = f64::NAN;
    assert_eq!(
        compute_var_fit(&bad, 2, &[], 0, 1).unwrap_err(),
        SeriesError::NonFiniteValue { index: 3 }
    );
    // Exog shape must be rows x n_exog.
    assert_eq!(
        compute_var_fit(&endog, 2, &exog[..5], 1, 1).unwrap_err(),
        SeriesError::InvalidExogShape {
            entries: 5,
            observations: 10,
            n_exog: 1
        }
    );
    // Order domain.
    assert_eq!(
        compute_var_fit(&endog, 2, &[], 0, 0).unwrap_err(),
        SeriesError::InvalidVarOrder { order: 0 }
    );
    // One observation beyond the parameters is required:
    // rows - order must exceed 1 + n_exog + k * order.
    assert_eq!(
        compute_var_fit(&endog[..8], 2, &[], 0, 3).unwrap_err(),
        SeriesError::InsufficientObservations {
            observations: 1,
            parameters: 7
        }
    );
    // Forecast horizon and future-exog domain.
    assert_eq!(
        compute_var_forecast(&endog, 2, &exog, 1, 1, 0, &[]).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    // Order is validated before the horizon/periods, matching the
    // documented order.
    assert_eq!(
        compute_var_forecast(&endog, 2, &[], 0, 0, 0, &[]).unwrap_err(),
        SeriesError::InvalidVarOrder { order: 0 }
    );
    assert_eq!(
        compute_var_irf_fevd(&endog, 2, &[], 0, 0, 0).unwrap_err(),
        SeriesError::InvalidVarOrder { order: 0 }
    );
    assert_eq!(
        compute_var_forecast(&endog, 2, &exog, 1, 1, 3, &future_exog[..2]).unwrap_err(),
        SeriesError::InvalidFutureExogShape {
            entries: 2,
            horizon: 3,
            n_exog: 1
        }
    );
    // No exog means the future-exog matrix must be empty.
    assert_eq!(
        compute_var_forecast(&endog, 2, &[], 0, 1, 3, &future_exog).unwrap_err(),
        SeriesError::InvalidFutureExogShape {
            entries: 3,
            horizon: 3,
            n_exog: 0
        }
    );
    // IRF periods domain.
    assert_eq!(
        compute_var_irf_fevd(&endog, 2, &exog, 1, 1, 0).unwrap_err(),
        SeriesError::InvalidPeriods { periods: 0 }
    );
    // A huge periods count is rejected by the closed-form MA budget
    // without looping over it (never a panic; the +1 horizon count is
    // checked on 32-bit hosts too).
    assert!(matches!(
        compute_var_irf_fevd(&endog, 2, &[], 0, 1, u32::MAX).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "var_irf_fevd_series",
            ..
        }
    ));
    // A huge maxlags is an observation-count error (or an arithmetic
    // overflow on a 32-bit host), never a panic.
    assert!(compute_var_select_order(&endog, 2, &[], 0, u32::MAX).is_err());
}

#[test]
fn var_fit_rejects_a_singular_residual_covariance() {
    // y_t = 1 + y_{t-1} fits exactly: zero residuals leave a singular
    // covariance (statsmodels would report -inf criteria / NaNs).
    let endog = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(
        compute_var_fit(&endog, 1, &[], 0, 1).unwrap_err(),
        SeriesError::SingularResidualCovariance
    );
}

#[test]
fn var_fit_work_is_budgeted_before_the_qr() {
    // 20 series x 300 rows x order 10: design entries fit the cap but
    // n_series * rows * params^2 exceeds MAX_QR_WORK.
    let rows = 300;
    let n_series = 20;
    let mut endog = Vec::with_capacity(rows * n_series);
    for row in 0..rows {
        for column in 0..n_series {
            endog.push(((row * 7 + column * 13) % 97) as f64 / 10.0);
        }
    }
    assert!(matches!(
        compute_var_fit(&endog, n_series as u32, &[], 0, 10).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "var_fit_series",
            ..
        }
    ));
}

#[test]
fn var_forecast_work_is_budgeted_before_the_recursion() {
    // 2 series, order 100, 200,000 steps: forecast points fit the cap
    // but steps * k * (1 + n_exog + order * k) exceeds MAX_VAR_VISITS.
    let rows = 320;
    let n_series = 2;
    let mut endog = Vec::with_capacity(rows * n_series);
    for row in 0..rows {
        for column in 0..n_series {
            endog.push(((row * 17 + column * 5) % 89) as f64 / 10.0);
        }
    }
    assert!(matches!(
        compute_var_forecast(&endog, n_series as u32, &[], 0, 100, 200_000, &[]).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "var_forecast_series",
            ..
        }
    ));
}

#[test]
fn var_forecast_work_counts_the_exogenous_term() {
    // 20 series, order 1, 50,000 steps and 20 exogenous columns:
    // steps * k * (1 + n_exog + order * k) = 41,000,000 exceeds
    // MAX_VAR_VISITS, while the endogenous-only count (21,000,000)
    // would pass. Rejected before the fit or the recursion runs.
    let rows = 45;
    let n_series = 20;
    let mut endog = Vec::with_capacity(rows * n_series);
    for row in 0..rows {
        for column in 0..n_series {
            endog.push(((row * 11 + column * 7) % 83) as f64 / 10.0);
        }
    }
    let n_exog = 20;
    let exog: Vec<f64> = (0..rows * n_exog).map(|i| (i % 13) as f64 / 4.0).collect();
    let future = vec![0.5_f64; 50_000 * n_exog];
    assert!(matches!(
        compute_var_forecast(
            &endog,
            n_series as u32,
            &exog,
            n_exog as u32,
            1,
            50_000,
            &future
        )
        .unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "var_forecast_series",
            ..
        }
    ));
}

#[test]
fn var_error_messages_and_codes_are_stable() {
    for (error, code, needle) in [
        (
            SeriesError::InvalidVarShape {
                entries: 3,
                n_series: 2,
            },
            "INVALID_VAR_SHAPE",
            "invalid VAR matrix shape",
        ),
        (
            SeriesError::InvalidVarOrder { order: 0 },
            "INVALID_VAR_ORDER",
            "invalid VAR order",
        ),
        (
            SeriesError::SingularResidualCovariance,
            "SINGULAR_RESIDUAL_COVARIANCE",
            "singular residual covariance",
        ),
        (
            SeriesError::InvalidPeriods { periods: 0 },
            "INVALID_PERIODS",
            "invalid periods",
        ),
    ] {
        assert_eq!(error.code(), code);
        let message = error.to_string();
        assert!(message.contains(needle), "{message}");
    }
}

// -- Johansen cointegration test (§10.18) -------------------------------

/// Deterministic 2-series sample used by the Johansen unit tests
/// (the golden fixture covers full statsmodels parity; these tests pin
/// the layout, the pinned statsmodels 0.15 alignment, the critical
/// values and the error surface).
fn johansen_sample() -> Vec<f64> {
    let n = 40;
    let mut endog = Vec::with_capacity(n * 2);
    for t in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let t = t as f64;
        let first = (0.3 * t).sin() + 0.05 * t;
        let second = (0.2 * t).cos() + 0.04 * t + 0.5 * first + 0.1 * ((t % 3.0) - 1.0);
        endog.push(first);
        endog.push(second);
    }
    endog
}

#[test]
fn johansen_matches_statsmodels_reference_values() {
    let endog = johansen_sample();
    let flat = compute_johansen_cointegration(&endog, 2, 1, 0).unwrap();
    // k=2: eig 2, evec 4, trace 2, max 2, trace CV 6, max CV 6.
    assert_eq!(flat.len(), 22);
    let expected = [
        0.791_309_494_142_737_2,
        0.018_737_211_827_850_32,
        2.303_751_390_944_704_7,
        1.015_591_799_588_519,
        -0.788_723_339_508_471_3,
        -1.301_103_381_604_315_8,
        60.261_081_537_281_45,
        0.718_769_142_655_953_6,
        59.542_312_394_625_49,
        0.718_769_142_655_953_6,
        13.4294,
        15.4943,
        19.9349,
        2.7055,
        3.8415,
        6.6349,
        12.2971,
        14.2639,
        18.52,
        2.7055,
        3.8415,
        6.6349,
    ];
    assert_close_slice(&flat, &expected, 1e-8, "Johansen");
    // Eigenvalues are in decreasing order.
    assert!(flat[0] >= flat[1]);
}

#[test]
fn johansen_k_ar_diff_zero_follows_the_pinned_statsmodels_alignment() {
    // statsmodels 0.15 (the pinned reference) pairs Delta y_t with y_t
    // when k_ar_diff = 0; the crate reproduces that alignment exactly.
    let endog = johansen_sample();
    let flat = compute_johansen_cointegration(&endog, 2, 0, 0).unwrap();
    assert_eq!(flat.len(), 22);
    assert_close_slice(
        &flat[..2],
        &[0.106_218_537_907_847_99, 0.057_286_803_947_702_69],
        1e-8,
        "Johansen k=0 eigenvalues",
    );
    assert_close_slice(
        &flat[6..8],
        &[6.680_199_465_598_491, 2.300_734_118_745_605],
        1e-8,
        "Johansen k=0 trace",
    );
}

#[test]
fn johansen_critical_values_follow_the_rank_and_det_order() {
    let endog = johansen_sample();
    // Two series, constant: rank 0 uses the 2-series row, rank 1 the
    // 1-series row (identical at every det_order for the last rank).
    let constant = compute_johansen_cointegration(&endog, 2, 1, 0).unwrap();
    assert_eq!(
        &constant[10..16],
        &[13.4294, 15.4943, 19.9349, 2.7055, 3.8415, 6.6349]
    );
    assert_eq!(
        &constant[16..22],
        &[12.2971, 14.2639, 18.52, 2.7055, 3.8415, 6.6349]
    );
    // No deterministic term shifts the 2-series trace row.
    let none = compute_johansen_cointegration(&endog, 2, 1, -1).unwrap();
    assert_eq!(&none[10..13], &[10.4741, 12.3212, 16.364]);
    // Linear trend shifts it again.
    let trend = compute_johansen_cointegration(&endog, 2, 1, 1).unwrap();
    assert_eq!(&trend[10..13], &[16.1619, 18.3985, 23.1485]);
}

#[test]
fn johansen_rejects_invalid_inputs_with_stable_codes() {
    let endog = johansen_sample();
    assert_eq!(
        compute_johansen_cointegration(&endog, 2, 1, 2).unwrap_err(),
        SeriesError::InvalidDetOrder { det_order: 2 }
    );
    assert_eq!(
        compute_johansen_cointegration(&endog, 0, 1, 0).unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: 0,
        }
    );
    assert_eq!(
        compute_johansen_cointegration(&endog, 3, 1, 0).unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: 3,
        }
    );
    let mut non_finite = endog.clone();
    non_finite[10] = f64::INFINITY;
    assert_eq!(
        compute_johansen_cointegration(&non_finite, 2, 1, 0).unwrap_err(),
        SeriesError::NonFiniteValue { index: 10 }
    );
    // 13 series is above the critical-value tables' range.
    let wide: Vec<f64> = (0..13 * 20)
        .map(|index| (index % 11) as f64 + 0.5)
        .collect();
    assert_eq!(
        compute_johansen_cointegration(&wide, 13, 0, 0).unwrap_err(),
        SeriesError::UnsupportedSeriesCount {
            n_series: 13,
            limit: 12,
        }
    );
    // A lag beyond the sample leaves no rows.
    assert!(matches!(
        compute_johansen_cointegration(&endog, 2, u32::MAX, 0).unwrap_err(),
        SeriesError::InsufficientObservations { .. }
    ));
    // Duplicated series make the lagged differences collinear.
    let duplicated: Vec<f64> = (0..30)
        .flat_map(|t| {
            #[allow(clippy::cast_precision_loss)]
            let value = (t as f64 * 0.3).sin() + 0.05 * t as f64;
            [value, value]
        })
        .collect();
    assert_eq!(
        compute_johansen_cointegration(&duplicated, 2, 1, 0).unwrap_err(),
        SeriesError::SingularDesign
    );
    // A perfectly linear series leaves zero residual variance for S00.
    assert_eq!(
        compute_johansen_cointegration(&[1.0, 2.0, 3.0, 4.0, 5.0], 1, 0, 0).unwrap_err(),
        SeriesError::SingularResidualCovariance
    );
}

#[test]
fn johansen_rejects_an_oversized_auxiliary_design() {
    // One series, 1,000,002 rows, one lagged difference and a constant:
    // the auxiliary design is 1,000,000 x 3 (3,000,000 entries) while
    // the deterministic work (~22,000,000 units: two QR factorisations
    // of that design plus the moment products and detrending) stays
    // under MAX_JOHANSEN_VISITS, so the design cap is the deciding
    // error.
    let rows = 1_000_002;
    let endog: Vec<f64> = (0..rows)
        .map(|index| {
            #[allow(clippy::cast_precision_loss)]
            let index = index as f64;
            (index % 17.0) + 0.001 * index
        })
        .collect();
    assert!(matches!(
        compute_johansen_cointegration(&endog, 1, 1, 0).unwrap_err(),
        SeriesError::DesignTooLarge { .. }
    ));
}

#[test]
fn johansen_work_is_budgeted_before_allocating() {
    // 12 series, 2,000 rows, 12 lagged differences: the 2 * n_series
    // auxiliary QR factorisations (2 * 12 * T * 146^2) exceed
    // MAX_JOHANSEN_VISITS.
    let rows = 2_000;
    let endog: Vec<f64> = (0..rows * 12)
        .map(|index| (index % 7) as f64 + 0.01 * index as f64)
        .collect();
    assert!(matches!(
        compute_johansen_cointegration(&endog, 12, 12, 0).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "johansen_cointegration_series",
            ..
        }
    ));
}

#[test]
fn johansen_work_counts_every_auxiliary_qr_factorisation() {
    // 12 series, 913 rows, 12 lagged differences and a constant:
    // T = 900, parameters = 145, so the shared design is factorised
    // 2 * 12 times at 900 * 146^2 units each. The old single-pair
    // charge (2 * T * 146^2 ~ 38,400,000) fit MAX_JOHANSEN_VISITS, but
    // the aggregate (~460,000,000) does not. The auxiliary design
    // (131,400 entries) and the moment products (259,200) are small,
    // so only the repeated QR work can reject the call.
    let rows = 913;
    let endog: Vec<f64> = (0..rows * 12)
        .map(|index| (index % 7) as f64 + 0.01 * index as f64)
        .collect();
    assert!(matches!(
        compute_johansen_cointegration(&endog, 12, 12, 0).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "johansen_cointegration_series",
            ..
        }
    ));
}

#[test]
fn johansen_error_messages_and_codes_are_stable() {
    for (error, code, needle) in [
        (
            SeriesError::InvalidDetOrder { det_order: -3 },
            "INVALID_DET_ORDER",
            "invalid det_order",
        ),
        (
            SeriesError::UnsupportedSeriesCount {
                n_series: 13,
                limit: 12,
            },
            "UNSUPPORTED_SERIES_COUNT",
            "unsupported series count",
        ),
    ] {
        assert_eq!(error.code(), code);
        let message = error.to_string();
        assert!(message.contains(needle), "{message}");
    }
}

// ---------------------------------------------------------------------
// Unobserved-components structural models (§10.16).
// ---------------------------------------------------------------------

/// One deterministic non-constant series long enough for every menu entry.
fn uc_series() -> (Vec<i64>, Vec<f64>) {
    let timestamps: Vec<i64> = (0..30).map(|index| index * 1_000).collect();
    let values: Vec<f64> = (0..30)
        .map(|t| {
            #[allow(clippy::cast_precision_loss)]
            let t = t as f64;
            20.0 + 0.2 * t + 3.0 * (t % 12.0) + (t % 5.0)
        })
        .collect();
    (timestamps, values)
}

#[test]
fn unobserved_components_model_menu_layout_and_determinism() {
    let (timestamps, values) = uc_series();
    // (model, seasonal, cycle, ar order, fitted parameter count)
    let cases = [
        ("irregular", 0, false, 0, 1_usize),
        ("local level", 0, false, 0, 2),
        ("local linear trend", 0, false, 0, 3),
        ("smooth trend", 0, false, 0, 2),
        ("local linear trend", 12, false, 0, 4),
        ("local level", 6, false, 0, 3),
        ("local level", 0, true, 0, 5),
        ("smooth trend", 4, true, 0, 6),
        ("local level", 0, false, 3, 6),
    ];
    for (model, seasonal, cycle, ar_order, parameters) in cases {
        let result = compute_uc_forecast(
            &timestamps,
            &values,
            model,
            seasonal,
            cycle,
            ar_order,
            4,
            0.05,
        )
        .unwrap_or_else(|error| panic!("{model} {seasonal} {cycle} {ar_order}: {error}"));
        let flat = result.clone().into_flat();
        assert_eq!(
            flat.len(),
            3 * 4 + 3 + parameters,
            "{model} {seasonal} {cycle} {ar_order}"
        );
        assert!(flat.iter().all(|value| value.is_finite()));
        // The multi-start search is deterministic: no randomness.
        let repeat = compute_uc_forecast(
            &timestamps,
            &values,
            model,
            seasonal,
            cycle,
            ar_order,
            4,
            0.05,
        )
        .unwrap()
        .into_flat();
        assert_eq!(flat, repeat, "{model}: fit must be deterministic");
    }
}

#[test]
fn unobserved_components_reject_degenerate_inputs() {
    let (timestamps, values) = uc_series();
    let run = |values: &[f64],
               timestamps: &[i64],
               model: &str,
               seasonal: u32,
               ar_order: u32,
               horizon: u32,
               alpha: f64| {
        compute_uc_forecast(
            timestamps, values, model, seasonal, false, ar_order, horizon, alpha,
        )
        .unwrap_err()
    };
    assert_eq!(
        run(&[3.0; 30], &timestamps, "local level", 0, 0, 1, 0.05),
        SeriesError::ZeroVariance
    );
    assert_eq!(
        run(&values[..5], &timestamps[..5], "local level", 0, 0, 1, 0.05),
        SeriesError::InsufficientSamples {
            required: 10,
            actual: 5
        }
    );
    let mut non_finite = values.clone();
    non_finite[3] = f64::NAN;
    assert_eq!(
        run(&non_finite, &timestamps, "local level", 0, 0, 1, 0.05),
        SeriesError::NonFiniteValue { index: 3 }
    );
    assert_eq!(
        run(&values, &timestamps, "local quadratic trend", 0, 0, 1, 0.05),
        SeriesError::UnknownUcModel("local quadratic trend".to_owned())
    );
    assert_eq!(
        run(&values, &timestamps, "local level", 1, 0, 1, 0.05),
        SeriesError::InvalidPeriod {
            period: 1,
            observations: 30
        }
    );
    // A huge caller period must be the documented domain error on every
    // target: on 32-bit wasm `2 * seasonal` would overflow usize.
    assert_eq!(
        run(&values, &timestamps, "local level", u32::MAX, 0, 1, 0.05),
        SeriesError::InvalidPeriod {
            period: u32::MAX,
            observations: 30
        }
    );
    assert_eq!(
        run(
            &values[..20],
            &timestamps[..20],
            "local level",
            12,
            0,
            1,
            0.05
        ),
        SeriesError::InvalidPeriod {
            period: 12,
            observations: 20
        }
    );
    assert_eq!(
        run(&values, &timestamps, "local level", 0, 4, 1, 0.05),
        SeriesError::InvalidUcArOrder { order: 4 }
    );
    assert_eq!(
        run(&values, &timestamps, "local level", 0, 0, 0, 0.05),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    assert_eq!(
        run(&values, &timestamps, "local level", 0, 0, 1, 2.0),
        SeriesError::InvalidConfintAlpha { alpha: 2.0 }
    );
}

#[test]
fn unobserved_components_ar_mapping_is_the_levinson_recursion() {
    // Partial autocorrelations map to AR coefficients by the Levinson
    // recursion: [0.5, -0.3] -> [0.65, -0.3] (independently derived:
    // phi_11 = 0.5, phi_22 = -0.3, phi_21 = phi_11 - phi_22 * phi_11).
    let coefficients = crate::arima::pacf_to_coeffs(&[0.5, -0.3]);
    assert_eq!(coefficients.len(), 2);
    assert!((coefficients[0] - 0.65).abs() < 1e-12);
    assert!((coefficients[1] + 0.3).abs() < 1e-12);
    assert!(crate::arima::pacf_to_coeffs(&[]).is_empty());
}

#[test]
fn unobserved_components_error_codes_are_stable() {
    for (error, code) in [
        (
            SeriesError::UnknownUcModel("bogus".to_owned()),
            "UNKNOWN_UC_MODEL",
        ),
        (
            SeriesError::InvalidUcArOrder { order: 9 },
            "INVALID_UC_AR_ORDER",
        ),
    ] {
        assert_eq!(error.code(), code);
        assert!(error.boundary_message().starts_with(&format!("[{code}] ")));
    }
}

#[test]
fn unobserved_components_work_budget_rejects_a_long_seasonal_model() {
    let timestamps: Vec<i64> = (0..5_000).map(|index| index * 1_000).collect();
    let values: Vec<f64> = (0..5_000)
        .map(|t| {
            #[allow(clippy::cast_precision_loss)]
            let t = t as f64;
            (t % 12.0) + t * 1e-3
        })
        .collect();
    assert!(matches!(
        compute_uc_forecast(
            &timestamps,
            &values,
            "local linear trend",
            12,
            false,
            0,
            1,
            0.05
        )
        .unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "unobserved_components_forecast_series",
            ..
        }
    ));
}

// ---------------------------------------------------------------------
// Conditional heteroskedasticity: ARCH-LM and GARCH(1,1) (§10.17).
// ---------------------------------------------------------------------

/// One deterministic heteroskedastic series used by the volatility tests.
fn volatility_series() -> (Vec<i64>, Vec<f64>) {
    let timestamps: Vec<i64> = (0..80).map(|index| index * 1_000).collect();
    let values: Vec<f64> = (0..80)
        .map(|t| {
            #[allow(clippy::cast_precision_loss)]
            let t = t as f64;
            ((t * 13.0) % 23.0) - 11.0
                + if (t as usize).is_multiple_of(2) {
                    3.0
                } else {
                    -4.0
                }
        })
        .collect();
    (timestamps, values)
}

#[test]
fn arch_lm_and_garch_wrappers_ok_paths_run_natively() {
    let (timestamps, values) = volatility_series();
    let arch_lm = arch_lm_test_series(&timestamps, &values, 3).unwrap();
    assert_eq!(arch_lm.len(), 5);
    assert_eq!(arch_lm[4], 3.0);
    assert!(arch_lm.iter().all(|value| value.is_finite()));
    assert!((0.0..=1.0).contains(&arch_lm[1]));
    assert!((0.0..=1.0).contains(&arch_lm[3]));
    // Default lag sentinel (statsmodels min(10, n // 5) = 10 here).
    let arch_lm_default = arch_lm_test_series(&timestamps, &values, 0).unwrap();
    assert_eq!(arch_lm_default[4], 10.0);
    let garch = garch_volatility_series(&timestamps, &values, 5).unwrap();
    assert_eq!(garch.len(), 8 + values.len() + 5);
    assert!(garch.iter().all(|value| value.is_finite()));
    assert!(garch[4] >= 0.0 && garch[4] < 1.0, "persistence in [0, 1)");
    assert!(garch[8..].iter().all(|value| *value > 0.0));
    let gjr = gjr_garch_volatility_series(&timestamps, &values, 5).unwrap();
    assert_eq!(gjr.len(), 9 + values.len() + 5);
    assert!(gjr.iter().all(|value| value.is_finite()));
    assert!(gjr[5] >= 0.0 && gjr[5] < 1.0, "persistence in [0, 1)");
    assert!(gjr[9..].iter().all(|value| *value > 0.0));
    let egarch = egarch_volatility_series(&timestamps, &values, 5).unwrap();
    assert_eq!(egarch.len(), 9 + values.len() + 5);
    assert!(egarch.iter().all(|value| value.is_finite()));
    assert!(
        egarch[5] >= 0.0 && egarch[5] < 1.0,
        "egarch persistence in [0, 1)"
    );
    assert!(egarch[9..].iter().all(|value| *value > 0.0));
}

#[test]
fn arch_lm_matches_statsmodels_on_a_literal_series() {
    // statsmodels het_arch([4, 1, 9, 2, 7, 3, 8, 1, 6, 5, 2, 9], nlags=2)
    // from the pinned reference stack.
    let timestamps: Vec<i64> = (0..12).map(|index| index * 1_000).collect();
    let values = [4.0, 1.0, 9.0, 2.0, 7.0, 3.0, 8.0, 1.0, 6.0, 5.0, 2.0, 9.0];
    let result = compute_arch_lm(&timestamps, &values, 2).unwrap();
    assert_eq!(result.lags, 2);
    assert_close(result.statistic, 7.210_268_423_814_094, 1e-8, "LM");
    assert_close(result.p_value, 0.027_183_796_179_087_75, 1e-8, "LM p");
    assert_close(result.f_statistic, 9.046_009_909_617_06, 1e-8, "F");
    assert_close(result.f_p_value, 0.011_467_492_464_106_761, 1e-8, "F p");
}

#[test]
fn arch_and_garch_reject_degenerate_inputs() {
    // Error paths go through the compute layer: the exported wrappers
    // build a JsValue there, which is a WASM extern (see the boundary
    // sweep's native impl note).
    let (timestamps, values) = volatility_series();
    assert_eq!(
        compute_arch_lm(&timestamps, &values, 80).unwrap_err(),
        SeriesError::LagTooLarge {
            max_lag: 80,
            max_allowed: 79
        }
    );
    let constant = [5.0_f64; 80];
    assert_eq!(
        compute_arch_lm(&timestamps, &constant, 1).unwrap_err(),
        SeriesError::ZeroVariance
    );
    assert_eq!(
        compute_garch_volatility(&timestamps, &constant, 1).unwrap_err(),
        SeriesError::ZeroVariance
    );
    assert_eq!(
        compute_garch_volatility(&timestamps, &values, 0).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    assert_eq!(
        compute_garch_volatility(&timestamps[..9], &values[..9], 1).unwrap_err(),
        SeriesError::InsufficientSamples {
            required: 10,
            actual: 9
        }
    );
    assert_eq!(
        compute_gjr_garch_volatility(&timestamps, &constant, 1).unwrap_err(),
        SeriesError::ZeroVariance
    );
    assert_eq!(
        compute_gjr_garch_volatility(&timestamps, &values, 0).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    assert_eq!(
        compute_gjr_garch_volatility(&timestamps[..9], &values[..9], 1).unwrap_err(),
        SeriesError::InsufficientSamples {
            required: 10,
            actual: 9
        }
    );
    assert_eq!(
        compute_egarch_volatility(&timestamps, &constant, 1).unwrap_err(),
        SeriesError::ZeroVariance
    );
    assert_eq!(
        compute_egarch_volatility(&timestamps, &values, 0).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    assert_eq!(
        compute_egarch_volatility(&timestamps[..9], &values[..9], 1).unwrap_err(),
        SeriesError::InsufficientSamples {
            required: 10,
            actual: 9
        }
    );
}

#[test]
fn garch_error_codes_are_stable() {
    for (error, code, needle) in [
        (
            SeriesError::NonPositiveVariance { index: 4 },
            "NON_POSITIVE_VARIANCE",
            "non-positive conditional variance",
        ),
        (
            SeriesError::GarchNonConvergence,
            "GARCH_NON_CONVERGENCE",
            "GARCH optimisation did not converge",
        ),
    ] {
        assert_eq!(error.code(), code);
        let message = error.to_string();
        assert!(message.contains(needle), "{message}");
    }
}

#[test]
fn garch_fit_work_budget_rejects_a_long_series() {
    // starts * floor evaluations * n = 5 * 100 * 100_000 exceeds
    // MAX_GARCH_FIT_VISITS (40,000,000).
    let n = 100_000;
    let timestamps: Vec<i64> = (0..n).map(|index| index * 1_000).collect();
    let values: Vec<f64> = (0..n)
        .map(|t| {
            #[allow(clippy::cast_precision_loss)]
            let t = t as f64;
            (t % 7.0) - 3.0
                + if (t as usize).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
        })
        .collect();
    assert!(matches!(
        compute_garch_volatility(&timestamps, &values, 1).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "garch_volatility_series",
            ..
        }
    ));
    assert!(matches!(
        compute_gjr_garch_volatility(&timestamps, &values, 1).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "gjr_garch_volatility_series",
            ..
        }
    ));
    assert!(matches!(
        compute_egarch_volatility(&timestamps, &values, 1).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "egarch_volatility_series",
            ..
        }
    ));
}

#[test]
fn vecm_fit_and_forecast_match_the_statsmodels_reference() {
    // statsmodels 0.15 `VECM(y, k_ar_diff=1, coint_rank=1,
    // deterministic="co").fit()` / `.predict(4)` on a seeded 2-series
    // cointegrated sample (40 observations), cross-checked against the
    // independent NumPy transcription used by the fixture generator.
    const ENDOG: [f64; 80] = [
        1.6262999288467939,
        1.1149730301460212,
        2.2898058691693253,
        1.5814531460002055,
        2.286008716069642,
        1.686552763185431,
        0.2838289849544798,
        0.23690893478464853,
        0.12108992196700669,
        0.14103474170515143,
        -0.23286353110238442,
        -0.005014636563327887,
        -0.34413380439224983,
        -0.1821323492383369,
        -0.8807748699037655,
        -0.707488117793202,
        -1.152390197173456,
        -0.940868869470328,
        -1.4315586372599038,
        -1.0805317657999696,
        -2.6173288599493305,
        -1.9621609167451735,
        -1.7487450395429807,
        -1.335459113325724,
        -0.8418880314373665,
        -0.7628943650243276,
        0.8688053477539719,
        0.567535920966778,
        0.9556542375981969,
        0.5073591050299895,
        0.2903924413580156,
        0.2706103234705757,
        -0.058554097115760095,
        -0.03228904649248411,
        -1.875703706298658,
        -1.2682740442491005,
        -0.7675358295470083,
        -0.5250937308543556,
        -1.9997621535983436,
        -1.0500055302747415,
        -2.8885467250533097,
        -2.0079244611335025,
        -3.0656375937562275,
        -2.3686616261825115,
        -1.732604488541711,
        -1.2069782082566771,
        -1.2986822502583801,
        -0.9768541755498217,
        -2.567404644356613,
        -1.6266052208824935,
        -3.197863406900989,
        -2.2341489259381446,
        -2.5723855569984133,
        -1.8644343035277735,
        -2.8546130178552382,
        -1.9967881076924427,
        -3.4732351796528076,
        -2.39741469004818,
        -3.5531627170187052,
        -2.591636356738717,
        -3.1044973841141927,
        -2.1530678001371832,
        -0.9359596689430001,
        -0.7370326261125283,
        -2.2854675276729473,
        -1.6306315912511276,
        -2.719471023342013,
        -1.9550378617460265,
        -3.6518210134879108,
        -2.659135961504961,
        -6.0516613814403275,
        -4.234856667471782,
        -6.978758715062851,
        -4.845000635137225,
        -8.042042133292677,
        -5.598240630164851,
        -7.08254919527186,
        -4.943504976572633,
        -6.935720787034214,
        -4.817921708803862,
    ];
    const BETA: [f64; 2] = [1.0, -1.433755570799288];
    const ALPHA: [f64; 2] = [1.847774436455374, 1.795259548066834];
    const GAMMA: [f64; 4] = [
        -0.46730059166456894,
        0.670223909519936,
        -0.28057372500578925,
        0.4214716115863092,
    ];
    const DET_COEF: [f64; 2] = [-0.2876293740614965, -0.20885441685249173];
    const SIGMA: [f64; 4] = [
        0.9218058425075621,
        0.6175219064685186,
        0.6175219064685186,
        0.4231898495294607,
    ];
    const CRITERIA: [f64; 3] = [-4.26323942754379, -3.8753900739243834, -4.12524559235125];
    const FORECAST: [f64; 8] = [
        -7.259529531683338,
        -5.065307465609779,
        -7.556319113609579,
        -5.282399521467362,
        -7.818698780922431,
        -5.468331838769224,
        -8.068510188775864,
        -5.643242356192655,
    ];
    let fit = compute_vecm_fit(&ENDOG, 2, &[], 0, 1, 1, "co").unwrap();
    assert_close_slice(&fit.beta, &BETA, 1e-8, "beta");
    assert_close_slice(&fit.alpha, &ALPHA, 1e-8, "alpha");
    assert_close_slice(&fit.gamma, &GAMMA, 1e-8, "gamma");
    assert_close_slice(&fit.det_coef, &DET_COEF, 1e-8, "det_coef");
    assert_close_slice(&fit.sigma_u, &SIGMA, 1e-8, "sigma_u");
    assert_close_slice(&[fit.aic, fit.bic, fit.hqic], &CRITERIA, 1e-8, "criteria");
    let forecast = compute_vecm_forecast(&ENDOG, 2, &[], 0, 1, 1, "co", 4, &[]).unwrap();
    assert_close_slice(&forecast, &FORECAST, 1e-8, "forecast");
}

/// Deterministic 2-series cointegrated sample for the VECM unit tests
/// (a fixed LCG drives two common trends plus stationary noise, so the
/// moment matrices are well conditioned and the values reproducible).
fn vecm_sample() -> Vec<f64> {
    let n = 60;
    let mut state = 12_345_u64;
    let mut noise = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = ((state >> 33) as f64) / ((1_u64 << 31) as f64);
        unit - 1.0
    };
    let mut level_a = 0.0_f64;
    let mut level_b = 0.0_f64;
    let mut endog = Vec::with_capacity(n * 2);
    for _ in 0..n {
        level_a += noise();
        level_b += noise();
        endog.push(level_a + 0.1 * noise());
        endog.push(level_b + 0.5 * level_a + 0.1 * noise());
    }
    endog
}

#[test]
fn vecm_rank_zero_reduces_to_differenced_var_ols() {
    let endog = vecm_sample();
    let n = endog.len() / 2;
    let fit = compute_vecm_fit(&endog, 2, &[], 0, 1, 0, "co").unwrap();
    // Rank 0: no cointegration vectors or loadings.
    assert!(fit.beta.is_empty() && fit.alpha.is_empty() && fit.det_coef_coint.is_empty());
    // The same model fitted by the VAR export on the differenced series
    // (intercept plus one lag): its params are [intercept, lag 1] and
    // its sigma_u is unbiased, while the VECM reports the ML covariance.
    let mut differences = Vec::with_capacity((n - 1) * 2);
    for row in 1..n {
        for series in 0..2 {
            differences.push(endog[row * 2 + series] - endog[(row - 1) * 2 + series]);
        }
    }
    let reference = compute_var_fit(&differences, 2, &[], 0, 1).unwrap();
    let t_rows = differences.len() / 2 - 1;
    let parameters = 1 + 2;
    let df_resid = t_rows - parameters;
    #[allow(clippy::cast_precision_loss)]
    let correction = df_resid as f64 / t_rows as f64;
    for equation in 0..2 {
        assert_close(
            fit.det_coef[equation],
            reference.params[equation],
            1e-8,
            "rank-0 intercept",
        );
        for series in 0..2 {
            assert_close(
                fit.gamma[equation * 2 + series],
                reference.params[(1 + series) * 2 + equation],
                1e-8,
                "rank-0 gamma",
            );
        }
    }
    for index in 0..4 {
        assert_close(
            fit.sigma_u[index],
            reference.sigma_u[index] * correction,
            1e-8,
            "rank-0 sigma",
        );
    }
    // No lagged differences, rank 0, no deterministic terms: m = 0, so
    // every criterion is the log-determinant itself.
    let degenerate = compute_vecm_fit(&endog, 2, &[], 0, 0, 0, "n").unwrap();
    assert_eq!(degenerate.aic, degenerate.bic);
    assert_eq!(degenerate.aic, degenerate.hqic);
}

#[test]
fn vecm_deterministic_menu_maps_to_statsmodels_spellings() {
    let none = parse_vecm_deterministic(" n ").unwrap();
    assert!(none == parse_vecm_deterministic("").unwrap());
    assert!(none == parse_vecm_deterministic("nc").unwrap());
    assert_eq!(none.outside_columns() + none.inside_columns(), 0);
    for (spelling, outside, inside) in [
        ("co", 1, 0),
        ("ci", 0, 1),
        ("lo", 1, 0),
        ("li", 0, 1),
        ("coli", 1, 1),
        ("cili", 0, 2),
        ("colo", 2, 0),
        ("cilo", 1, 1),
    ] {
        let terms = parse_vecm_deterministic(spelling).unwrap();
        assert_eq!(terms.outside_columns(), outside, "{spelling}");
        assert_eq!(terms.inside_columns(), inside, "{spelling}");
    }
    assert_eq!(
        parse_vecm_deterministic("cico"),
        Err(SeriesError::UnknownDeterministic("cico".to_owned()))
    );
    // The inside constant is estimated in `det_coef_coint`; the outside
    // one in `det_coef`; a rank-1 fit keeps beta's first row at 1.
    let endog = vecm_sample();
    let inside = compute_vecm_fit(&endog, 2, &[], 0, 1, 1, "ci").unwrap();
    assert_eq!(inside.det_coef_coint.len(), 1);
    assert!(inside.det_coef.is_empty());
    assert_close(inside.beta[0], 1.0, 1e-12, "inside beta normalisation");
    let outside = compute_vecm_fit(&endog, 2, &[], 0, 1, 1, "co").unwrap();
    assert!(outside.det_coef_coint.is_empty());
    assert_eq!(outside.det_coef.len(), 2);
    assert_close(outside.beta[0], 1.0, 1e-12, "outside beta normalisation");
}

#[test]
fn vecm_rejects_invalid_inputs_with_stable_codes() {
    let endog = vecm_sample();
    assert_eq!(
        compute_vecm_fit(&endog, 0, &[], 0, 1, 0, "co").unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: 0,
        }
    );
    assert_eq!(
        compute_vecm_fit(&endog[..7], 2, &[], 0, 1, 0, "co").unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: 7,
            n_series: 2,
        }
    );
    let mut non_finite = endog.clone();
    non_finite[3] = f64::NAN;
    assert_eq!(
        compute_vecm_fit(&non_finite, 2, &[], 0, 1, 0, "co").unwrap_err(),
        SeriesError::NonFiniteValue { index: 3 }
    );
    assert_eq!(
        compute_vecm_fit(&endog, 2, &[1.0], 1, 1, 0, "co").unwrap_err(),
        SeriesError::InvalidExogShape {
            entries: 1,
            observations: 60,
            n_exog: 1,
        }
    );
    assert_eq!(
        compute_vecm_fit(&endog, 2, &[], 0, 1, 3, "co").unwrap_err(),
        SeriesError::InvalidCointRank {
            rank: 3,
            n_series: 2,
        }
    );
    assert_eq!(
        compute_vecm_fit(&endog, 2, &[], 0, 1, 1, "xx").unwrap_err(),
        SeriesError::UnknownDeterministic("xx".to_owned())
    );
    assert!(matches!(
        compute_vecm_fit(&endog, 2, &[], 0, u32::MAX, 1, "co").unwrap_err(),
        SeriesError::InsufficientObservations { .. }
    ));
    assert!(matches!(
        compute_vecm_forecast(&endog, 2, &[], 0, 1, 1, "co", 0, &[]).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    ));
    assert!(matches!(
        compute_vecm_forecast(&endog, 2, &[], 0, 1, 1, "co", 2, &[1.0]).unwrap_err(),
        SeriesError::InvalidFutureExogShape { .. }
    ));
    // Rank k with an inside trend and two lagged differences is valid.
    let full = compute_vecm_fit(&endog, 2, &[], 0, 2, 2, "cili").unwrap();
    assert_eq!(full.beta.len(), 4);
    assert_eq!(full.det_coef_coint.len(), 4);
    // A constant exogenous column duplicates the "co" constant: the
    // short-run design is singular (statsmodels would pseudo-invert).
    let constant_exog = vec![1.0; endog.len() / 2];
    assert_eq!(
        compute_vecm_fit(&endog, 2, &constant_exog, 1, 1, 1, "co").unwrap_err(),
        SeriesError::SingularDesign
    );
    // Two estimation rows for three series leave the level moment
    // matrix singular (statsmodels would return a NaN factor).
    let short: Vec<f64> = (0..9)
        .map(|index| {
            #[allow(clippy::cast_precision_loss)]
            let value = index as f64;
            value + 0.5 * ((index % 3) as f64)
        })
        .collect();
    assert_eq!(
        compute_vecm_fit(&short, 3, &[], 0, 0, 1, "n").unwrap_err(),
        SeriesError::SingularResidualCovariance
    );
}

#[test]
fn vecm_work_is_budgeted_before_allocating() {
    // 12 series over 2,000 rows with 12 lagged differences:
    // (3*12 + d) * T * (q + 1)^2 is far above 40,000,000.
    let rows = 2_000;
    let endog: Vec<f64> = (0..rows * 12)
        .map(|index| {
            #[allow(clippy::cast_precision_loss)]
            let value = index as f64;
            (value % 7.0) + 0.01 * value
        })
        .collect();
    for error in [
        compute_vecm_fit(&endog, 12, &[], 0, 12, 1, "co").unwrap_err(),
        compute_vecm_forecast(&endog, 12, &[], 0, 12, 1, "co", 1, &[]).unwrap_err(),
    ] {
        assert!(matches!(
            error,
            SeriesError::TooMuchWork {
                operation: "vecm_fit_series" | "vecm_forecast_series",
                ..
            }
        ));
    }
    // The forecast point cap is checked before the prediction budget.
    let sample = vecm_sample();
    assert!(matches!(
        compute_vecm_forecast(&sample, 2, &[], 0, 1, 1, "co", u32::MAX, &[]).unwrap_err(),
        SeriesError::TooManyForecasts { .. }
    ));
    // The prediction budget is separate from the fit budget and checked
    // before the fit: 1,000 lagged differences over 2 series and 100,000
    // steps is ~4e8 matrix multiply-add terms.
    let rows = 3002;
    let wide: Vec<f64> = (0..rows * 2)
        .map(|index| {
            #[allow(clippy::cast_precision_loss)]
            let value = index as f64;
            (value * 0.37).sin() + 0.001 * value
        })
        .collect();
    assert!(matches!(
        compute_vecm_forecast(&wide, 2, &[], 0, 1_000, 1, "n", 100_000, &[]).unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "vecm_forecast_series",
            ..
        }
    ));
}

#[test]
fn vecm_checks_work_budget_before_output_cap() {
    // Documented order (§10.19): work budget -> design cap -> output cap.
    // Two rows of 1,000 series at rank 0 have a flat output of
    // K^2 + 3 = 1,000,003 entries (over MAX_MULTISERIES_ENTRIES), but the
    // eigen sweep alone is 128 * K^3 work, far over MAX_VECM_VISITS: the
    // work error must win (checking the output cap first returned
    // TOO_MANY_ENTRIES).
    let endog = vec![0.0_f64; 2_000];
    assert!(matches!(
        compute_vecm_fit(&endog, 1_000, &[], 0, 0, 0, "n").unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "vecm_fit_series",
            ..
        }
    ));
}

#[test]
fn vecm_output_cap_is_exact_at_its_boundary() {
    // K*q + (2K + d)*r + K^2 + 3 = 999,996 + 1 + 3 entries at exactly the
    // cap for one series with 999,996 short-run columns (rank 0). After the
    // work check the cap is subsumed by the budget for every reachable
    // shape, so its boundary is pinned directly.
    let entries = fit_output_entries(1, 999_996, 0, 0).unwrap();
    assert_eq!(entries, MAX_MULTISERIES_ENTRIES);
    assert_eq!(check_output_cap(entries), Ok(()));
    assert_eq!(
        check_output_cap(entries + 1).unwrap_err(),
        SeriesError::TooManyEntries {
            count: 1_000_001,
            limit: MAX_MULTISERIES_ENTRIES,
        }
    );
    // The formula is the actual flat length of a fitted model: K=2,
    // q=3 (one lagged difference plus an outside constant), d=0, r=1
    // gives 6 + 4 + 4 + 3 = 17.
    let sample = vecm_sample();
    let flat_len = compute_vecm_fit(&sample, 2, &[], 0, 1, 1, "co")
        .unwrap()
        .into_flat()
        .len();
    assert_eq!(fit_output_entries(2, 3, 0, 1).unwrap(), flat_len);
    assert_eq!(flat_len, 17);
}

#[test]
fn vecm_error_messages_and_codes_are_stable() {
    let rank = SeriesError::InvalidCointRank {
        rank: 4,
        n_series: 3,
    };
    assert_eq!(rank.code(), "INVALID_COINT_RANK");
    assert!(rank.to_string().contains("invalid cointegration rank 4"));
    let deterministic = SeriesError::UnknownDeterministic("zz".to_owned());
    assert_eq!(deterministic.code(), "UNKNOWN_DETERMINISTIC");
    assert!(deterministic
        .to_string()
        .contains("unknown deterministic terms"));
}

/// Deterministic stationary 2-series sample for the VARMAX tests: a
/// stable VAR(1) with a fixed pseudo-noise sequence (no RNG dependency).
fn varmax_sample(rows: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(rows * 2);
    let mut state = [0.3_f64, -0.2_f64];
    for t in 0..rows {
        let noise = [
            (t * 7 % 11) as f64 / 5.0 - 1.0,
            (t * 13 % 17) as f64 / 8.0 - 1.0,
        ];
        let next = [
            0.5 * state[0] + 0.1 * state[1] + noise[0],
            -0.2 * state[0] + 0.3 * state[1] + noise[1],
        ];
        values.push(next[0]);
        values.push(next[1]);
        state = next;
    }
    values
}

#[test]
fn varmax_fit_returns_the_documented_layout() {
    let endog = varmax_sample(60);
    let output = compute_varmax_fit(&endog, 2, &[], 0, 1, 1, "c").unwrap();
    // k = 2, d = 1, p = q = 1, e = 0: m = 2 + 4 + 4 + 3 = 13.
    let parameters = 13;
    assert_eq!(output.len(), 2 * parameters + 4);
    assert!(output.iter().all(|value| value.is_finite()));
    // The Cholesky diagonal of the covariance block is strictly positive.
    let sigma = &output[10..13];
    assert!(sigma[0] > 0.0 && sigma[2] > 0.0);
    // The criteria are consistent with the returned likelihood.
    let log_likelihood = output[2 * parameters];
    let aic = output[2 * parameters + 1];
    assert!((aic - (-2.0 * log_likelihood + 2.0 * parameters as f64)).abs() < 1e-8);
}

#[test]
fn varmax_accepts_every_documented_trend_spelling() {
    let endog = varmax_sample(40);
    // (spelling, trend terms per equation): ""/"n" none, "c" constant,
    // "t" linear, "ct"/"tc" both.
    let spellings = [
        ("", 0_usize),
        ("n", 0),
        ("c", 1),
        ("t", 1),
        ("ct", 2),
        ("tc", 2),
    ];
    let mut outputs = Vec::new();
    for (spelling, terms) in spellings {
        // k = 2, p = 1, q = 0, e = 0: m = 2 * terms + 4 + 3.
        let parameters = 2 * terms + 7;
        let output = compute_varmax_fit(&endog, 2, &[], 0, 1, 0, spelling)
            .unwrap_or_else(|error| panic!("trend {spelling:?} rejected: {error}"));
        assert_eq!(output.len(), 2 * parameters + 4, "trend {spelling:?}");
        assert!(output.iter().all(|value| value.is_finite()));
        outputs.push((spelling, output));
    }
    // Aliases map to the same trend specification.
    assert_eq!(outputs[0].1, outputs[1].1, "\"\" and \"n\"");
    assert_eq!(outputs[4].1, outputs[5].1, "\"ct\" and \"tc\"");
    // The trend block actually enters the parameter vector.
    assert_ne!(outputs[1].1[..7], outputs[2].1[..7], "none vs constant");
    assert_ne!(outputs[2].1[..9], outputs[3].1[..9], "constant vs linear");
    assert_eq!(
        compute_varmax_fit(&endog, 2, &[], 0, 1, 0, "quadratic").unwrap_err(),
        SeriesError::UnknownTrend("quadratic".to_owned())
    );
}

#[test]
fn varmax_forecast_returns_the_documented_layout() {
    let endog = varmax_sample(60);
    let steps = 4;
    let point = compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", steps, &[], 0.0).unwrap();
    assert_eq!(point.len(), steps as usize * 2);
    assert!(point.iter().all(|value| value.is_finite()));
    let intervals =
        compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", steps, &[], 0.05).unwrap();
    assert_eq!(intervals.len(), 3 * steps as usize * 2);
    for step in 0..steps as usize * 2 {
        assert!(intervals[point.len() + step] <= intervals[step]);
        assert!(intervals[step] <= intervals[2 * point.len() + step]);
    }
}

#[test]
fn varmax_rejects_invalid_inputs_with_stable_codes() {
    let endog = varmax_sample(40);
    assert_eq!(
        compute_varmax_fit(&[], 2, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::EmptyInput
    );
    assert_eq!(
        compute_varmax_fit(&endog, 0, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: 80,
            n_series: 0
        }
    );
    assert_eq!(
        compute_varmax_fit(&endog[..7], 2, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::InvalidVarShape {
            entries: 7,
            n_series: 2
        }
    );
    // A single point (one row) has no residual degrees of freedom.
    assert!(matches!(
        compute_varmax_fit(&[1.0, 2.0], 2, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::InsufficientObservations { .. }
    ));
    // Too short for the state order and parameter count.
    assert!(matches!(
        compute_varmax_fit(&endog[..8], 2, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::InsufficientObservations { .. }
    ));
    assert_eq!(
        compute_varmax_fit(&endog, 2, &[], 0, 0, 1, "c").unwrap_err(),
        SeriesError::InvalidVarmaxOrder { p: 0, q: 1 }
    );
    assert_eq!(
        compute_varmax_fit(&endog, 2, &[], 0, 1, 0, "quadratic").unwrap_err(),
        SeriesError::UnknownTrend("quadratic".to_owned())
    );
    let mut non_finite = endog.clone();
    non_finite[3] = f64::NAN;
    assert_eq!(
        compute_varmax_fit(&non_finite, 2, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::NonFiniteValue { index: 3 }
    );
    // Exogenous matrix shape.
    assert_eq!(
        compute_varmax_fit(&endog, 2, &[1.0], 1, 1, 0, "c").unwrap_err(),
        SeriesError::InvalidExogShape {
            entries: 1,
            observations: 40,
            n_exog: 1
        }
    );
    // Forecast-only domains.
    assert_eq!(
        compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", 0, &[], 0.0).unwrap_err(),
        SeriesError::InvalidHorizon { horizon: 0 }
    );
    assert!(matches!(
        compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", 3, &[1.0], 0.0).unwrap_err(),
        SeriesError::InvalidFutureExogShape { .. }
    ));
    assert_eq!(
        compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", 3, &[], 1.5).unwrap_err(),
        SeriesError::InvalidConfintAlpha { alpha: 1.5 }
    );
}

#[test]
fn varmax_fits_a_rank_deficient_two_step_start() {
    // Regression: these shapes pass the documented observation gate but
    // the two-step OLS design has fewer rows than regressors, which used
    // to fail the whole call with an undocumented SINGULAR_DESIGN.
    // 6 points, 1 series, VARMAX(3, 0): 3 OLS rows for 4 regressors.
    let endog = [0.4, 1.1, 0.2, 1.5, 0.7, 2.0];
    let output = compute_varmax_fit(&endog, 1, &[], 0, 3, 0, "c").unwrap();
    assert!(output.iter().all(|value| value.is_finite()));
    // A constant exogenous column duplicates the constant trend: the
    // design is rank-deficient even with enough rows.
    let sample = varmax_sample(40);
    let constant_exog = vec![1.0_f64; 40];
    let output = compute_varmax_fit(&sample, 2, &constant_exog, 1, 1, 0, "c").unwrap();
    assert!(output.iter().all(|value| value.is_finite()));
    // A small shape grid over short samples: every call is a value or a
    // stable error, never SINGULAR_DESIGN from the start.
    for &n_series in &[1_u32, 2] {
        for &ar_order in &[1_u32, 2, 3] {
            for &ma_order in &[0_u32, 1] {
                for &rows in &[6_usize, 8, 12] {
                    let endog: Vec<f64> = (0..rows * n_series as usize)
                        .map(|index| ((index * 7 + 3) % 19) as f64 / 4.0 - 2.0)
                        .collect();
                    match compute_varmax_fit(&endog, n_series, &[], 0, ar_order, ma_order, "c") {
                        Ok(output) => assert!(output.iter().all(|value| value.is_finite())),
                        Err(error) => assert_ne!(
                            error,
                            SeriesError::SingularDesign,
                            "n_series={n_series} p={ar_order} q={ma_order} rows={rows}"
                        ),
                    }
                }
            }
        }
    }
}

#[test]
fn varmax_rejects_a_singular_starting_covariance() {
    // A perfect linear fit leaves zero residuals, so the starting
    // innovation covariance is singular (statsmodels would return NaN
    // standard errors or raise LinAlgError).
    let endog = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(
        compute_varmax_fit(&endog, 1, &[], 0, 1, 0, "c").unwrap_err(),
        SeriesError::SingularResidualCovariance
    );
}

#[test]
fn varmax_rejects_a_non_stationary_fit() {
    // An explosive series with no deterministic trend drives the AR
    // polynomial onto the stationarity boundary: the retraction is
    // exhausted and the call fails with the documented
    // NON_STATIONARY_SYSTEM instead of returning an unstable model or
    // NaN.
    let mut endog = vec![1.0_f64];
    for _ in 0..60 {
        let last = *endog.last().unwrap();
        endog.push(last * 1.05 + 0.1);
    }
    assert_eq!(
        compute_varmax_fit(&endog, 1, &[], 0, 1, 0, "n").unwrap_err(),
        SeriesError::NonStationarySystem
    );
}

#[test]
fn varmax_reports_finite_standard_errors_for_a_varma_1_2_fit() {
    // Regression: the raw observed-information Hessian of a VARMAX(1, 2)
    // fit can be singular or indefinite at the optimum (some perturbed
    // points are not evaluable), which used to fail the whole export with
    // NON_FINITE_RESULT after a successful MLE. The eigenvalue-clipped
    // fallback must still report finite standard errors.
    let endog = varmax_sample(60);
    let output = compute_varmax_fit(&endog, 2, &[], 0, 1, 2, "c").unwrap();
    assert!(output.iter().all(|value| value.is_finite()));
}

#[test]
fn varmax_forecast_rejects_a_non_finite_interval() {
    let endog = varmax_sample(40);
    // alpha / 2 underflows to zero for the smallest subnormal alpha, so
    // the normal quantile is not finite: the export errors with the
    // stable code instead of returning NaN bounds.
    assert_eq!(
        compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", 2, &[], f64::from_bits(1))
            .unwrap_err(),
        SeriesError::NonFiniteResult
    );
}

#[test]
fn varmax_forecast_caps_the_interval_output() {
    let endog = varmax_sample(40);
    // 2 series x 400,000 steps = 800,000 forecast points stay under the
    // point cap, but the [forecasts, lower, upper] layout would be
    // 2,400,000 entries: the interval request errors before any fit
    // instead of returning an over-cap array.
    assert_eq!(
        compute_varmax_forecast(&endog, 2, &[], 0, 1, 0, "c", 400_000, &[], 0.05).unwrap_err(),
        SeriesError::TooManyEntries {
            count: 2_400_000,
            limit: MAX_MULTISERIES_ENTRIES,
        }
    );
}

#[test]
fn varmax_work_is_budgeted_before_the_fit() {
    // 4000 rows x 12 series x VARMAX(8, 4): the filter's dense state work
    // (state dimension 144) exceeds MAX_VARMAX_FIT_VISITS before any
    // optimisation starts.
    let rows = 4000;
    let n_series = 12;
    let endog: Vec<f64> = (0..rows * n_series)
        .map(|index| (index * 7 % 97) as f64 / 10.0)
        .collect();
    assert!(matches!(
        compute_varmax_fit(&endog, n_series as u32, &[], 0, 8, 4, "c").unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "varmax_fit_series",
            ..
        }
    ));
    assert!(matches!(
        compute_varmax_forecast(&endog, n_series as u32, &[], 0, 8, 4, "c", 3, &[], 0.0)
            .unwrap_err(),
        SeriesError::TooMuchWork {
            operation: "varmax_forecast_series",
            ..
        }
    ));
}

#[test]
fn varmax_error_messages_and_codes_are_stable() {
    let order = SeriesError::InvalidVarmaxOrder { p: 0, q: 2 };
    assert_eq!(order.code(), "INVALID_VARMAX_ORDER");
    assert!(order.to_string().contains("invalid VARMAX order"));
    let trend = SeriesError::UnknownTrend("zz".to_owned());
    assert_eq!(trend.code(), "UNKNOWN_TREND");
    assert!(trend.to_string().contains("unknown trend"));
    let boundary = SeriesError::NonStationarySystem;
    assert_eq!(boundary.code(), "NON_STATIONARY_SYSTEM");
    assert!(boundary.to_string().contains("not stationary"));
}

#[test]
fn node_flat_wrappers_are_exercised() {
    let ts: Vec<i64> = (0..12).map(|i| i * 1000).collect();
    let values: Vec<f64> = vec![1.0, 2.0, 1.5, 2.5, 1.2, 2.2, 1.7, 2.7, 1.4, 2.4, 1.9, 2.9];
    assert!(crate::compute_seasonal_naive_forecast_flat(&ts, &values, 2, 2).is_ok());
    assert!(crate::compute_simple_exponential_smoothing_forecast_flat(&ts, &values, 2).is_ok());
    assert!(crate::compute_holt_forecast_flat(&ts, &values, 2).is_ok());
    assert!(crate::compute_holt_winters_forecast_flat(&ts, &values, 2, 2, "additive").is_ok());
    assert!(crate::compute_ar_forecast_flat(&ts, &values, 1, 2).is_ok());
    assert!(crate::compute_theta_forecast_flat(&ts, &values, 2, 2, false).is_ok());
    assert!(crate::compute_ets_forecast_flat(&ts, &values, 2, 2, "", 0.05).is_ok());
    assert!(
        crate::compute_uc_forecast_flat(&ts, &values, "local level", 0, false, 0, 2, 0.05).is_ok()
    );
    assert!(crate::compute_arima_forecast_flat(
        &ts,
        &values,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.05,
    )
    .is_ok());
    assert!(crate::compute_ar_exog_forecast_flat(&ts, &values, 1, 2, &[], 0, &[], 0.05).is_ok());
    assert!(crate::compute_ar_direct_forecast_flat(&ts, &values, 1, 2, &[], 0, &[], 0.05).is_ok());
    assert!(crate::compute_var_forecast_flat(&values, 1, &[], 0, 1, 2, &[]).is_ok());
    assert!(crate::compute_garch_forecast_flat(&ts, &values, 2).is_ok());
}
