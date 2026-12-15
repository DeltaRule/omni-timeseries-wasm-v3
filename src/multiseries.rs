//! Opt-in ordering, deduplication, and multi-series operations over
//! flat inputs (`docs/data-contract.md` §10.5): stable sort,
//! deduplication by an explicit policy, concatenation of a partition,
//! N-way merge/join (`"inner"`/`"outer"`/`"left"`), and alignment of
//! several series onto an explicit grid or the inferred lattice.
//!
//! These are the *only* operations that accept unsorted/duplicated
//! input or more than one series: every pre-existing export keeps the
//! strict single-series validation of `validate_series` unchanged, and
//! callers compose — sort, then deduplicate, then feed the one strict
//! series to the established exports. None of these operations fills
//! a gap: merge/alignment take an explicit missing policy (`"error"`
//! or `"drop_row"`) and never emit NaN, so any imputation happens in
//! an explicit upstream step (e.g. `upsample_series_linear`) before
//! alignment, never inside it.

use std::cmp::Ordering;

use crate::calendar::{compute_inferred_grid_timestamps, parse_zone};
use crate::error::SeriesError;
use crate::limits::MAX_MULTISERIES_ENTRIES;
use crate::validation::{
    finite_checked, mean_from_sum, validate_series, validate_timestamps, validate_values,
};

/// A single transformed series computed internally; never exposed as
/// a struct. The WASM wrappers return only `values` (the crate's
/// flat-surface rule): the matching `timestamps_ms` are a documented
/// deterministic function of the inputs (sorted / sorted-unique /
/// concatenated), which JS callers reconstruct exactly (see
/// `docs/data-contract.md` §10.5). Native tests assert both arrays.
#[derive(Debug, PartialEq)]
pub(crate) struct TransformedSeries {
    pub(crate) timestamps_ms: Vec<i64>,
    pub(crate) values: Vec<f64>,
}

/// Several series aligned onto shared row timestamps, computed
/// internally; never exposed as a struct. `values` is flat row-major
/// (`rows x n_series`): row `r`, column `c` sits at
/// `values[r * n_series + c]` and belongs to `timestamps_ms[r]`.
#[derive(Debug, PartialEq)]
pub(crate) struct AlignedSeries {
    pub(crate) timestamps_ms: Vec<i64>,
    pub(crate) values: Vec<f64>,
}

/// Sort direction selectable through the `&str` argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SortDirection {
    /// `"ascending"`: smallest timestamp first.
    Ascending,
    /// `"descending"`: largest timestamp first.
    Descending,
}

/// Parse the sort direction argument (trimmed, case-sensitive, no
/// empty-string default).
pub(crate) fn parse_sort_direction(direction: &str) -> Result<SortDirection, SeriesError> {
    match direction.trim() {
        "ascending" => Ok(SortDirection::Ascending),
        "descending" => Ok(SortDirection::Descending),
        other => Err(SeriesError::UnknownSortDirection(other.to_owned())),
    }
}

/// Duplicate-timestamp policy selectable through the `&str` argument
/// (`deduplicate_series`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DedupePolicy {
    /// `"error"`: any duplicated timestamp is an error.
    Error,
    /// `"first"`: keep the first sample per timestamp (original order).
    First,
    /// `"last"`: keep the last sample per timestamp (original order).
    Last,
    /// `"mean"`: arithmetic mean of each duplicate group.
    Mean,
    /// `"sum"`: sum of each duplicate group.
    Sum,
    /// `"min"`: smallest value of each duplicate group.
    Min,
    /// `"max"`: largest value of each duplicate group.
    Max,
    /// `"count"`: group size as a float (the `count` aggregation).
    Count,
}

/// Parse the deduplication policy argument (trimmed, case-sensitive,
/// no empty-string default).
pub(crate) fn parse_dedupe_policy(policy: &str) -> Result<DedupePolicy, SeriesError> {
    match policy.trim() {
        "error" => Ok(DedupePolicy::Error),
        "first" => Ok(DedupePolicy::First),
        "last" => Ok(DedupePolicy::Last),
        "mean" => Ok(DedupePolicy::Mean),
        "sum" => Ok(DedupePolicy::Sum),
        "min" => Ok(DedupePolicy::Min),
        "max" => Ok(DedupePolicy::Max),
        "count" => Ok(DedupePolicy::Count),
        other => Err(SeriesError::UnknownDedupePolicy(other.to_owned())),
    }
}

/// Join mode selectable through the `&str` argument (`merge_series`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinMode {
    /// `"inner"`: timestamps present in every series.
    Inner,
    /// `"outer"`: timestamps present in at least one series.
    Outer,
    /// `"left"`: timestamps of the first (leftmost) series.
    Left,
}

/// Parse the join-mode argument (trimmed, case-sensitive, no
/// empty-string default).
pub(crate) fn parse_join_mode(mode: &str) -> Result<JoinMode, SeriesError> {
    match mode.trim() {
        "inner" => Ok(JoinMode::Inner),
        "outer" => Ok(JoinMode::Outer),
        "left" => Ok(JoinMode::Left),
        other => Err(SeriesError::UnknownJoinMode(other.to_owned())),
    }
}

/// Gap/missing policy for merge/alignment rows (`&str` at the
/// boundary). There is deliberately no fill policy here: filling is
/// imputation, owned by explicit upstream steps, never by alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingPolicy {
    /// `"error"`: a row missing any series errors atomically.
    Error,
    /// `"drop_row"`: rows missing any series are omitted.
    DropRow,
}

/// Parse the missing-policy argument (trimmed, case-sensitive, no
/// empty-string default).
pub(crate) fn parse_missing_policy(policy: &str) -> Result<MissingPolicy, SeriesError> {
    match policy.trim() {
        "error" => Ok(MissingPolicy::Error),
        "drop_row" => Ok(MissingPolicy::DropRow),
        other => Err(SeriesError::UnknownMissingPolicy(other.to_owned())),
    }
}

/// Per-series `(timestamps, values)` slices of one flat partition.
type SeriesChunks<'a> = Vec<(&'a [i64], &'a [f64])>;

/// Structural validation for the single-series operations that accept
/// any timestamp order: equal lengths, non-empty, finite values.
/// Order/duplicates are the operation's whole subject, so — unlike
/// [`validate_series`] — no ordering check happens here.
fn validate_unordered_series(timestamps_ms: &[i64], values: &[f64]) -> Result<(), SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    if timestamps_ms.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    validate_values(values)
}

/// Split flat inputs into per-series slices per `series_lengths`
/// (each entry the sample count of one sub-series, in order).
/// Deterministic order: length mismatch, empty inputs, an empty
/// `series_lengths`, a zero-length entry (first such index), then a
/// partition-sum mismatch. Per-series ordering/finiteness is checked
/// separately by [`validate_partitioned_strict`] so the partition
/// shape errors keep this precedence.
fn partition_series<'a>(
    timestamps_ms: &'a [i64],
    values: &'a [f64],
    series_lengths: &[u32],
) -> Result<SeriesChunks<'a>, SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    if timestamps_ms.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    if series_lengths.is_empty() {
        return Err(SeriesError::InvalidSeriesPartition {
            partitioned: 0,
            total: timestamps_ms.len(),
        });
    }
    for (series_index, &length) in series_lengths.iter().enumerate() {
        if length == 0 {
            return Err(SeriesError::EmptySeries { series_index });
        }
    }
    let mut partitioned: u128 = 0;
    for &length in series_lengths {
        partitioned += u128::from(length);
    }
    let total = u128::try_from(timestamps_ms.len()).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if partitioned != total {
        return Err(SeriesError::InvalidSeriesPartition {
            partitioned,
            total: timestamps_ms.len(),
        });
    }
    let mut chunks = Vec::with_capacity(series_lengths.len());
    let mut offset: usize = 0;
    for &length in series_lengths {
        let count = usize::try_from(length).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let end = offset
            .checked_add(count)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let chunk_timestamps = timestamps_ms
            .get(offset..end)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let chunk_values = values
            .get(offset..end)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        chunks.push((chunk_timestamps, chunk_values));
        offset = end;
    }
    Ok(chunks)
}

/// Require every partitioned sub-series to be a valid strict series
/// (non-empty by construction, strictly increasing, finite). Error
/// indices inside a sub-series are relative to that sub-series.
fn validate_partitioned_strict(chunks: &[(&[i64], &[f64])]) -> Result<(), SeriesError> {
    for &(chunk_timestamps, chunk_values) in chunks {
        validate_series(chunk_timestamps, chunk_values)?;
    }
    Ok(())
}

/// `(timestamp_ms, original_index, value)` triples in stable sorted
/// order. Stability is contractual and implemented explicitly: equal
/// timestamps always keep their original relative order, in both
/// directions (descending reverses the timestamp comparison only —
/// it is *not* a reversed ascending sort, which would flip equal
/// keys). This matches pandas `sort_values(kind="stable")` /
/// `NumPy` `argsort(kind="stable")`.
fn stable_sorted_pairs(
    timestamps_ms: &[i64],
    values: &[f64],
    direction: SortDirection,
) -> Vec<(i64, usize, f64)> {
    let mut pairs: Vec<(i64, usize, f64)> = timestamps_ms
        .iter()
        .zip(values.iter().copied())
        .enumerate()
        .map(|(index, (&timestamp, value))| (timestamp, index, value))
        .collect();
    pairs.sort_by(|left, right| {
        let by_timestamp = match direction {
            SortDirection::Ascending => left.0.cmp(&right.0),
            SortDirection::Descending => right.0.cmp(&left.0),
        };
        if by_timestamp == Ordering::Equal {
            left.1.cmp(&right.1)
        } else {
            by_timestamp
        }
    });
    pairs
}

/// Sort a series by timestamp, ascending or descending.
///
/// Output rows follow the stable rule of [`stable_sorted_pairs`]:
/// equal timestamps retain their original relative order in both
/// directions. Duplicates are retained (that is what deduplication
/// is for). The output timestamps are the input timestamps in that
/// order — ascending: the sorted input axis; descending: its exact
/// reverse (equal timestamps are indistinguishable, so the stable
/// rule only bites in the values).
pub(crate) fn compute_sorted_series(
    timestamps_ms: &[i64],
    values: &[f64],
    direction: &str,
) -> Result<TransformedSeries, SeriesError> {
    validate_unordered_series(timestamps_ms, values)?;
    let direction = parse_sort_direction(direction)?;
    let pairs = stable_sorted_pairs(timestamps_ms, values, direction);
    let mut sorted_timestamps = Vec::with_capacity(pairs.len());
    let mut sorted_values = Vec::with_capacity(pairs.len());
    for (timestamp, _, value) in pairs {
        sorted_timestamps.push(timestamp);
        sorted_values.push(value);
    }
    Ok(TransformedSeries {
        timestamps_ms: sorted_timestamps,
        values: sorted_values,
    })
}

/// Aggregate one duplicate group (same timestamp, original relative
/// order) under `policy`. `"error"` never reaches here with a group
/// larger than one (the caller errors first); a singleton group
/// passes its sole value through every policy unchanged (`"count"`
/// yields `1.0`).
fn aggregate_duplicate_group(
    group: &[(i64, usize, f64)],
    policy: DedupePolicy,
) -> Result<f64, SeriesError> {
    let first = group.first().ok_or(SeriesError::EmptyInput)?.2;
    match policy {
        DedupePolicy::Error | DedupePolicy::First => Ok(first),
        DedupePolicy::Last => {
            let last = group.last().ok_or(SeriesError::EmptyInput)?.2;
            Ok(last)
        }
        DedupePolicy::Mean | DedupePolicy::Sum => {
            let sum: f64 = group.iter().map(|sample| sample.2).sum();
            if policy == DedupePolicy::Mean {
                mean_from_sum(sum, group.len())
            } else {
                finite_checked(sum)
            }
        }
        DedupePolicy::Min => {
            let mut minimum = first;
            for sample in group.iter().skip(1) {
                if sample.2 < minimum {
                    minimum = sample.2;
                }
            }
            finite_checked(minimum)
        }
        DedupePolicy::Max => {
            let mut maximum = first;
            for sample in group.iter().skip(1) {
                if sample.2 > maximum {
                    maximum = sample.2;
                }
            }
            finite_checked(maximum)
        }
        DedupePolicy::Count => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "count of an in-memory group is far below 2^53, so f64 is exact here"
            )]
            let count = group.len() as f64;
            finite_checked(count)
        }
    }
}

/// Deduplicate a series on timestamps under the caller-chosen
/// `policy`. The series is first stable-sorted ascending (so output
/// rows are in strictly increasing timestamp order and feed the
/// strict exports directly), then each maximal run of equal
/// timestamps collapses to one row: `"error"` errors on the first
/// such run (its index is the original input index of the run's
/// second sample — the first repeat in original relative order),
/// `"first"`/`"last"` keep the group's first/last sample in original
/// relative order (pandas `drop_duplicates(keep=...)` after a stable
/// sort; equally `groupby(...).first()/last()` on the sorted index),
/// and `"mean"`/`"sum"`/`"min"`/`"max"`/`"count"` aggregate the group
/// (pandas `groupby(level=0).agg(...)`, whose sorted index matches
/// the output order). Aggregates are finite-checked: an overflowing
/// group sum errors the whole call.
pub(crate) fn compute_deduplicated_series(
    timestamps_ms: &[i64],
    values: &[f64],
    policy: &str,
) -> Result<TransformedSeries, SeriesError> {
    validate_unordered_series(timestamps_ms, values)?;
    let policy = parse_dedupe_policy(policy)?;
    let pairs = stable_sorted_pairs(timestamps_ms, values, SortDirection::Ascending);
    let mut unique_timestamps = Vec::new();
    let mut deduped_values = Vec::new();
    let mut group_start: usize = 0;
    while group_start < pairs.len() {
        let timestamp = pairs
            .get(group_start)
            .ok_or(SeriesError::ArithmeticOverflow)?
            .0;
        let mut group_end = group_start + 1;
        while pairs
            .get(group_end)
            .is_some_and(|sample| sample.0 == timestamp)
        {
            group_end += 1;
        }
        let group = pairs
            .get(group_start..group_end)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        if policy == DedupePolicy::Error && group.len() > 1 {
            let repeated_index = group.get(1).ok_or(SeriesError::ArithmeticOverflow)?.1;
            return Err(SeriesError::DuplicateTimestamp {
                index: repeated_index,
                timestamp_ms: timestamp,
            });
        }
        deduped_values.push(aggregate_duplicate_group(group, policy)?);
        unique_timestamps.push(timestamp);
        group_start = group_end;
    }
    Ok(TransformedSeries {
        timestamps_ms: unique_timestamps,
        values: deduped_values,
    })
}

/// Concatenate a partition of series (stacked in partition order,
/// like pandas `concat(axis=0)`): each sub-series must itself be a
/// valid strict series, but the stacked result is *not* sorted or
/// deduplicated across boundaries — overlapping timestamps at the
/// seams are the caller's to resolve with `sort_series` +
/// `deduplicate_series` afterwards. The value of this export is the
/// explicit flat-partition validation, not a reordering.
pub(crate) fn compute_concatenated_series(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
) -> Result<TransformedSeries, SeriesError> {
    let chunks = partition_series(timestamps_ms, values, series_lengths)?;
    validate_partitioned_strict(&chunks)?;
    Ok(TransformedSeries {
        timestamps_ms: timestamps_ms.to_vec(),
        values: values.to_vec(),
    })
}

/// Exact-timestamp lookup in one strict (sorted) sub-series.
fn lookup_value(chunk_timestamps: &[i64], chunk_values: &[f64], target_ms: i64) -> Option<f64> {
    let position = chunk_timestamps.binary_search(&target_ms).ok()?;
    chunk_values.get(position).copied()
}

/// Assemble flat row-major values for `row_timestamps` (ascending)
/// across `chunks` under `missing_policy`. The entry cap is checked
/// before the lookup loop; `"error"` reports the first missing
/// sample in row-major order; `"drop_row"` omits incomplete rows; a
/// result with no complete rows is an `EmptyResult` error. Never
/// fills: a value appears only where the series observed that exact
/// timestamp.
fn assemble_rows(
    chunks: &SeriesChunks<'_>,
    row_timestamps: &[i64],
    missing_policy: MissingPolicy,
) -> Result<AlignedSeries, SeriesError> {
    let entries = u128::try_from(row_timestamps.len())
        .map_err(|_| SeriesError::ArithmeticOverflow)?
        * u128::try_from(chunks.len()).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if entries
        > u128::try_from(MAX_MULTISERIES_ENTRIES).map_err(|_| SeriesError::ArithmeticOverflow)?
    {
        return Err(SeriesError::TooManyEntries {
            count: entries,
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }
    let mut aligned_timestamps = Vec::new();
    let mut aligned_values: Vec<f64> = Vec::new();
    for &row_timestamp in row_timestamps {
        let mut row_values: Vec<f64> = Vec::with_capacity(chunks.len());
        let mut missing: Option<usize> = None;
        for (series_index, &(chunk_timestamps, chunk_values)) in chunks.iter().enumerate() {
            match lookup_value(chunk_timestamps, chunk_values, row_timestamp) {
                Some(value) => row_values.push(value),
                None => {
                    missing = Some(series_index);
                    break;
                }
            }
        }
        if let Some(series_index) = missing {
            match missing_policy {
                MissingPolicy::Error => {
                    return Err(SeriesError::MissingSample {
                        series_index,
                        timestamp_ms: row_timestamp,
                    });
                }
                MissingPolicy::DropRow => continue,
            }
        }
        aligned_timestamps.push(row_timestamp);
        aligned_values.extend(row_values);
    }
    if aligned_timestamps.is_empty() {
        return Err(SeriesError::EmptyResult);
    }
    Ok(AlignedSeries {
        timestamps_ms: aligned_timestamps,
        values: aligned_values,
    })
}

/// Whether a sorted strict axis contains `target_ms`.
fn axis_contains(axis: &[i64], target_ms: i64) -> bool {
    axis.binary_search(&target_ms).is_ok()
}

/// Timestamp set of an N-way join: `"inner"` = intersection of all
/// axes, `"outer"` = union, `"left"` = the first series' axis. All
/// returned ascending (each input axis is already ascending).
fn join_row_timestamps(chunks: &SeriesChunks<'_>, join_mode: JoinMode) -> Vec<i64> {
    match join_mode {
        JoinMode::Left => chunks
            .first()
            .map_or_else(Vec::new, |first_chunk| first_chunk.0.to_vec()),
        JoinMode::Outer => {
            let mut union: Vec<i64> = Vec::new();
            for &(chunk_timestamps, _) in chunks {
                union.extend_from_slice(chunk_timestamps);
            }
            union.sort_unstable();
            union.dedup();
            union
        }
        JoinMode::Inner => {
            let first_axis = chunks.first().map_or(&[][..], |chunk| chunk.0);
            first_axis
                .iter()
                .copied()
                .filter(|&timestamp| {
                    chunks
                        .iter()
                        .all(|&(axis, _)| axis_contains(axis, timestamp))
                })
                .collect()
        }
    }
}

/// Merge/join several series on timestamps (pandas `merge` on the
/// index / `join` semantics, N-way): rows are the [`JoinMode`] row
/// set in ascending timestamp order, columns are the series in
/// partition order, values flat row-major. Each sub-series must be
/// strictly valid (sort/deduplicate upstream first). `"inner"` rows
/// are present everywhere by construction; `"outer"`/`"left"` rows
/// may miss samples, governed by `missing_policy` (`"error"` — the
/// first missing sample errors — or `"drop_row"`, which omits the
/// row; with `"left"`/`"outer"` that is the pandas
/// merge-then-`dropna` result). No value is ever filled.
pub(crate) fn compute_merged_series(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
    join_mode: &str,
    missing_policy: &str,
) -> Result<AlignedSeries, SeriesError> {
    let chunks = partition_series(timestamps_ms, values, series_lengths)?;
    validate_partitioned_strict(&chunks)?;
    let join_mode = parse_join_mode(join_mode)?;
    let missing_policy = parse_missing_policy(missing_policy)?;
    let row_timestamps = join_row_timestamps(&chunks, join_mode);
    assemble_rows(&chunks, &row_timestamps, missing_policy)
}

/// Align several series onto an explicit common grid (the pandas
/// `reindex(grid)` shape): rows are `grid_timestamps_ms` in order
/// (which must itself be a valid strict axis), columns the series in
/// partition order, values flat row-major. A grid point contributes
/// a row only where *every* series observed that exact timestamp —
/// alignment never interpolates: to align interpolated series, run
/// the explicit interpolation (`upsample_series_linear`) per series
/// onto the same grid first, then align. Missing grid points follow
/// `missing_policy`; no complete rows is an `EmptyResult` error.
pub(crate) fn compute_aligned_series(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
    grid_timestamps_ms: &[i64],
    missing_policy: &str,
) -> Result<AlignedSeries, SeriesError> {
    let chunks = partition_series(timestamps_ms, values, series_lengths)?;
    validate_partitioned_strict(&chunks)?;
    validate_timestamps(grid_timestamps_ms)?;
    let missing_policy = parse_missing_policy(missing_policy)?;
    assemble_rows(&chunks, grid_timestamps_ms, missing_policy)
}

/// Align several series onto their common inferred lattice: the grid
/// in `zone` inferred from the pooled timestamps (sorted union of
/// all sub-series axes; missing lattice points allowed, the
/// §10.4 precedence) from the earliest to the latest pooled sample
/// inclusive, then exact-match rows under `missing_policy` as in
/// [`compute_aligned_series`]. Every pooled timestamp must lie on
/// that lattice (checked; an off-lattice sample is an
/// `IrregularFrequency` error at its pooled index). Callers
/// reconstruct the row timestamps as the lattice points counting
/// from the earliest pooled sample (§10.4 reconstruction); with
/// `"error"` every series must cover the whole lattice, so gappy
/// series need an explicit upstream imputation/interpolation or
/// `"drop_row"`.
pub(crate) fn compute_aligned_onto_inferred_grid(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
    zone_text: &str,
    missing_policy: &str,
) -> Result<AlignedSeries, SeriesError> {
    let chunks = partition_series(timestamps_ms, values, series_lengths)?;
    validate_partitioned_strict(&chunks)?;
    let zone = parse_zone(zone_text)?;
    let missing_policy = parse_missing_policy(missing_policy)?;
    let mut pooled: Vec<i64> = Vec::new();
    for &(chunk_timestamps, _) in &chunks {
        pooled.extend_from_slice(chunk_timestamps);
    }
    pooled.sort_unstable();
    pooled.dedup();
    let grid = compute_inferred_grid_timestamps(&pooled, zone)?;
    for (pooled_index, &timestamp) in pooled.iter().enumerate() {
        if !axis_contains(&grid, timestamp) {
            return Err(SeriesError::IrregularFrequency {
                index: pooled_index,
            });
        }
    }
    assemble_rows(&chunks, &grid, missing_policy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SeriesError;
    use crate::resampling::compute_upsample_linear;

    #[test]
    fn sort_series_is_stable_in_both_directions() {
        // Equal timestamps (1000 twice, 2000 twice) keep their original
        // relative order ascending *and* descending: descending is not
        // a reversed ascending sort (which would flip each group).
        let timestamps = [2_000_i64, 1_000, 2_000, 1_000, 3_000];
        let values = [20.0, 11.0, 21.0, 12.0, 30.0];
        let ascending = compute_sorted_series(&timestamps, &values, "ascending")
            .unwrap_or_else(|error| panic!("ascending sort failed: {error}"));
        assert_eq!(
            ascending.timestamps_ms,
            vec![1_000, 1_000, 2_000, 2_000, 3_000]
        );
        assert_eq!(ascending.values, vec![11.0, 12.0, 20.0, 21.0, 30.0]);
        let descending = compute_sorted_series(&timestamps, &values, "descending")
            .unwrap_or_else(|error| panic!("descending sort failed: {error}"));
        assert_eq!(
            descending.timestamps_ms,
            vec![3_000, 2_000, 2_000, 1_000, 1_000]
        );
        assert_eq!(descending.values, vec![30.0, 20.0, 21.0, 11.0, 12.0]);
        // Single point and already-sorted input pass through.
        let single = compute_sorted_series(&[42], &[1.5], "descending")
            .unwrap_or_else(|error| panic!("single sort failed: {error}"));
        assert_eq!(single.values, vec![1.5]);
    }

    #[test]
    fn multiseries_error_codes_and_messages_are_stable() {
        // Every new variant renders its stable `[CODE] ` boundary
        // message natively (the sweep covers most via boundary_message;
        // the entry-cap arm is pinned directly here).
        for (error, code) in [
            (
                SeriesError::UnknownSortDirection("x".to_owned()),
                "UNKNOWN_SORT_DIRECTION",
            ),
            (
                SeriesError::UnknownDedupePolicy("x".to_owned()),
                "UNKNOWN_DEDUPE_POLICY",
            ),
            (
                SeriesError::UnknownJoinMode("x".to_owned()),
                "UNKNOWN_JOIN_MODE",
            ),
            (
                SeriesError::UnknownMissingPolicy("x".to_owned()),
                "UNKNOWN_MISSING_POLICY",
            ),
            (
                SeriesError::InvalidSeriesPartition {
                    partitioned: 1,
                    total: 2,
                },
                "INVALID_SERIES_PARTITION",
            ),
            (SeriesError::EmptySeries { series_index: 1 }, "EMPTY_SERIES"),
            (
                SeriesError::MissingSample {
                    series_index: 2,
                    timestamp_ms: 1_000,
                },
                "MISSING_SAMPLE",
            ),
            (SeriesError::EmptyResult, "EMPTY_RESULT"),
            (
                SeriesError::TooManyEntries {
                    count: 1_000_001,
                    limit: 1_000_000,
                },
                "TOO_MANY_ENTRIES",
            ),
        ] {
            let message = error.boundary_message();
            assert!(
                message.starts_with(&format!("[{code}] ")),
                "unexpected boundary message: {message}"
            );
        }
        assert_eq!(
            SeriesError::TooManyEntries {
                count: 1_000_001,
                limit: MAX_MULTISERIES_ENTRIES,
            }
            .to_string(),
            "too many entries: 1000001 requested, limit is 1000000"
        );
    }

    #[test]
    fn sort_series_rejects_invalid_inputs_and_direction() {
        assert_eq!(
            compute_sorted_series(&[], &[], "ascending").unwrap_err(),
            SeriesError::EmptyInput
        );
        assert!(matches!(
            compute_sorted_series(&[0, 1], &[1.0], "ascending").unwrap_err(),
            SeriesError::LengthMismatch { .. }
        ));
        assert_eq!(
            compute_sorted_series(&[0, 1], &[1.0, f64::NAN], "ascending").unwrap_err(),
            SeriesError::NonFiniteValue { index: 1 }
        );
        assert_eq!(
            compute_sorted_series(&[0, 1], &[1.0, 2.0], "sideways").unwrap_err(),
            SeriesError::UnknownSortDirection("sideways".to_owned())
        );
        // Trimmed spellings are accepted (the crate-wide option rule).
        assert!(compute_sorted_series(&[1, 0], &[2.0, 1.0], " ascending ").is_ok());
    }

    #[test]
    fn deduplicate_series_policies_match_groupby_semantics() {
        // Groups in original relative order: ts 1000 -> [1, 2] (idx 1,5),
        // ts 2000 -> [30, 10, 20] (idx 0,2,4), ts 3000 -> [99].
        let timestamps = [2_000_i64, 1_000, 2_000, 3_000, 2_000, 1_000];
        let values = [30.0, 1.0, 10.0, 99.0, 20.0, 2.0];
        let expected_timestamps = vec![1_000, 2_000, 3_000];
        for (policy, expected_values) in [
            ("first", vec![1.0, 30.0, 99.0]),
            ("last", vec![2.0, 20.0, 99.0]),
            ("mean", vec![1.5, 20.0, 99.0]),
            ("sum", vec![3.0, 60.0, 99.0]),
            ("min", vec![1.0, 10.0, 99.0]),
            ("max", vec![2.0, 30.0, 99.0]),
            ("count", vec![2.0, 3.0, 1.0]),
        ] {
            let deduped = compute_deduplicated_series(&timestamps, &values, policy)
                .unwrap_or_else(|error| panic!("dedupe {policy} failed: {error}"));
            assert_eq!(deduped.timestamps_ms, expected_timestamps, "{policy} axis");
            assert_eq!(deduped.values, expected_values, "{policy} values");
        }
        // "error": the first duplicated group ascending is ts 1000; its
        // second sample in original order sits at input index 5.
        assert_eq!(
            compute_deduplicated_series(&timestamps, &values, "error").unwrap_err(),
            SeriesError::DuplicateTimestamp {
                index: 5,
                timestamp_ms: 1_000,
            }
        );
        // No duplicates: every policy passes singletons through
        // (unsorted input still comes out sorted).
        let clean = compute_deduplicated_series(&[2_000, 1_000], &[2.0, 1.0], "error")
            .unwrap_or_else(|error| panic!("clean dedupe failed: {error}"));
        assert_eq!(clean.timestamps_ms, vec![1_000, 2_000]);
        assert_eq!(clean.values, vec![1.0, 2.0]);
    }

    #[test]
    fn deduplicate_series_error_policy_and_overflow() {
        // Group sums overflow: mean/sum error (never inf), min still works.
        let timestamps = [0_i64, 0];
        let extremes = [1e308, 1e308];
        assert_eq!(
            compute_deduplicated_series(&timestamps, &extremes, "sum").unwrap_err(),
            SeriesError::NonFiniteResult
        );
        assert_eq!(
            compute_deduplicated_series(&timestamps, &extremes, "mean").unwrap_err(),
            SeriesError::NonFiniteResult
        );
        let minimum = compute_deduplicated_series(&timestamps, &extremes, "min")
            .unwrap_or_else(|error| panic!("min dedupe failed: {error}"));
        assert_eq!(minimum.values, vec![1e308]);
        // Structural errors precede policy handling.
        assert!(matches!(
            compute_deduplicated_series(&[0], &[f64::INFINITY], "bogus").unwrap_err(),
            SeriesError::NonFiniteValue { .. }
        ));
        assert_eq!(
            compute_deduplicated_series(&[0], &[1.0], "bogus").unwrap_err(),
            SeriesError::UnknownDedupePolicy("bogus".to_owned())
        );
        assert_eq!(
            compute_deduplicated_series(&[], &[], "first").unwrap_err(),
            SeriesError::EmptyInput
        );
    }

    #[test]
    fn concat_series_stacks_strict_slices_and_rejects_bad_partitions() {
        // Overlapping slices stack verbatim (no seam sort/dedupe).
        let timestamps = [0_i64, 1_000, 2_000, 1_000, 2_000, 3_000];
        let values = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
        let concatenated = compute_concatenated_series(&timestamps, &values, &[3, 3])
            .unwrap_or_else(|error| panic!("concat failed: {error}"));
        assert_eq!(concatenated.timestamps_ms, timestamps);
        assert_eq!(concatenated.values, values);
        // A sub-series that is itself unsorted/duplicated is rejected.
        assert!(matches!(
            compute_concatenated_series(&[1_000, 0, 2_000], &[1.0, 2.0, 3.0], &[2, 1]).unwrap_err(),
            SeriesError::UnsortedTimestamp { .. }
        ));
        assert!(matches!(
            compute_concatenated_series(&[0, 0, 2_000], &[1.0, 2.0, 3.0], &[2, 1]).unwrap_err(),
            SeriesError::DuplicateTimestamp { .. }
        ));
        // Partition shape: sum mismatch, zero-length entry, no entries.
        assert_eq!(
            compute_concatenated_series(&[0, 1_000], &[1.0, 2.0], &[1]).unwrap_err(),
            SeriesError::InvalidSeriesPartition {
                partitioned: 1,
                total: 2,
            }
        );
        assert_eq!(
            compute_concatenated_series(&[0, 1_000], &[1.0, 2.0], &[1, 0, 1]).unwrap_err(),
            SeriesError::EmptySeries { series_index: 1 }
        );
        assert!(matches!(
            compute_concatenated_series(&[0], &[1.0], &[]).unwrap_err(),
            SeriesError::InvalidSeriesPartition {
                partitioned: 0,
                total: 1,
            }
        ));
        assert_eq!(
            compute_concatenated_series(&[], &[], &[1]).unwrap_err(),
            SeriesError::EmptyInput
        );
    }

    #[test]
    fn merge_series_inner_outer_left_with_missing_policies() {
        // A: 0,1000,2000,3000 -> [1,2,3,4]; B: 1000,2000,4000 -> [20,30,50].
        let timestamps = [0_i64, 1_000, 2_000, 3_000, 1_000, 2_000, 4_000];
        let values = [1.0, 2.0, 3.0, 4.0, 20.0, 30.0, 50.0];
        let lengths = [4, 3];
        let inner = compute_merged_series(&timestamps, &values, &lengths, "inner", "error")
            .unwrap_or_else(|error| panic!("inner merge failed: {error}"));
        assert_eq!(inner.timestamps_ms, vec![1_000, 2_000]);
        assert_eq!(inner.values, vec![2.0, 20.0, 3.0, 30.0]);
        // Outer + drop_row = pandas merge(how="outer").dropna().
        let outer_drop = compute_merged_series(&timestamps, &values, &lengths, "outer", "drop_row")
            .unwrap_or_else(|error| panic!("outer merge failed: {error}"));
        assert_eq!(outer_drop, inner);
        // Outer + error: first missing in row order is series 0 at 4000?
        // Rows ascend 0,1000,...: at 0 series 1 (B) is missing first.
        assert_eq!(
            compute_merged_series(&timestamps, &values, &lengths, "outer", "error").unwrap_err(),
            SeriesError::MissingSample {
                series_index: 1,
                timestamp_ms: 0,
            }
        );
        // Left rows are A's axis; B missing at 0 errors, drop keeps 1000/2000.
        let left_drop = compute_merged_series(&timestamps, &values, &lengths, "left", "drop_row")
            .unwrap_or_else(|error| panic!("left merge failed: {error}"));
        assert_eq!(left_drop, inner);
        assert_eq!(
            compute_merged_series(&timestamps, &values, &lengths, "left", "error").unwrap_err(),
            SeriesError::MissingSample {
                series_index: 1,
                timestamp_ms: 0,
            }
        );
        // N-way inner with a third series covering only 2000.
        let three_ts = [0_i64, 1_000, 2_000, 3_000, 1_000, 2_000, 4_000, 2_000];
        let three_values = [1.0, 2.0, 3.0, 4.0, 20.0, 30.0, 50.0, 300.0];
        let three_inner =
            compute_merged_series(&three_ts, &three_values, &[4, 3, 1], "inner", "error")
                .unwrap_or_else(|error| panic!("3-way inner failed: {error}"));
        assert_eq!(three_inner.timestamps_ms, vec![2_000]);
        assert_eq!(three_inner.values, vec![3.0, 30.0, 300.0]);
    }

    #[test]
    fn merge_series_rejects_invalid_inputs_and_empty_results() {
        let timestamps = [0_i64, 1_000, 5_000, 6_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        // Disjoint inner join: no complete rows.
        assert_eq!(
            compute_merged_series(&timestamps, &values, &[2, 2], "inner", "error").unwrap_err(),
            SeriesError::EmptyResult
        );
        // Outer + drop_row on disjoint series is likewise empty.
        assert_eq!(
            compute_merged_series(&timestamps, &values, &[2, 2], "outer", "drop_row").unwrap_err(),
            SeriesError::EmptyResult
        );
        assert_eq!(
            compute_merged_series(&timestamps, &values, &[2, 2], "right", "error").unwrap_err(),
            SeriesError::UnknownJoinMode("right".to_owned())
        );
        assert_eq!(
            compute_merged_series(&timestamps, &values, &[2, 2], "inner", "fill").unwrap_err(),
            SeriesError::UnknownMissingPolicy("fill".to_owned())
        );
        // Unsorted sub-series rejected (sort upstream first).
        assert!(compute_merged_series(
            &[1_000, 0, 2_000],
            &[1.0, 2.0, 3.0],
            &[2, 1],
            "inner",
            "error"
        )
        .is_err());
    }

    #[test]
    fn align_series_exact_grid_and_imputation_composition() {
        // A observes 0 and 3000 only; B observes the full 1000-grid.
        let timestamps = [0_i64, 3_000, 0, 1_000, 2_000, 3_000];
        let values = [0.0, 30.0, 100.0, 110.0, 120.0, 130.0];
        let lengths = [2, 4];
        let grid = [0_i64, 1_000, 2_000, 3_000];
        // Alignment never fills: A's gaps error (series 0 first at 1000)
        // and drop_row keeps only the jointly observed points.
        assert_eq!(
            compute_aligned_series(&timestamps, &values, &lengths, &grid, "error").unwrap_err(),
            SeriesError::MissingSample {
                series_index: 0,
                timestamp_ms: 1_000,
            }
        );
        let dropped = compute_aligned_series(&timestamps, &values, &lengths, &grid, "drop_row")
            .unwrap_or_else(|error| panic!("align drop failed: {error}"));
        assert_eq!(dropped.timestamps_ms, vec![0, 3_000]);
        assert_eq!(dropped.values, vec![0.0, 100.0, 30.0, 130.0]);
        // Composition with explicit imputation: interpolating A onto
        // the grid with upsample_series_linear first makes the strict
        // alignment succeed with the interpolated values (10, 20).
        let interpolated_a =
            compute_upsample_linear(&[0, 3_000], &[0.0, 30.0], 0, 3_001, 1_000, 3_000)
                .unwrap_or_else(|error| panic!("upsample A failed: {error}"));
        let mut composed_ts = interpolated_a.timestamps_ms.clone();
        composed_ts.extend_from_slice(&grid);
        let mut composed_values = interpolated_a.values.clone();
        composed_values.extend_from_slice(&[100.0, 110.0, 120.0, 130.0]);
        let aligned =
            compute_aligned_series(&composed_ts, &composed_values, &[4, 4], &grid, "error")
                .unwrap_or_else(|error| panic!("composed align failed: {error}"));
        assert_eq!(aligned.timestamps_ms, grid);
        assert_eq!(
            aligned.values,
            vec![0.0, 100.0, 10.0, 110.0, 20.0, 120.0, 30.0, 130.0]
        );
        // The grid itself must be a strict axis; entries are capped.
        assert!(matches!(
            compute_aligned_series(&timestamps, &values, &lengths, &[0, 0], "error").unwrap_err(),
            SeriesError::DuplicateTimestamp { .. }
        ));
        let huge_grid: Vec<i64> = (0..=1_000_000_i64).map(|index| index * 1_000).collect();
        assert!(matches!(
            compute_aligned_series(&[0], &[1.0], &[1], &huge_grid, "error").unwrap_err(),
            SeriesError::TooManyEntries { .. }
        ));
    }

    #[test]
    fn align_series_onto_inferred_grid_uses_common_lattice() {
        // Monthly UTC lattice: A covers Jan-Mar, B covers Feb-Apr; the
        // pooled lattice is Jan-Apr (MS), inferred with missing points.
        let january = 1_704_067_200_000_i64;
        let february = 1_706_745_600_000;
        let march = 1_709_251_200_000;
        let april = 1_711_929_600_000;
        let timestamps = [january, february, march, february, march, april];
        let values = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
        let dropped =
            compute_aligned_onto_inferred_grid(&timestamps, &values, &[3, 3], "UTC", "drop_row")
                .unwrap_or_else(|error| panic!("inferred align failed: {error}"));
        assert_eq!(dropped.timestamps_ms, vec![february, march]);
        assert_eq!(dropped.values, vec![2.0, 20.0, 3.0, 30.0]);
        // Strict policy: January is missing from series 1 (first row).
        assert_eq!(
            compute_aligned_onto_inferred_grid(&timestamps, &values, &[3, 3], "UTC", "error")
                .unwrap_err(),
            SeriesError::MissingSample {
                series_index: 1,
                timestamp_ms: january,
            }
        );
        assert_eq!(
            compute_aligned_onto_inferred_grid(
                &timestamps,
                &values,
                &[3, 3],
                "Asia/Tokyo",
                "error"
            )
            .unwrap_err(),
            SeriesError::UnknownTimeZone("Asia/Tokyo".to_owned())
        );
        // Pooled timestamps on no lattice: gaps 600/400 share no
        // evidenced step (gcd 200 < minimum 400) -> irregular.
        assert!(matches!(
            compute_aligned_onto_inferred_grid(
                &[0, 600, 1_000],
                &[1.0, 2.0, 3.0],
                &[2, 1],
                "UTC",
                "drop_row"
            )
            .unwrap_err(),
            SeriesError::IrregularFrequency { .. }
        ));
    }

    #[test]
    fn multiseries_pipeline_recovers_series_from_overlapping_slices() {
        // Realistic composition: overlapping windows concatenated, then
        // stable-sorted and deduplicated back to the original series.
        let timestamps: Vec<i64> = (0..6).map(|index| index * 1_000).collect();
        let values: Vec<f64> = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0];
        let windows: [(usize, usize); 3] = [(0, 4), (2, 6), (4, 6)];
        let mut flat_timestamps = Vec::new();
        let mut flat_values = Vec::new();
        let mut lengths = Vec::new();
        for &(window_start, window_end) in &windows {
            flat_timestamps.extend_from_slice(&timestamps[window_start..window_end]);
            flat_values.extend_from_slice(&values[window_start..window_end]);
            lengths.push(u32::try_from(window_end - window_start).unwrap_or(0));
        }
        let concatenated = compute_concatenated_series(&flat_timestamps, &flat_values, &lengths)
            .unwrap_or_else(|error| panic!("concat failed: {error}"));
        // Reverse the stacked order entirely: sort must restore it.
        let mut reversed_timestamps = concatenated.timestamps_ms.clone();
        reversed_timestamps.reverse();
        let mut reversed_values = concatenated.values.clone();
        reversed_values.reverse();
        let sorted = compute_sorted_series(&reversed_timestamps, &reversed_values, "ascending")
            .unwrap_or_else(|error| panic!("sort failed: {error}"));
        for policy in ["first", "mean"] {
            let recovered =
                compute_deduplicated_series(&sorted.timestamps_ms, &sorted.values, policy)
                    .unwrap_or_else(|error| panic!("dedupe {policy} failed: {error}"));
            assert_eq!(
                recovered.timestamps_ms, timestamps,
                "{policy} recovery axis"
            );
            assert_eq!(recovered.values, values, "{policy} recovery values");
        }
    }
}
