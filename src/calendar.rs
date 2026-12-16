//! Calendar-aware time axis: proleptic Gregorian date arithmetic,
//! ISO date-time parsing/formatting, a deliberately small set of
//! time zones with DST rules, frequency inference from spacing, a
//! regular-grid check, business-day grid generation, and resampling
//! onto an inferred grid.
//!
//! Decision (normative text in `docs/data-contract.md` §10.4): this
//! deterministic, zone-rule arithmetic lives in Rust, hand-rolled
//! with no new dependency (`wasm-bindgen` stays the only runtime
//! dependency), because the frequency/grid semantics must be
//! identical in native tests, `wasm-pack test --node`, and the
//! browser. A JS-side helper using `Intl` would silently change
//! behaviour with the host tz database and could not be verified
//! against the golden fixtures. General IANA zones beyond the
//! supported set are therefore an explicit error, never a guess.

use crate::error::SeriesError;
use crate::features::checked_feature_entries;
use crate::limits::MAX_RESAMPLED_POINTS;
use crate::resampling::{aggregate_slice, i64_from_i128, ratio_i128, ResampledSeries};
use crate::validation::{
    finite_checked, parse_aggregation, validate_series, validate_timestamps, validate_window,
    Aggregation,
};

/// Milliseconds in one civil day on the UTC/fixed-offset axis. Local
/// days in a DST zone can be 23h or 25h of epoch-ms; this constant is
/// only the civil-day length used by the date arithmetic.
const DAY_MS: i128 = 86_400_000;
/// Milliseconds in one hour.
const HOUR_MS: i128 = 3_600_000;
/// First year the modern `America/New_York` DST rule (second Sunday
/// of March to first Sunday of November) is applied; earlier local
/// times in that zone are an error instead of a silent guess.
const NEW_YORK_FIRST_YEAR: i128 = 2007;
/// Last year the embedded DST rules are applied; beyond it the rules
/// are a projection, so local times in a DST zone are an error.
const DST_LAST_YEAR: i128 = 2099;
/// First year the `Europe/London` rule (last Sunday of March to last
/// Sunday of October, 01:00 UTC) is applied.
const LONDON_FIRST_YEAR: i128 = 1996;

/// A supported time zone: UTC, a fixed offset, or one of the two
/// named DST zones with embedded modern rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Zone {
    /// `"UTC"` (offset always zero, formatted with a `Z` suffix).
    Utc,
    /// A fixed offset in milliseconds (no DST ever).
    Fixed { offset_ms: i64 },
    /// `"America/New_York"`: EST (-5h) / EDT (-4h).
    NewYork,
    /// `"Europe/London"`: GMT (0) / BST (+1h).
    London,
}

impl Zone {
    /// Candidate UTC offsets (ms) a local wall time in this zone may
    /// carry, standard first. Fixed/UTC zones have exactly one.
    const fn candidate_offsets(self) -> [i64; 2] {
        match self {
            Self::Utc => [0, 0],
            Self::Fixed { offset_ms } => [offset_ms, offset_ms],
            Self::NewYork => [-5 * 3_600_000, -4 * 3_600_000],
            Self::London => [0, 3_600_000],
        }
    }
}

/// Parse the zone argument (trimmed, case-sensitive): `"UTC"`,
/// `"Z"`, a fixed offset `"+HH:MM"` / `"-HHMM"` (hours 00-23), or
/// one of the two supported IANA names. Anything else is an
/// `UnknownTimeZone` error — no tz database is embedded, so other
/// IANA names are never resolved by guessing.
pub(crate) fn parse_zone(text: &str) -> Result<Zone, SeriesError> {
    let trimmed = text.trim();
    match trimmed {
        "UTC" | "Z" => Ok(Zone::Utc),
        "America/New_York" => Ok(Zone::NewYork),
        "Europe/London" => Ok(Zone::London),
        _ => parse_fixed_offset(trimmed)
            .map(|offset_ms| Zone::Fixed { offset_ms })
            .ok_or_else(|| SeriesError::UnknownTimeZone(trimmed.to_owned())),
    }
}

/// Parse a signed fixed offset `+HH:MM`, `-HH:MM`, `+HHMM`, `-HHMM`
/// (sign required, hours 00-23, minutes 00-59). Returns `None` for
/// anything else so the caller can report `UnknownTimeZone`.
fn parse_fixed_offset(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let sign: i128 = match bytes.first() {
        Some(b'+') => 1,
        Some(b'-') => -1,
        _ => return None,
    };
    let (hours_text, minutes_text) = match bytes.len() {
        6 if bytes.get(3) == Some(&b':') => (text.get(1..3)?, text.get(4..6)?),
        5 => (text.get(1..3)?, text.get(3..5)?),
        _ => return None,
    };
    let hours = parse_ascii_int(hours_text)?;
    let minutes = parse_ascii_int(minutes_text)?;
    if hours > 23 || minutes > 59 {
        return None;
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "hours <= 23 and minutes <= 59 above, so the offset fits i64 milliseconds"
    )]
    Some((sign * (hours * 60 + minutes) * 60_000) as i64)
}

/// Parse a non-empty ASCII decimal slice as `i128`; `None` otherwise.
fn parse_ascii_int(text: &str) -> Option<i128> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<i128>().ok()
}

/// Proleptic Gregorian leap-year rule (year 0 is a leap year).
const fn is_leap_year(year: i128) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Days in `month` (1-12) of `year`; 0 for an out-of-range month.
pub(crate) const fn days_in_month(year: i128, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Days from civil date to epoch day (1970-01-01 = 0), Howard
/// Hinnant's algorithm in `i128` so the full `i64` epoch-ms range
/// (years beyond `i32`) cannot overflow. Inverse of
/// [`civil_from_days`].
pub(crate) fn days_from_civil(year: i128, month: u32, day: u32) -> i128 {
    let adjusted_year = if month <= 2 { year - 1 } else { year };
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year.rem_euclid(400);
    let month_shift = (((i128::from(month) + 9) % 12) * 153 + 2) / 5;
    let day_of_year = month_shift + i128::from(day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Civil date from an epoch day number; inverse of
/// [`days_from_civil`]. Returns `(year, month, day)`.
pub(crate) fn civil_from_days(epoch_day: i128) -> (i128, u32, u32) {
    let shifted = epoch_day + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    // month_prime is in 0..=11 and the day remainder in 1..=31 by
    // construction; checked conversion keeps that explicit.
    let day = u32::try_from(day_of_year - (153 * month_prime + 2) / 5 + 1).unwrap_or(0);
    let month_value = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    let month = u32::try_from(month_value).unwrap_or(0);
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

/// Weekday of an epoch day, Monday = 0 .. Sunday = 6 (epoch day 0,
/// 1970-01-01, was a Thursday).
pub(crate) fn weekday_from_days(epoch_day: i128) -> u32 {
    u32::try_from((epoch_day + 3).rem_euclid(7)).unwrap_or(0)
}

/// Local civil components of one epoch-ms instant in a zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalParts {
    /// Epoch day number of the local date.
    pub(crate) epoch_day: i128,
    /// Full year (may overflow the 4-digit ISO range for extreme
    /// `i64` inputs; formatting handles that deterministically).
    pub(crate) year: i128,
    /// Month 1-12.
    pub(crate) month: u32,
    /// Day of month 1-31.
    pub(crate) day: u32,
    /// Milliseconds since local midnight, in `[0, 86_400_000)`.
    pub(crate) ms_of_day: i64,
    /// Weekday Monday = 0 .. Sunday = 6.
    pub(crate) weekday: u32,
}

impl LocalParts {
    /// Absolute month index `year * 12 + (month - 1)`.
    fn month_index(&self) -> i128 {
        self.year * 12 + i128::from(self.month) - 1
    }
}

/// Naive (offset-free) epoch-ms of a local civil date-time: the
/// epoch-ms it would have in UTC. Zone conversion adds/subtracts
/// the offset from this value.
fn naive_epoch_ms(year: i128, month: u32, day: u32, ms_of_day: i64) -> i128 {
    days_from_civil(year, month, day) * DAY_MS + i128::from(ms_of_day)
}

/// UTC offset (ms) in effect in `zone` at `epoch_ms`.
///
/// For DST zones this compares against the year's transition
/// instants (computed in UTC) and rejects years outside the
/// supported era instead of projecting the rule silently.
fn zone_offset_at(epoch_ms: i64, zone: Zone, original_input: &str) -> Result<i64, SeriesError> {
    match zone {
        Zone::Utc => Ok(0),
        Zone::Fixed { offset_ms } => Ok(offset_ms),
        Zone::NewYork | Zone::London => {
            let (utc_year, _, _) = utc_parts(epoch_ms);
            let (first_year, last_year) = if matches!(zone, Zone::NewYork) {
                (NEW_YORK_FIRST_YEAR, DST_LAST_YEAR)
            } else {
                (LONDON_FIRST_YEAR, DST_LAST_YEAR)
            };
            if utc_year < first_year || utc_year > last_year {
                return Err(SeriesError::InvalidDateTime {
                    input: original_input.to_owned(),
                    reason: "year is outside the supported DST era for this zone",
                });
            }
            let (spring_utc_ms, fall_utc_ms) = dst_transitions_utc_ms(zone, utc_year);
            let epoch = i128::from(epoch_ms);
            let daylight = epoch >= spring_utc_ms && epoch < fall_utc_ms;
            let [standard_offset, daylight_offset] = zone.candidate_offsets();
            Ok(if daylight {
                daylight_offset
            } else {
                standard_offset
            })
        }
    }
}

/// Local parts of an instant decomposed as if it were UTC (used to
/// find the year for DST transition lookup).
fn utc_parts(epoch_ms: i64) -> (i128, u32, u32) {
    let shifted = i128::from(epoch_ms);
    let epoch_day = shifted.div_euclid(DAY_MS);
    civil_from_days(epoch_day)
}

/// `(spring_forward, fall_back)` transition instants (epoch-ms) for
/// a DST zone in `year`, per the embedded modern rules:
/// `America/New_York` springs forward on the second Sunday of March
/// at 02:00 local standard time (07:00 UTC) and falls back on the
/// first Sunday of November at 02:00 local daylight time (06:00
/// UTC); `Europe/London` switches at 01:00 UTC on the last Sundays
/// of March and October.
fn dst_transitions_utc_ms(zone: Zone, year: i128) -> (i128, i128) {
    if matches!(zone, Zone::NewYork) {
        let spring_day = nth_weekday_of_month(year, 3, 6, 2);
        let fall_day = nth_weekday_of_month(year, 11, 6, 1);
        (
            days_from_civil(year, 3, spring_day) * DAY_MS + 7 * HOUR_MS,
            days_from_civil(year, 11, fall_day) * DAY_MS + 6 * HOUR_MS,
        )
    } else {
        // Europe/London (the only other DST zone; callers check).
        let spring_day = last_weekday_of_month(year, 3, 6);
        let fall_day = last_weekday_of_month(year, 10, 6);
        (
            days_from_civil(year, 3, spring_day) * DAY_MS + HOUR_MS,
            days_from_civil(year, 10, fall_day) * DAY_MS + HOUR_MS,
        )
    }
}

/// Day of month (1-31) of the `nth` occurrence (1-based) of
/// `weekday` (Monday = 0) in `year`/`month`.
fn nth_weekday_of_month(year: i128, month: u32, weekday: u32, nth: u32) -> u32 {
    let first_weekday = weekday_from_days(days_from_civil(year, month, 1));
    let offset =
        u32::try_from((i128::from(weekday) - i128::from(first_weekday)).rem_euclid(7)).unwrap_or(0);
    1 + offset + 7 * (nth - 1)
}

/// Day of month of the last `weekday` (Monday = 0) in the month.
fn last_weekday_of_month(year: i128, month: u32, weekday: u32) -> u32 {
    let last_day = days_in_month(year, month);
    let last_weekday = weekday_from_days(days_from_civil(year, month, last_day));
    let offset =
        u32::try_from((i128::from(last_weekday) - i128::from(weekday)).rem_euclid(7)).unwrap_or(0);
    last_day - offset
}

/// Decompose `epoch_ms` into local parts in `zone`. The `input`
/// label is only carried into DST-era errors.
fn local_parts(epoch_ms: i64, zone: Zone, original_input: &str) -> Result<LocalParts, SeriesError> {
    let offset_ms = zone_offset_at(epoch_ms, zone, original_input)?;
    let local_ms = i128::from(epoch_ms) + i128::from(offset_ms);
    let epoch_day = local_ms.div_euclid(DAY_MS);
    let ms_of_day_128 = local_ms.rem_euclid(DAY_MS);
    let (year, month, day) = civil_from_days(epoch_day);
    let ms_of_day = i64::try_from(ms_of_day_128).map_err(|_| SeriesError::ArithmeticOverflow)?;
    Ok(LocalParts {
        epoch_day,
        year,
        month,
        day,
        ms_of_day,
        weekday: weekday_from_days(epoch_day),
    })
}

/// Convert local parts to an epoch-ms instant in `zone`
/// (as `i128`; callers that need `i64` check the range). Tries each
/// candidate offset and keeps those the zone actually has in effect
/// at the resulting instant: zero matches is a nonexistent wall
/// time, two distinct matches is an ambiguous wall time, both are
/// errors carrying `original_input` — never a guessed resolution.
fn local_to_epoch_128(
    year: i128,
    month: u32,
    day: u32,
    ms_of_day: i64,
    zone: Zone,
    original_input: &str,
) -> Result<i128, SeriesError> {
    let naive = naive_epoch_ms(year, month, day, ms_of_day);
    let candidates = zone.candidate_offsets();
    let mut valid: [i128; 2] = [0, 0];
    let mut valid_count = 0_usize;
    for &candidate_offset in &candidates {
        let epoch_candidate = naive - i128::from(candidate_offset);
        let epoch_i64 =
            i64::try_from(epoch_candidate).map_err(|_| SeriesError::ArithmeticOverflow)?;
        if zone_offset_at(epoch_i64, zone, original_input)? == candidate_offset {
            let duplicate = valid_count > 0 && valid[0] == epoch_candidate;
            if !duplicate && valid_count < 2 {
                valid[valid_count] = epoch_candidate;
                valid_count += 1;
            }
        }
    }
    match valid_count {
        1 => Ok(valid[0]),
        0 => Err(SeriesError::NonexistentLocalTime {
            input: original_input.to_owned(),
        }),
        _ => Err(SeriesError::AmbiguousLocalTime {
            input: original_input.to_owned(),
        }),
    }
}

/// Greatest common divisor of two non-negative `i128` values
/// (Euclid); `gcd(0, 0) = 0`.
pub(crate) const fn gcd_i128(mut first: i128, mut second: i128) -> i128 {
    if first < 0 {
        first = -first;
    }
    if second < 0 {
        second = -second;
    }
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    first
}

/// Parsed ISO date-time before any zone resolution.
struct ParsedIso {
    /// Full year (the parser accepts exactly four digits, 0000-9999).
    year: i128,
    /// Month 1-12 (validated).
    month: u32,
    /// Day of month (validated against the month/year).
    day: u32,
    /// Milliseconds since midnight (validated components).
    ms_of_day: i64,
    /// Explicit UTC offset in ms (`Z` = 0), if the text carried one.
    offset_ms: Option<i64>,
}

/// Parse the documented ISO subset (see `docs/data-contract.md`
/// §10.4): `YYYY-MM-DD` optionally followed by `[T ]HH:MM[:SS[.fff]]`
/// and an optional `Z` or `±HH:MM`/`±HHMM` offset. Seconds are
/// 0-59: second `60` (a leap second) is rejected, matching the
/// POSIX epoch-ms axis (leap seconds have no distinct epoch-ms
/// value) and pandas' parser.
fn parse_iso(text: &str) -> Result<ParsedIso, SeriesError> {
    let trimmed = text.trim();
    let invalid = |reason: &'static str| SeriesError::InvalidDateTime {
        input: trimmed.to_owned(),
        reason,
    };
    let bytes = trimmed.as_bytes();
    let shape_reason = "expected YYYY-MM-DD[THH:MM[:SS[.fff]][Z|+HH:MM|-HH:MM]]";
    if bytes.len() < 10 || bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return Err(invalid(shape_reason));
    }
    let year = parse_ascii_int(trimmed.get(0..4).ok_or_else(|| invalid(shape_reason))?)
        .ok_or_else(|| invalid(shape_reason))?;
    let month_128 = parse_ascii_int(trimmed.get(5..7).ok_or_else(|| invalid(shape_reason))?)
        .ok_or_else(|| invalid(shape_reason))?;
    let day_128 = parse_ascii_int(trimmed.get(8..10).ok_or_else(|| invalid(shape_reason))?)
        .ok_or_else(|| invalid(shape_reason))?;
    let month = u32::try_from(month_128).map_err(|_| invalid("month out of range"))?;
    let day = u32::try_from(day_128).map_err(|_| invalid("day out of range"))?;
    if !(1..=12).contains(&month) {
        return Err(invalid("month out of range"));
    }
    if day == 0 || day > days_in_month(year, month) {
        return Err(invalid("day out of range for month"));
    }
    let mut ms_of_day: i64 = 0;
    let mut offset_ms: Option<i64> = None;
    let rest = trimmed.get(10..).ok_or_else(|| invalid(shape_reason))?;
    if !rest.is_empty() {
        let separator = rest.as_bytes().first().copied().unwrap_or(0);
        if separator != b'T' && separator != b' ' {
            return Err(invalid(shape_reason));
        }
        let time_and_offset = rest.get(1..).ok_or_else(|| invalid(shape_reason))?;
        (ms_of_day, offset_ms) = parse_iso_time(time_and_offset, trimmed)?;
    }
    Ok(ParsedIso {
        year,
        month,
        day,
        ms_of_day,
        offset_ms,
    })
}

/// Parse `HH:MM[:SS[.fff]][offset]` after the date separator.
/// Returns `(ms_of_day, offset_ms)`.
fn parse_iso_time(
    time_and_offset: &str,
    original_input: &str,
) -> Result<(i64, Option<i64>), SeriesError> {
    let invalid = |reason: &'static str| SeriesError::InvalidDateTime {
        input: original_input.to_owned(),
        reason,
    };
    let shape_reason = "expected HH:MM[:SS[.fff]][Z|+HH:MM|-HH:MM] after the date";
    let bytes = time_and_offset.as_bytes();
    if bytes.len() < 5 || bytes.get(2) != Some(&b':') {
        return Err(invalid(shape_reason));
    }
    let hours = parse_ascii_int(
        time_and_offset
            .get(0..2)
            .ok_or_else(|| invalid(shape_reason))?,
    )
    .ok_or_else(|| invalid(shape_reason))?;
    let minutes = parse_ascii_int(
        time_and_offset
            .get(3..5)
            .ok_or_else(|| invalid(shape_reason))?,
    )
    .ok_or_else(|| invalid(shape_reason))?;
    if hours > 23 {
        return Err(invalid("hour out of range"));
    }
    if minutes > 59 {
        return Err(invalid("minute out of range"));
    }
    let mut index = 5_usize;
    let mut seconds: i128 = 0;
    let mut millis: i128 = 0;
    if bytes.get(index) == Some(&b':') {
        let second_text = time_and_offset
            .get(index + 1..index + 3)
            .ok_or_else(|| invalid(shape_reason))?;
        seconds = parse_ascii_int(second_text).ok_or_else(|| invalid(shape_reason))?;
        if seconds > 59 {
            return Err(invalid(
                "second out of range: leap seconds are not represented on the epoch-ms axis (second 60 is rejected, not smeared)",
            ));
        }
        index += 3;
        if bytes.get(index) == Some(&b'.') {
            let fraction_start = index + 1;
            let mut fraction_end = fraction_start;
            while bytes.get(fraction_end).is_some_and(u8::is_ascii_digit) {
                fraction_end += 1;
            }
            let fraction_len = fraction_end - fraction_start;
            if fraction_len == 0 || fraction_len > 3 {
                return Err(invalid(
                    "fractional seconds must be 1 to 3 digits (millisecond resolution)",
                ));
            }
            let fraction_text = time_and_offset
                .get(fraction_start..fraction_end)
                .ok_or_else(|| invalid(shape_reason))?;
            let fraction = parse_ascii_int(fraction_text).ok_or_else(|| invalid(shape_reason))?;
            millis = fraction
                * match fraction_len {
                    1 => 100,
                    2 => 10,
                    _ => 1,
                };
            index = fraction_end;
        }
    }
    let _ = index;
    let total_ms_i128 = ((hours * 60 + minutes) * 60 + seconds) * 1_000 + millis;
    let ms_of_day = i64::try_from(total_ms_i128).map_err(|_| invalid(shape_reason))?;
    let offset_text = time_and_offset.get(index..).unwrap_or("");
    let offset_ms = if offset_text.is_empty() {
        None
    } else if offset_text == "Z" {
        Some(0)
    } else {
        Some(
            parse_fixed_offset(offset_text)
                .ok_or_else(|| invalid("UTC offset out of range or malformed"))?,
        )
    };
    Ok((ms_of_day, offset_ms))
}

/// Parse an ISO date-time to UTC epoch-ms. A text without an offset
/// designator is read as UTC (the crate axis); `Z` and explicit
/// offsets are honoured. See [`parse_iso`] for the accepted shape
/// and the leap-second policy.
pub(crate) fn compute_iso_timestamp_to_epoch_ms(text: &str) -> Result<i64, SeriesError> {
    let parsed = parse_iso(text)?;
    let naive = naive_epoch_ms(parsed.year, parsed.month, parsed.day, parsed.ms_of_day);
    let offset = i128::from(parsed.offset_ms.unwrap_or(0));
    i64_from_i128(naive - offset)
}

/// Parse an ISO local wall time (no offset designator allowed) in
/// `zone` to epoch-ms. Nonexistent (spring-forward gap) and
/// ambiguous (fall-back repeated hour) wall times are errors.
pub(crate) fn compute_zoned_timestamp_to_epoch_ms(
    text: &str,
    zone_text: &str,
) -> Result<i64, SeriesError> {
    let zone = parse_zone(zone_text)?;
    let trimmed = text.trim();
    let parsed = parse_iso(trimmed)?;
    if parsed.offset_ms.is_some() {
        return Err(SeriesError::InvalidDateTime {
            input: trimmed.to_owned(),
            reason: "zoned parsing requires a local time without a UTC offset (use iso_timestamp_to_epoch_ms for offset-bearing text)",
        });
    }
    let epoch_128 = local_to_epoch_128(
        parsed.year,
        parsed.month,
        parsed.day,
        parsed.ms_of_day,
        zone,
        trimmed,
    )?;
    i64_from_i128(epoch_128)
}

/// Format a year for ISO output: zero-padded to four digits inside
/// 0000-9999, plain signed decimal outside that range (the parser
/// only accepts the four-digit form, so extreme years do not
/// round-trip — documented in the contract).
fn format_year(year: i128) -> String {
    if (0..=9_999).contains(&year) {
        format!("{year:04}")
    } else {
        format!("{year}")
    }
}

/// Format an epoch-ms instant as ISO 8601 in `zone`:
/// `YYYY-MM-DDTHH:MM:SS[.sss]` plus `Z` for UTC or a numeric
/// `±HH:MM` offset (the offset in effect at that instant, so DST
/// transitions are visible). Fractional seconds appear only when
/// the millisecond component is non-zero.
pub(crate) fn compute_epoch_ms_to_iso_timestamp(
    epoch_ms: i64,
    zone_text: &str,
) -> Result<String, SeriesError> {
    let zone = parse_zone(zone_text)?;
    let input_label = epoch_ms.to_string();
    let parts = local_parts(epoch_ms, zone, &input_label)?;
    let offset_ms = zone_offset_at(epoch_ms, zone, &input_label)?;
    let seconds_of_day = parts.ms_of_day / 1_000;
    let millis = parts.ms_of_day % 1_000;
    let hours = seconds_of_day / 3_600;
    let minutes = (seconds_of_day % 3_600) / 60;
    let seconds = seconds_of_day % 60;
    let fraction = if millis == 0 {
        String::new()
    } else {
        format!(".{millis:03}")
    };
    let suffix = match zone {
        Zone::Utc => "Z".to_owned(),
        _ => {
            let sign = if offset_ms < 0 { "-" } else { "+" };
            let magnitude = i128::from(offset_ms).abs();
            format!(
                "{sign}{:02}:{:02}",
                magnitude / HOUR_MS,
                (magnitude % HOUR_MS) / 60_000
            )
        }
    };
    Ok(format!(
        "{}-{:02}-{:02}T{:02}:{:02}:{:02}{}{}",
        format_year(parts.year),
        parts.month,
        parts.day,
        hours,
        minutes,
        seconds,
        fraction,
        suffix
    ))
}

/// Business-day ordinal of an epoch day: the count of Monday-Friday
/// days in `[0, epoch_day)` on the UTC civil axis (epoch day 0 is
/// Thursday). Differences of ordinals count business-day steps
/// between two local dates, weekend included or not.
pub(crate) const fn business_ordinal(epoch_day: i128) -> i128 {
    let weeks = epoch_day.div_euclid(7);
    let remainder = epoch_day.rem_euclid(7);
    // Remainder days start on Thursday (epoch day 0 mod 7): Thu, Fri,
    // Sat, Sun, Mon, Tue have business counts 1, 2, 2, 2, 3, 4.
    let remainder_business = match remainder {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 2,
        4 => 2,
        5 => 3,
        _ => 4,
    };
    weeks * 5 + remainder_business
}

/// Add `step_business_days` business days to an epoch day (the
/// result is the epoch day that many Monday-Friday steps later;
/// step 0 returns the day unchanged). Whole weeks are added in
/// bulk, the remainder (< 5) steps day by day.
fn add_business_days(epoch_day: i128, step_business_days: i128) -> i128 {
    let full_weeks = step_business_days / 5;
    let mut remaining = step_business_days % 5;
    let mut result = epoch_day + full_weeks * 7;
    while remaining > 0 {
        result += 1;
        if weekday_from_days(result) < 5 {
            remaining -= 1;
        }
    }
    result
}

/// Generate the business-day grid (local midnights, Monday-Friday)
/// in `zone` inside the half-open range `[start_ms, end_ms)`.
/// Points are zone-local midnights, so across a DST transition the
/// epoch-ms spacing is 23h or 25h on the transition weekend while
/// the calendar dates stay Monday-Friday. An empty result (a range
/// containing no business midnight) is `Ok(vec![])`, not an error:
/// this is a grid generator, and "no grid points" is a measurement,
/// unlike an empty aggregation. More than `MAX_RESAMPLED_POINTS`
/// candidate days in range is a `TooManyPoints` error checked
/// before generating.
pub(crate) fn compute_business_day_grid(
    start_ms: i64,
    end_ms: i64,
    zone_text: &str,
) -> Result<Vec<i64>, SeriesError> {
    let zone = parse_zone(zone_text)?;
    validate_window(start_ms, end_ms)?;
    let span_days = (i128::from(end_ms) - i128::from(start_ms)).div_euclid(DAY_MS) + 2;
    if span_days
        > i128::try_from(MAX_RESAMPLED_POINTS).map_err(|_| SeriesError::ArithmeticOverflow)?
    {
        let reported = u128::try_from(span_days).map_err(|_| SeriesError::ArithmeticOverflow)?;
        return Err(SeriesError::TooManyPoints {
            count: reported,
            limit: MAX_RESAMPLED_POINTS,
        });
    }
    let label = start_ms.to_string();
    let first_parts = local_parts(start_ms, zone, &label)?;
    let mut epoch_day = first_parts.epoch_day;
    let mut grid = Vec::new();
    loop {
        let (year, month, day) = civil_from_days(epoch_day);
        let midnight_128 = local_to_epoch_128(year, month, day, 0, zone, &label)?;
        if midnight_128 >= i128::from(end_ms) {
            break;
        }
        if midnight_128 >= i128::from(start_ms) && weekday_from_days(epoch_day) < 5 {
            grid.push(i64_from_i128(midnight_128)?);
        }
        epoch_day += 1;
    }
    Ok(grid)
}

/// A lattice pattern that a timestamp axis can lie on. Steps are
/// `i128` because calendar steps over the full `i64` epoch-ms range
/// exceed `i64` day/month counts in the extreme; generation checks
/// every produced point back into `i64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GridPattern {
    /// Same local day-of-month 1 at local midnight every
    /// `step_months` months (step 1 = month begin, 12 = year begin).
    MonthBegin { step_months: i128 },
    /// Same local last-day-of-month at local midnight every
    /// `step_months` months (step 1 = month end, 12 = year end).
    MonthEnd { step_months: i128 },
    /// Local midnights on Monday-Friday, `step_business_days`
    /// business days apart.
    BusinessDay { step_business_days: i128 },
    /// Same local time of day every `step_days` calendar days.
    CalendarDaily { step_days: i128, ms_of_day: i64 },
    /// Fixed epoch-ms step (no calendar meaning).
    FixedMs { step_ms: i128 },
}

/// Decompose every timestamp in `zone` once for pattern inference.
pub(crate) fn all_local_parts(
    timestamps_ms: &[i64],
    zone: Zone,
) -> Result<Vec<LocalParts>, SeriesError> {
    let mut parts = Vec::with_capacity(timestamps_ms.len());
    for &timestamp_ms in timestamps_ms {
        let label = timestamp_ms.to_string();
        parts.push(local_parts(timestamp_ms, zone, &label)?);
    }
    Ok(parts)
}

/// Consecutive differences of an `i128` key extracted per sample.
fn consecutive_steps(parts: &[LocalParts], key: impl Fn(&LocalParts) -> i128) -> Vec<i128> {
    let mut steps = Vec::with_capacity(parts.len().saturating_sub(1));
    for pair in parts.windows(2) {
        if let [previous, current] = pair {
            steps.push(key(current) - key(previous));
        }
    }
    steps
}

/// The common lattice step of `steps` when every step is a positive
/// multiple of `gcd(steps)` and at least one step equals that gcd
/// (so the lattice is the finest pattern actually evidenced, never
/// a trivial 1-unit lattice invented from two large gaps).
pub(crate) fn lattice_step(steps: &[i128]) -> Option<i128> {
    if steps.is_empty() || steps.iter().any(|&step| step <= 0) {
        return None;
    }
    let mut common = 0_i128;
    let mut minimum = i128::MAX;
    for &step in steps {
        common = gcd_i128(common, step);
        if step < minimum {
            minimum = step;
        }
    }
    if common > 0 && common == minimum {
        Some(common)
    } else {
        None
    }
}

/// Infer the lattice pattern `parts` lie on, if any. Candidate
/// precedence (deterministic, documented in the contract):
/// month-begin, month-end, business-day, calendar-daily, fixed-ms.
/// The business-day candidate additionally requires a Friday-start
/// interval crossing a weekend, because a Monday-to-Monday weekly
/// axis is otherwise indistinguishable from 5-business-day spacing
/// and pandas labels it weekly; and when a calendar-daily pattern
/// is *complete* (every interval exactly one daily step, as for a
/// weekly Friday axis) it wins over the equivalent business-day
/// pattern. Missing lattice points are allowed
/// here; completeness is a separate check (see
/// [`pattern_step_multiple`]).
pub(crate) fn infer_grid_pattern(
    parts: &[LocalParts],
    timestamps_ms: &[i64],
) -> Option<GridPattern> {
    if parts.len() < 2 {
        return None;
    }
    let all_midnight = parts.iter().all(|part| part.ms_of_day == 0);
    if all_midnight && parts.iter().all(|part| part.day == 1) {
        let steps = consecutive_steps(parts, LocalParts::month_index);
        if let Some(step_months) = lattice_step(&steps) {
            return Some(GridPattern::MonthBegin { step_months });
        }
    }
    if all_midnight
        && parts
            .iter()
            .all(|part| part.day == days_in_month(part.year, part.month))
    {
        let steps = consecutive_steps(parts, LocalParts::month_index);
        if let Some(step_months) = lattice_step(&steps) {
            return Some(GridPattern::MonthEnd { step_months });
        }
    }
    let mut business_candidate: Option<GridPattern> = None;
    if all_midnight && parts.iter().all(|part| part.weekday < 5) {
        let business_steps = consecutive_steps(parts, |part| business_ordinal(part.epoch_day));
        let mut has_weekend_evidence = false;
        for pair in parts.windows(2) {
            if let [previous, current] = pair {
                if previous.weekday == 4
                    && current.epoch_day - previous.epoch_day
                        > business_ordinal(current.epoch_day) - business_ordinal(previous.epoch_day)
                {
                    has_weekend_evidence = true;
                }
            }
        }
        if has_weekend_evidence {
            if let Some(step_business_days) = lattice_step(&business_steps) {
                business_candidate = Some(GridPattern::BusinessDay { step_business_days });
            }
        }
    }
    let mut daily_candidate: Option<GridPattern> = None;
    let mut daily_complete = false;
    {
        let first_ms_of_day = parts.first().map(|part| part.ms_of_day)?;
        if parts.iter().all(|part| part.ms_of_day == first_ms_of_day) {
            let steps = consecutive_steps(parts, |part| part.epoch_day);
            if let Some(step_days) = lattice_step(&steps) {
                daily_complete = steps.iter().all(|&step| step == step_days);
                daily_candidate = Some(GridPattern::CalendarDaily {
                    step_days,
                    ms_of_day: first_ms_of_day,
                });
            }
        }
    }
    // A complete calendar-daily pattern (e.g. weekly Friday, which
    // is also a perfect 5-business-day lattice) wins over the
    // business candidate, matching pandas' weekly labels; a daily
    // pattern with weekend-sized holes does not.
    match (business_candidate, daily_candidate) {
        (Some(business), Some(daily)) => {
            return Some(if daily_complete { daily } else { business });
        }
        (Some(business), None) => return Some(business),
        (None, Some(daily)) => return Some(daily),
        (None, None) => {}
    }
    {
        let mut epoch_steps = Vec::with_capacity(timestamps_ms.len() - 1);
        for pair in timestamps_ms.windows(2) {
            if let [previous, current] = pair {
                epoch_steps.push(i128::from(*current) - i128::from(*previous));
            }
        }
        if let Some(step_ms) = lattice_step(&epoch_steps) {
            return Some(GridPattern::FixedMs { step_ms });
        }
    }
    None
}

/// How many lattice steps lie between two consecutive samples under
/// `pattern` (`1` = adjacent lattice points, `2` = one missing
/// point between them, and so on). Returns `None` if the pair does
/// not lie on successive multiples of the pattern step.
pub(crate) fn pattern_step_multiple(
    pattern: GridPattern,
    previous: &LocalParts,
    current: &LocalParts,
    previous_ms: i64,
    current_ms: i64,
) -> Option<i128> {
    match pattern {
        GridPattern::MonthBegin { step_months } | GridPattern::MonthEnd { step_months } => {
            let delta_months = current.month_index() - previous.month_index();
            if step_months > 0 && delta_months % step_months == 0 {
                Some(delta_months / step_months)
            } else {
                None
            }
        }
        GridPattern::BusinessDay { step_business_days } => {
            let delta = business_ordinal(current.epoch_day) - business_ordinal(previous.epoch_day);
            if step_business_days > 0 && delta % step_business_days == 0 {
                Some(delta / step_business_days)
            } else {
                None
            }
        }
        GridPattern::CalendarDaily { step_days, .. } => {
            let delta_days = current.epoch_day - previous.epoch_day;
            if step_days > 0 && delta_days % step_days == 0 {
                Some(delta_days / step_days)
            } else {
                None
            }
        }
        GridPattern::FixedMs { step_ms } => {
            let delta_ms = i128::from(current_ms) - i128::from(previous_ms);
            if step_ms > 0 && delta_ms % step_ms == 0 {
                Some(delta_ms / step_ms)
            } else {
                None
            }
        }
    }
}

/// First index (>= 1) whose preceding interval is not exactly one
/// lattice step: a multiple other than 1 under `pattern`, or (with
/// no pattern) the first interval whose length differs from the
/// first interval's length.
fn first_irregular_index(
    pattern: Option<GridPattern>,
    parts: &[LocalParts],
    timestamps_ms: &[i64],
) -> usize {
    for index in 1..timestamps_ms.len() {
        let (previous_part, current_part) = (parts[index - 1], parts[index]);
        let irregular = match pattern {
            Some(found) => {
                pattern_step_multiple(
                    found,
                    &previous_part,
                    &current_part,
                    timestamps_ms[index - 1],
                    timestamps_ms[index],
                ) != Some(1)
            }
            None => {
                let gap = i128::from(timestamps_ms[index]) - i128::from(timestamps_ms[index - 1]);
                let first_gap = i128::from(timestamps_ms[1]) - i128::from(timestamps_ms[0]);
                gap != first_gap
            }
        };
        if irregular {
            return index;
        }
    }
    // Callers only ask when the axis is known irregular, so a break
    // exists; index 1 is the deterministic fallback.
    1
}

/// Whether every consecutive pair is exactly one lattice step apart
/// (no missing lattice points).
fn is_complete_pattern(pattern: GridPattern, parts: &[LocalParts], timestamps_ms: &[i64]) -> bool {
    (1..timestamps_ms.len()).all(|index| {
        pattern_step_multiple(
            pattern,
            &parts[index - 1],
            &parts[index],
            timestamps_ms[index - 1],
            timestamps_ms[index],
        ) == Some(1)
    })
}

/// Three-letter month abbreviation for frequency labels.
pub(crate) const fn month_abbrev(month: u32) -> &'static str {
    match month {
        1 => "JAN",
        2 => "FEB",
        3 => "MAR",
        4 => "APR",
        5 => "MAY",
        6 => "JUN",
        7 => "JUL",
        8 => "AUG",
        9 => "SEP",
        10 => "OCT",
        11 => "NOV",
        _ => "DEC",
    }
}

/// Three-letter weekday abbreviation (Monday = 0) for weekly labels.
pub(crate) const fn weekday_abbrev(weekday: u32) -> &'static str {
    match weekday {
        0 => "MON",
        1 => "TUE",
        2 => "WED",
        3 => "THU",
        4 => "FRI",
        5 => "SAT",
        _ => "SUN",
    }
}

/// pandas-style frequency label for a complete lattice pattern.
/// Monthly/quarterly/yearly multiples follow pandas anchors
/// (`MS`, `QS-JAN`, `YS-JAN`, `ME`, `QE-JAN`, `YE-JAN`); fixed steps
/// use the largest whole unit (`h`, `15min`, `15D`, `90s`, ...).
pub(crate) fn frequency_label(pattern: GridPattern, first: &LocalParts) -> String {
    match pattern {
        GridPattern::MonthBegin { step_months } => month_label(step_months, first.month, true),
        GridPattern::MonthEnd { step_months } => month_label(step_months, first.month, false),
        GridPattern::BusinessDay { step_business_days } => {
            if step_business_days == 1 {
                "B".to_owned()
            } else {
                format!("{step_business_days}B")
            }
        }
        GridPattern::CalendarDaily { step_days, .. } => {
            if step_days == 1 {
                "D".to_owned()
            } else if step_days == 7 {
                format!("W-{}", weekday_abbrev(first.weekday))
            } else {
                format!("{step_days}D")
            }
        }
        GridPattern::FixedMs { step_ms } => fixed_label(step_ms),
    }
}

/// Month-pattern label: `MS`/`ME` for step 1, `QS-…`/`QE-…` for
/// step 3, `YS-…`/`YE-…` for step 12, else `{n}MS`/`{n}ME`.
pub(crate) fn month_label(step_months: i128, anchor_month: u32, begin: bool) -> String {
    let abbrev = month_abbrev(anchor_month);
    match step_months {
        1 if begin => "MS".to_owned(),
        1 => "ME".to_owned(),
        3 if begin => format!("QS-{abbrev}"),
        3 => format!("QE-{abbrev}"),
        12 if begin => format!("YS-{abbrev}"),
        12 => format!("YE-{abbrev}"),
        other if begin => format!("{other}MS"),
        other => format!("{other}ME"),
    }
}

/// Fixed-step label with singular units (`1` omitted) like pandas:
/// `ms`, `s`, `min`, `h`, `D` and multiples (`15min`, `2h`, ...).
pub(crate) fn fixed_label(step_ms: i128) -> String {
    let units: [(i128, &str); 5] = [
        (DAY_MS, "D"),
        (HOUR_MS, "h"),
        (60_000, "min"),
        (1_000, "s"),
        (1, "ms"),
    ];
    for (unit_ms, unit_name) in units {
        if step_ms % unit_ms == 0 {
            let count = step_ms / unit_ms;
            return if count == 1 {
                unit_name.to_owned()
            } else {
                format!("{count}{unit_name}")
            };
        }
    }
    format!("{step_ms}ms")
}

/// Infer the frequency (cadence) of an axis in `zone`, pandas-style:
/// every consecutive pair must be exactly one lattice step apart.
/// Returns a deterministic label (`MS`, `YS-JAN`, `B`, `D`, `W-SUN`,
/// `h`, `15min`, ...). Fewer than three timestamps cannot establish
/// a cadence (one interval is evidence of nothing), and any axis
/// that is not a single complete pattern is an
/// `IrregularFrequency` error — a frequency is never guessed.
pub(crate) fn compute_infer_frequency(
    timestamps_ms: &[i64],
    zone_text: &str,
) -> Result<String, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let zone = parse_zone(zone_text)?;
    if timestamps_ms.len() < 3 {
        return Err(SeriesError::InsufficientSamples {
            required: 3,
            actual: timestamps_ms.len(),
        });
    }
    let parts = all_local_parts(timestamps_ms, zone)?;
    let pattern = infer_grid_pattern(&parts, timestamps_ms);
    match pattern {
        Some(found) if is_complete_pattern(found, &parts, timestamps_ms) => {
            let first = parts.first().ok_or(SeriesError::EmptyInput)?;
            Ok(frequency_label(found, first))
        }
        other => Err(SeriesError::IrregularFrequency {
            index: first_irregular_index(other, &parts, timestamps_ms),
        }),
    }
}

/// Seasonal period (observations per cycle) for an inferred lattice
/// pattern, mirroring statsmodels `freq_to_period`: yearly -> 1,
/// quarterly -> 4, monthly -> 12, weekly (7 calendar days) -> 52,
/// daily -> 7, business-day (step 1) -> 5, hourly -> 24. Every other
/// pattern/step (e.g. `2MS`, `15min`, `2h`) has no statsmodels
/// mapping and returns `None`.
pub(crate) const fn period_for_pattern(pattern: GridPattern) -> Option<u32> {
    match pattern {
        GridPattern::MonthBegin { step_months } | GridPattern::MonthEnd { step_months } => {
            match step_months {
                1 => Some(12),
                3 => Some(4),
                12 => Some(1),
                _ => None,
            }
        }
        GridPattern::BusinessDay {
            step_business_days: 1,
        } => Some(5),
        GridPattern::CalendarDaily { step_days, .. } => match step_days {
            1 => Some(7),
            7 => Some(52),
            _ => None,
        },
        GridPattern::FixedMs { step_ms } => match step_ms {
            DAY_MS => Some(7),
            HOUR_MS => Some(24),
            _ => None,
        },
        _ => None,
    }
}

/// Infer the seasonal period of an axis in `zone` for
/// `seasonal_decompose_series(period = 0)`: the axis must be one
/// complete regular lattice (exactly the [`compute_infer_frequency`]
/// condition, including the at-least-three-timestamps rule), and its
/// pattern must map through [`period_for_pattern`] — the same
/// yearly/quarterly/monthly/weekly/daily/business/hourly table
/// statsmodels `freq_to_period` applies to a pandas index frequency.
/// An unmappable (but complete) frequency is a
/// `FrequencyPeriodUnknown` error naming the inferred label, never a
/// guessed period.
pub(crate) fn compute_inferred_period(
    timestamps_ms: &[i64],
    zone_text: &str,
) -> Result<u32, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let zone = parse_zone(zone_text)?;
    if timestamps_ms.len() < 3 {
        return Err(SeriesError::InsufficientSamples {
            required: 3,
            actual: timestamps_ms.len(),
        });
    }
    let parts = all_local_parts(timestamps_ms, zone)?;
    let pattern = infer_grid_pattern(&parts, timestamps_ms);
    match pattern {
        Some(found) if is_complete_pattern(found, &parts, timestamps_ms) => {
            match period_for_pattern(found) {
                Some(period) => Ok(period),
                None => {
                    let first = parts.first().ok_or(SeriesError::EmptyInput)?;
                    Err(SeriesError::FrequencyPeriodUnknown {
                        label: frequency_label(found, first),
                    })
                }
            }
        }
        other => Err(SeriesError::IrregularFrequency {
            index: first_irregular_index(other, &parts, timestamps_ms),
        }),
    }
}

/// Whether the axis is a complete regular grid in `zone` (the same
/// condition [`compute_infer_frequency`] succeeds under). This is
/// the explicit gate for the observation-order statistics that
/// silently assume one row per lattice step (lags, seasonal periods,
/// forecasts): callers check it — or resample onto the inferred
/// grid first — instead of feeding a gappy axis to those exports.
/// Structural axis errors (empty/duplicate/unsorted) and zone
/// errors are `Err`; irregular or too-short axes are `Ok(false)`.
pub(crate) fn compute_has_regular_grid(
    timestamps_ms: &[i64],
    zone_text: &str,
) -> Result<bool, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let zone = parse_zone(zone_text)?;
    if timestamps_ms.len() < 3 {
        return Ok(false);
    }
    let parts = all_local_parts(timestamps_ms, zone)?;
    Ok(match infer_grid_pattern(&parts, timestamps_ms) {
        Some(pattern) => is_complete_pattern(pattern, &parts, timestamps_ms),
        None => false,
    })
}

/// Calendar period selectable through the `&str` argument
/// (`calendar_sine_series`): the local calendar cycle whose
/// fractional progress drives the sine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CalendarPeriod {
    /// `"day"`: the local calendar day (local midnight to the next
    /// local midnight — 23h/25h of epoch-ms across a DST transition
    /// in a DST zone, 24h in UTC/fixed-offset zones).
    Day,
    /// `"week"`: the local Monday-start week (this crate's
    /// `weekday` convention is Monday = 0).
    Week,
    /// `"month"`: the local calendar month.
    Month,
    /// `"year"`: the local calendar year (leap years included).
    Year,
}

/// Parse the calendar-sine period argument (trimmed, case-sensitive,
/// no empty-string default).
pub(crate) fn parse_calendar_period(period: &str) -> Result<CalendarPeriod, SeriesError> {
    match period.trim() {
        "day" => Ok(CalendarPeriod::Day),
        "week" => Ok(CalendarPeriod::Week),
        "month" => Ok(CalendarPeriod::Month),
        "year" => Ok(CalendarPeriod::Year),
        other => Err(SeriesError::UnknownCalendarPeriod(other.to_owned())),
    }
}

/// Epoch-ms (`i128`) of the local midnight starting `epoch_day` in
/// `zone`.
fn local_midnight_epoch_128(
    epoch_day: i128,
    zone: Zone,
    original_input: &str,
) -> Result<i128, SeriesError> {
    let (year, month, day) = civil_from_days(epoch_day);
    local_to_epoch_128(year, month, day, 0, zone, original_input)
}

/// `(period_key, start_epoch_ms, end_epoch_ms)` of the local calendar
/// period containing `parts` under `period`. The key identifies the
/// period (epoch day / Monday epoch day / absolute month index /
/// year) so callers can cache one boundary pair across the many
/// samples of a dense series inside the same period. Boundaries are
/// zone-local midnights resolved through
/// [`local_to_epoch_128`], so DST transitions shift them exactly as
/// the other calendar exports' grids do.
fn calendar_period_bounds(
    parts: &LocalParts,
    period: CalendarPeriod,
    zone: Zone,
    original_input: &str,
) -> Result<(i128, i128, i128), SeriesError> {
    match period {
        CalendarPeriod::Day => {
            let start = local_midnight_epoch_128(parts.epoch_day, zone, original_input)?;
            let end = local_midnight_epoch_128(parts.epoch_day + 1, zone, original_input)?;
            Ok((parts.epoch_day, start, end))
        }
        CalendarPeriod::Week => {
            let monday = parts.epoch_day - i128::from(parts.weekday);
            let start = local_midnight_epoch_128(monday, zone, original_input)?;
            let end = local_midnight_epoch_128(monday + 7, zone, original_input)?;
            Ok((monday, start, end))
        }
        CalendarPeriod::Month => {
            let start = local_to_epoch_128(parts.year, parts.month, 1, 0, zone, original_input)?;
            let (next_year, next_month) = month_from_index(parts.month_index() + 1);
            let end = local_to_epoch_128(next_year, next_month, 1, 0, zone, original_input)?;
            Ok((parts.month_index(), start, end))
        }
        CalendarPeriod::Year => {
            let start = local_to_epoch_128(parts.year, 1, 1, 0, zone, original_input)?;
            let end = local_to_epoch_128(parts.year + 1, 1, 1, 0, zone, original_input)?;
            Ok((parts.year, start, end))
        }
    }
}

/// Calendar sine of each timestamp: `sin(pi * f)` where `f` is the
/// fraction of the containing local calendar period (`period` in
/// `zone`) elapsed at that instant, by epoch-ms between the zone-
/// local period boundaries (so a DST day/week/month/year is its
/// true 23h/25h, 167h/169h, … epoch length). The sine therefore
/// starts at `0` at each local period start, peaks at `1`
/// mid-period, and returns toward `0` at the period end
/// (`00:00`–`23:59` map to `sin(0)`–`sin(pi)` for `"day"`); it is a
/// deterministic function of the timestamps alone, built to be used
/// as an extra candidate series for feature selection (a target
/// that varies with the time of day/week/month/year correlates
/// with the matching sine, one that does not does not). One output
/// per input timestamp, aligned with the input axis; sampling
/// exactly on period starts (e.g. monthly midnights under `"day"`)
/// yields a constant-zero series, which downstream statistics
/// reject as constant exactly like any other constant series.
pub(crate) fn compute_calendar_sine(
    timestamps_ms: &[i64],
    period: &str,
    zone_text: &str,
) -> Result<Vec<f64>, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let zone = parse_zone(zone_text)?;
    let period = parse_calendar_period(period)?;
    let mut output = Vec::with_capacity(timestamps_ms.len());
    // Boundary cache: (period_key, start, end) for the period of the
    // previous sample; timestamps are strictly increasing, so bounds
    // only move forward and one entry suffices.
    let mut cached: Option<(i128, i128, i128)> = None;
    for &timestamp_ms in timestamps_ms {
        let label = timestamp_ms.to_string();
        let parts = local_parts(timestamp_ms, zone, &label)?;
        let (_key, start, end) = match cached {
            Some(bounds) if bounds.0 == calendar_period_key(&parts, period) => bounds,
            _ => {
                let bounds = calendar_period_bounds(&parts, period, zone, &label)?;
                cached = Some(bounds);
                bounds
            }
        };
        let span = end - start;
        if span <= 0 {
            return Err(SeriesError::ArithmeticOverflow);
        }
        let elapsed = i128::from(timestamp_ms) - start;
        // `elapsed`/`span` are period-sized (at most one leap year
        // of milliseconds, far below 2^53), so both conversions are
        // exact. The clamp only guards rounding at the very end of
        // a period, keeping sin's argument in [0, pi].
        #[allow(
            clippy::cast_precision_loss,
            reason = "period-sized millisecond counts are far below 2^53, so f64 conversion is exact here"
        )]
        let fraction = ((elapsed as f64) / (span as f64)).clamp(0.0, 1.0);
        output.push(finite_checked((core::f64::consts::PI * fraction).sin())?);
    }
    Ok(output)
}

/// Period key of `parts` under `period` (mirrors the first element
/// of [`calendar_period_bounds`]), for the boundary cache.
fn calendar_period_key(parts: &LocalParts, period: CalendarPeriod) -> i128 {
    match period {
        CalendarPeriod::Day => parts.epoch_day,
        CalendarPeriod::Week => parts.epoch_day - i128::from(parts.weekday),
        CalendarPeriod::Month => parts.year * 12 + i128::from(parts.month) - 1,
        CalendarPeriod::Year => parts.year,
    }
}

/// Calendar/time feature selectable through the §10.11
/// comma-separated list (`calendar_features_series`): one
/// zone-local field (or its cyclic sin/cos encoding) of each
/// timestamp, derived from the zone-local parts in the explicit
/// `zone` (the §10.4 supported set — timezone is never implicit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CalendarFeature {
    /// `"hour"`: local hour 0-23.
    Hour,
    /// `"minute"`: local minute 0-59.
    Minute,
    /// `"second"`: local second 0-59 (the millisecond remainder is
    /// the separate `"millisecond"` feature).
    Second,
    /// `"millisecond"`: millisecond within the local second 0-999.
    Millisecond,
    /// `"day"`: local day of month 1-31.
    Day,
    /// `"month"`: local month 1-12.
    Month,
    /// `"year"`: full local year (proleptic Gregorian, as `f64`).
    Year,
    /// `"dayofyear"`: local day of year 1-366.
    DayOfYear,
    /// `"dayofweek"`: local weekday, Monday = 0 .. Sunday = 6
    /// (the pandas/numpy `dayofweek` convention; the same numbering
    /// as this crate's internal `weekday`).
    DayOfWeek,
    /// `"quarter"`: local calendar quarter 1-4.
    Quarter,
    /// `"weekend"`: `1.0` on Saturday/Sunday, else `0.0`.
    Weekend,
    /// `"hour_sin"`: `sin(2π·hour/24)` (integer hour; minutes ignored).
    HourSin,
    /// `"hour_cos"`: `cos(2π·hour/24)`.
    HourCos,
    /// `"dayofweek_sin"`: `sin(2π·dayofweek/7)`.
    DayOfWeekSin,
    /// `"dayofweek_cos"`: `cos(2π·dayofweek/7)`.
    DayOfWeekCos,
    /// `"month_sin"`: `sin(2π·(month-1)/12)` (January at angle 0).
    MonthSin,
    /// `"month_cos"`: `cos(2π·(month-1)/12)`.
    MonthCos,
    /// `"dayofyear_sin"`: `sin(2π·(dayofyear-1)/days_in_year)`.
    DayOfYearSin,
    /// `"dayofyear_cos"`: `cos(2π·(dayofyear-1)/days_in_year)`.
    DayOfYearCos,
}

/// Parse one calendar-feature token (exact, case-sensitive; the
/// caller has already trimmed it).
fn parse_calendar_feature(token: &str) -> Result<CalendarFeature, SeriesError> {
    match token {
        "hour" => Ok(CalendarFeature::Hour),
        "minute" => Ok(CalendarFeature::Minute),
        "second" => Ok(CalendarFeature::Second),
        "millisecond" => Ok(CalendarFeature::Millisecond),
        "day" => Ok(CalendarFeature::Day),
        "month" => Ok(CalendarFeature::Month),
        "year" => Ok(CalendarFeature::Year),
        "dayofyear" => Ok(CalendarFeature::DayOfYear),
        "dayofweek" => Ok(CalendarFeature::DayOfWeek),
        "quarter" => Ok(CalendarFeature::Quarter),
        "weekend" => Ok(CalendarFeature::Weekend),
        "hour_sin" => Ok(CalendarFeature::HourSin),
        "hour_cos" => Ok(CalendarFeature::HourCos),
        "dayofweek_sin" => Ok(CalendarFeature::DayOfWeekSin),
        "dayofweek_cos" => Ok(CalendarFeature::DayOfWeekCos),
        "month_sin" => Ok(CalendarFeature::MonthSin),
        "month_cos" => Ok(CalendarFeature::MonthCos),
        "dayofyear_sin" => Ok(CalendarFeature::DayOfYearSin),
        "dayofyear_cos" => Ok(CalendarFeature::DayOfYearCos),
        other => Err(SeriesError::UnknownCalendarFeature(other.to_owned())),
    }
}

/// Parse the comma-separated calendar-feature list (§10.11): tokens
/// are trimmed and case-sensitive, the list must hold at least one
/// feature (`EmptyFeatureSelection` for an empty/all-whitespace
/// string), every token must be documented (`UnknownCalendarFeature`,
/// including an empty token from a leading/trailing/doubled comma),
/// and no feature may repeat (`DuplicateFeatureName`). Output order
/// is the caller's order.
pub(crate) fn parse_calendar_features(features: &str) -> Result<Vec<CalendarFeature>, SeriesError> {
    if features.trim().is_empty() {
        return Err(SeriesError::EmptyFeatureSelection);
    }
    let mut selected: Vec<CalendarFeature> = Vec::new();
    for token in features.split(',') {
        let token = token.trim();
        let feature = parse_calendar_feature(token)?;
        if selected.contains(&feature) {
            return Err(SeriesError::DuplicateFeatureName(token.to_owned()));
        }
        selected.push(feature);
    }
    Ok(selected)
}

/// One timestamp's selected calendar features from its zone-local
/// parts. Integer fields are exact `f64` values (the year is below
/// 2^53 over the whole `i64` epoch-ms range); the cyclic encodings
/// use the documented integer-hour/weekday/month/dayofyear inputs
/// (sub-unit remainders are *not* interpolated — `hour_sin` of
/// 06:59 is the 06:00 value), pinned in §10.11.
fn calendar_feature_values(
    parts: &LocalParts,
    selected: &[CalendarFeature],
) -> Result<Vec<f64>, SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "zone-local fields are small calendar counts (hour < 24, month <= 12, year within the i64 epoch-ms range), far below 2^53, so f64 is exact here"
    )]
    let (hour, minute, second, millisecond) = (
        (parts.ms_of_day / 3_600_000) as f64,
        ((parts.ms_of_day / 60_000) % 60) as f64,
        ((parts.ms_of_day / 1_000) % 60) as f64,
        (parts.ms_of_day % 1_000) as f64,
    );
    let day_of_year = parts.epoch_day - days_from_civil(parts.year, 1, 1) + 1;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "day-of-year is in 1..=366 and the year count is far below 2^53, so f64 is exact here"
    )]
    let (dayofyear, year) = (day_of_year as f64, parts.year as f64);
    let days_in_year = if is_leap_year(parts.year) {
        366.0
    } else {
        365.0
    };
    let (month, weekday) = (f64::from(parts.month), f64::from(parts.weekday));
    let two_pi = 2.0 * core::f64::consts::PI;
    let mut row = Vec::with_capacity(selected.len());
    for &feature in selected {
        let value = match feature {
            CalendarFeature::Hour => hour,
            CalendarFeature::Minute => minute,
            CalendarFeature::Second => second,
            CalendarFeature::Millisecond => millisecond,
            CalendarFeature::Day => f64::from(parts.day),
            CalendarFeature::Month => month,
            CalendarFeature::Year => year,
            CalendarFeature::DayOfYear => dayofyear,
            CalendarFeature::DayOfWeek => weekday,
            CalendarFeature::Quarter => f64::from((parts.month - 1) / 3) + 1.0,
            CalendarFeature::Weekend => {
                if parts.weekday >= 5 {
                    1.0
                } else {
                    0.0
                }
            }
            CalendarFeature::HourSin => (two_pi * hour / 24.0).sin(),
            CalendarFeature::HourCos => (two_pi * hour / 24.0).cos(),
            CalendarFeature::DayOfWeekSin => (two_pi * weekday / 7.0).sin(),
            CalendarFeature::DayOfWeekCos => (two_pi * weekday / 7.0).cos(),
            CalendarFeature::MonthSin => (two_pi * (month - 1.0) / 12.0).sin(),
            CalendarFeature::MonthCos => (two_pi * (month - 1.0) / 12.0).cos(),
            CalendarFeature::DayOfYearSin => (two_pi * (dayofyear - 1.0) / days_in_year).sin(),
            CalendarFeature::DayOfYearCos => (two_pi * (dayofyear - 1.0) / days_in_year).cos(),
        };
        row.push(finite_checked(value)?);
    }
    Ok(row)
}

/// Calendar/time features of each timestamp in `zone` (§10.11(b)):
/// flat row-major `n × k` for the caller's comma-separated feature
/// list (`features`, documented tokens — see [`CalendarFeature`]
/// and [`parse_calendar_features`]), one row per input timestamp,
/// aligned with it. Every field is derived from the zone-local
/// civil components of the epoch-ms instant in the explicit `zone`
/// (§10.4 supported set, DST-aware: local hour/day/weekday follow
/// the offset in effect at that instant), so the same instant
/// yields different features in different zones by design.
///
/// Validation order: timestamp axis (`validate_timestamps`), zone,
/// then the feature list (mirroring `calendar_sine_series`' zone-
/// then-period order), then the `MAX_FEATURE_ENTRIES` entry cap on
/// the flat `n × k` output (checked before allocating, like every
/// other feature-matrix export).
pub(crate) fn compute_calendar_features(
    timestamps_ms: &[i64],
    features: &str,
    zone_text: &str,
) -> Result<Vec<f64>, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let zone = parse_zone(zone_text)?;
    let selected = parse_calendar_features(features)?;
    let entries = checked_feature_entries(timestamps_ms.len(), selected.len())?;
    let mut output = Vec::with_capacity(entries);
    for &timestamp_ms in timestamps_ms {
        let label = timestamp_ms.to_string();
        let parts = local_parts(timestamp_ms, zone, &label)?;
        output.extend(calendar_feature_values(&parts, &selected)?);
    }
    Ok(output)
}

/// Resample-onto-inferred-grid mode (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResampleMode {
    /// Aggregate observed samples per lattice bucket (downsampling;
    /// empty bucket is an atomic error, as in `downsample_series`).
    Aggregate,
    /// Linearly interpolate onto the lattice points inside the
    /// observed range (upsampling; gap gate as in
    /// `upsample_series_linear`).
    Interpolate,
}

/// Parse the resample mode argument (trimmed, case-sensitive, no
/// empty default).
fn parse_resample_mode(mode: &str) -> Result<ResampleMode, SeriesError> {
    match mode.trim() {
        "aggregate" => Ok(ResampleMode::Aggregate),
        "interpolate" => Ok(ResampleMode::Interpolate),
        other => Err(SeriesError::UnknownResampleMode(other.to_owned())),
    }
}

/// Naive ISO label for a local civil date-time, used as the input
/// description in DST gap/overlap errors during grid generation
/// (where there is no user-supplied text to quote).
fn naive_iso_label(year: i128, month: u32, day: u32, ms_of_day: i64) -> String {
    format!(
        "{}-{:02}-{:02}T{:02}:{:02}:{:02}",
        format_year(year),
        month,
        day,
        ms_of_day / 3_600_000,
        (ms_of_day % 3_600_000) / 60_000,
        (ms_of_day % 60_000) / 1_000
    )
}

/// Epoch-ms (`i128`) of lattice point `k` under `pattern`, counting
/// from the first sample's local parts. Calendar patterns rebuild
/// the local date-time and resolve it in `zone`, so DST transitions
/// shift the epoch-ms spacing exactly as a tz-aware pandas
/// date-range does.
fn pattern_point_128(
    pattern: GridPattern,
    first: &LocalParts,
    first_ms: i64,
    step_index: i128,
    zone: Zone,
) -> Result<i128, SeriesError> {
    match pattern {
        GridPattern::FixedMs { step_ms } => Ok(i128::from(first_ms) + step_index * step_ms),
        GridPattern::CalendarDaily {
            step_days,
            ms_of_day,
        } => {
            let epoch_day = first.epoch_day + step_index * step_days;
            let (year, month, day) = civil_from_days(epoch_day);
            local_to_epoch_128(
                year,
                month,
                day,
                ms_of_day,
                zone,
                &naive_iso_label(year, month, day, ms_of_day),
            )
        }
        GridPattern::BusinessDay { step_business_days } => {
            let epoch_day = add_business_days(first.epoch_day, step_index * step_business_days);
            let (year, month, day) = civil_from_days(epoch_day);
            local_to_epoch_128(
                year,
                month,
                day,
                0,
                zone,
                &naive_iso_label(year, month, day, 0),
            )
        }
        GridPattern::MonthBegin { step_months } => {
            let (year, month) = month_from_index(first.month_index() + step_index * step_months);
            local_to_epoch_128(year, month, 1, 0, zone, &naive_iso_label(year, month, 1, 0))
        }
        GridPattern::MonthEnd { step_months } => {
            let (year, month) = month_from_index(first.month_index() + step_index * step_months);
            let last_day = days_in_month(year, month);
            local_to_epoch_128(
                year,
                month,
                last_day,
                0,
                zone,
                &naive_iso_label(year, month, last_day, 0),
            )
        }
    }
}

/// `(year, month)` for an absolute month index.
const fn month_from_index(month_index: i128) -> (i128, u32) {
    let year = month_index.div_euclid(12);
    let month_remainder = month_index.rem_euclid(12);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rem_euclid(12) is in 0..=11, so month is in 1..=12"
    )]
    let month = (month_remainder as u32) + 1;
    (year, month)
}

/// Number of lattice points from the first sample to the last
/// (inclusive), as `u128`, for the pre-allocation cap check.
fn lattice_point_count(
    pattern: GridPattern,
    first: &LocalParts,
    last: &LocalParts,
    first_ms: i64,
    last_ms: i64,
) -> Result<u128, SeriesError> {
    let steps_between = match pattern {
        GridPattern::MonthBegin { step_months } | GridPattern::MonthEnd { step_months } => {
            (last.month_index() - first.month_index()) / step_months
        }
        GridPattern::BusinessDay { step_business_days } => {
            (business_ordinal(last.epoch_day) - business_ordinal(first.epoch_day))
                / step_business_days
        }
        GridPattern::CalendarDaily { step_days, .. } => {
            (last.epoch_day - first.epoch_day) / step_days
        }
        GridPattern::FixedMs { step_ms } => (i128::from(last_ms) - i128::from(first_ms)) / step_ms,
    };
    let points = steps_between + 1;
    u128::try_from(points).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Resample onto the lattice inferred from the axis itself, in
/// `zone`. Unlike [`compute_infer_frequency`], the lattice may
/// contain points with no observed sample (missing periods): those
/// are exactly where the reused gap rules bite.
///
/// * `"aggregate"`: buckets are consecutive lattice intervals
///   `[g_k, g_{k+1})` (the last bucket ends at the next lattice
///   point after the last sample); each bucket aggregates its
///   observed samples with the explicit `aggregation`, and any
///   empty bucket errors atomically (`EmptyBucket`) exactly as in
///   `downsample_series`. Output timestamps are the bucket starts.
/// * `"interpolate"`: output points are the lattice points inside
///   `[first, last]`; a point on a sample returns the observed
///   value, otherwise linear interpolation as in
///   `upsample_series_linear`, erroring (`GapTooLarge`) when the
///   bracketing sample gap exceeds `max_gap_ms`. The
///   `aggregation` argument is validated but otherwise ignored in
///   this mode (the signature is uniform across modes).
///
/// Validation order: series structure, zone, mode, aggregation,
/// `max_gap_ms`, then pattern inference and the gap rules. The
/// point count is capped at `MAX_RESAMPLED_POINTS` before
/// generating the grid.
pub(crate) fn compute_resample_onto_inferred_grid(
    timestamps_ms: &[i64],
    values: &[f64],
    zone_text: &str,
    mode_text: &str,
    aggregation_text: &str,
    max_gap_ms: i64,
) -> Result<ResampledSeries, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let zone = parse_zone(zone_text)?;
    let mode = parse_resample_mode(mode_text)?;
    let aggregation = parse_aggregation(aggregation_text)?;
    if max_gap_ms < 0 {
        return Err(SeriesError::InvalidMaxGap { max_gap_ms });
    }
    if timestamps_ms.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: timestamps_ms.len(),
        });
    }
    let parts = all_local_parts(timestamps_ms, zone)?;
    let pattern = infer_grid_pattern(&parts, timestamps_ms).ok_or_else(|| {
        SeriesError::IrregularFrequency {
            index: first_irregular_index(None, &parts, timestamps_ms),
        }
    })?;
    let first = parts.first().copied().ok_or(SeriesError::EmptyInput)?;
    let last = parts.last().copied().ok_or(SeriesError::EmptyInput)?;
    let first_ms = *timestamps_ms.first().ok_or(SeriesError::EmptyInput)?;
    let last_ms = *timestamps_ms.last().ok_or(SeriesError::EmptyInput)?;
    let point_count_128 = lattice_point_count(pattern, &first, &last, first_ms, last_ms)?;
    if point_count_128
        > u128::try_from(MAX_RESAMPLED_POINTS).map_err(|_| SeriesError::ArithmeticOverflow)?
    {
        return Err(SeriesError::TooManyPoints {
            count: point_count_128,
            limit: MAX_RESAMPLED_POINTS,
        });
    }
    let point_count =
        usize::try_from(point_count_128).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // Lattice boundaries as i128: the final aggregate bucket needs
    // the point after the last sample, which may exceed i64::MAX.
    let boundary_count = match mode {
        ResampleMode::Aggregate => point_count + 1,
        ResampleMode::Interpolate => point_count,
    };
    let mut boundaries = Vec::with_capacity(boundary_count);
    for step_index in 0..boundary_count {
        let step_index_128 =
            i128::try_from(step_index).map_err(|_| SeriesError::ArithmeticOverflow)?;
        boundaries.push(pattern_point_128(
            pattern,
            &first,
            first_ms,
            step_index_128,
            zone,
        )?);
    }
    match mode {
        ResampleMode::Aggregate => {
            aggregate_onto_boundaries(timestamps_ms, values, &boundaries, aggregation)
        }
        ResampleMode::Interpolate => {
            interpolate_onto_points(timestamps_ms, values, &boundaries, max_gap_ms)
        }
    }
}

/// Aggregate mode: one output per `[boundary_k, boundary_{k+1})`
/// bucket; an empty bucket is an atomic `EmptyBucket` error.
fn aggregate_onto_boundaries(
    timestamps_ms: &[i64],
    values: &[f64],
    boundaries_128: &[i128],
    aggregation: Aggregation,
) -> Result<ResampledSeries, SeriesError> {
    let mut bucket_starts = Vec::with_capacity(boundaries_128.len().saturating_sub(1));
    let mut bucket_values = Vec::with_capacity(boundaries_128.len().saturating_sub(1));
    for index in 0..boundaries_128.len().saturating_sub(1) {
        let bucket_start_128 = boundaries_128[index];
        let bucket_end_128 = boundaries_128[index + 1];
        let lo =
            timestamps_ms.partition_point(|&timestamp| i128::from(timestamp) < bucket_start_128);
        let hi = timestamps_ms.partition_point(|&timestamp| i128::from(timestamp) < bucket_end_128);
        if lo == hi {
            return Err(SeriesError::EmptyBucket {
                index,
                start_ms: i64_from_i128(bucket_start_128)?,
                end_ms: i64_from_i128(bucket_end_128)?,
            });
        }
        let bucket_values_slice = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        let bucket_start = i64_from_i128(bucket_start_128)?;
        let bucket_end = i64_from_i128(bucket_end_128)?;
        bucket_values.push(aggregate_slice(
            bucket_values_slice,
            aggregation,
            bucket_start,
            bucket_end,
        )?);
        bucket_starts.push(bucket_start);
    }
    Ok(ResampledSeries {
        timestamps_ms: bucket_starts,
        values: bucket_values,
    })
}

/// Interpolate mode: one output per lattice point; exact samples
/// pass through, interior points interpolate linearly between their
/// bracketing samples subject to the `max_gap_ms` gate (the same
/// weighted form and errors as `upsample_series_linear`).
fn interpolate_onto_points(
    timestamps_ms: &[i64],
    values: &[f64],
    points_128: &[i128],
    max_gap_ms: i64,
) -> Result<ResampledSeries, SeriesError> {
    let mut grid = Vec::with_capacity(points_128.len());
    let mut interpolated = Vec::with_capacity(points_128.len());
    for &point_128 in points_128 {
        let point_ms = i64_from_i128(point_128)?;
        let position = timestamps_ms.partition_point(|&timestamp| timestamp < point_ms);
        let value = match timestamps_ms.get(position) {
            Some(&sample_ms) if sample_ms == point_ms => *values
                .get(position)
                .ok_or(SeriesError::ArithmeticOverflow)?,
            _ => {
                let previous_index = position
                    .checked_sub(1)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let t0 = *timestamps_ms
                    .get(previous_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let t1 = *timestamps_ms
                    .get(position)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let v0 = *values
                    .get(previous_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let v1 = *values
                    .get(position)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let gap = i128::from(t1) - i128::from(t0);
                if gap == 0 {
                    return Err(SeriesError::ZeroDuration);
                }
                if gap > i128::from(max_gap_ms) {
                    return Err(SeriesError::GapTooLarge {
                        index: position,
                        gap_ms: gap,
                        max_gap_ms,
                    });
                }
                #[allow(
                    clippy::float_cmp,
                    reason = "exact equality is the flat-segment shortcut, as in upsample_series_linear"
                )]
                if v0 == v1 {
                    v0
                } else {
                    let weight = ratio_i128(i128::from(point_ms) - i128::from(t0), gap);
                    let midpoint = v0 * (1.0 - weight) + v1 * weight;
                    if !midpoint.is_finite() {
                        return Err(SeriesError::NonFiniteResult);
                    }
                    midpoint
                }
            }
        };
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        grid.push(point_ms);
        interpolated.push(value);
    }
    Ok(ResampledSeries {
        timestamps_ms: grid,
        values: interpolated,
    })
}

/// Lattice timestamps inferred from a sorted, strictly increasing axis
/// in `zone`: every lattice point from the first timestamp to the last
/// (inclusive), allowing missing points (the same inference
/// [`compute_resample_onto_inferred_grid`] uses — completeness is not
/// required). Shared with the multi-series alignment export
/// (`align_series_onto_inferred_grid` in `src/multiseries.rs`), whose
/// common grid is exactly this lattice over the pooled timestamps.
/// At least two timestamps are required (one timestamp evidences no
/// lattice step); an axis on no lattice is an `IrregularFrequency`
/// error at the first breaking index, and a lattice over
/// `MAX_RESAMPLED_POINTS` points is a `TooManyPoints` error checked
/// before generation.
pub(crate) fn compute_inferred_grid_timestamps(
    timestamps_ms: &[i64],
    zone: Zone,
) -> Result<Vec<i64>, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    if timestamps_ms.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: timestamps_ms.len(),
        });
    }
    let parts = all_local_parts(timestamps_ms, zone)?;
    let pattern = infer_grid_pattern(&parts, timestamps_ms).ok_or_else(|| {
        SeriesError::IrregularFrequency {
            index: first_irregular_index(None, &parts, timestamps_ms),
        }
    })?;
    let first = parts.first().copied().ok_or(SeriesError::EmptyInput)?;
    let last = parts.last().copied().ok_or(SeriesError::EmptyInput)?;
    let first_ms = *timestamps_ms.first().ok_or(SeriesError::EmptyInput)?;
    let last_ms = *timestamps_ms.last().ok_or(SeriesError::EmptyInput)?;
    let point_count_128 = lattice_point_count(pattern, &first, &last, first_ms, last_ms)?;
    if point_count_128
        > u128::try_from(MAX_RESAMPLED_POINTS).map_err(|_| SeriesError::ArithmeticOverflow)?
    {
        return Err(SeriesError::TooManyPoints {
            count: point_count_128,
            limit: MAX_RESAMPLED_POINTS,
        });
    }
    let point_count =
        usize::try_from(point_count_128).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let mut grid = Vec::with_capacity(point_count);
    for step_index in 0..point_count {
        let step_index_128 =
            i128::try_from(step_index).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let point_128 = pattern_point_128(pattern, &first, first_ms, step_index_128, zone)?;
        grid.push(i64_from_i128(point_128)?);
    }
    Ok(grid)
}
