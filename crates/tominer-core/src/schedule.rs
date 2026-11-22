//! Fixed-offset `--timezone` parser and midnight-wrapping `--schedule` window evaluator.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;
use time::UtcOffset;

const MAX_OFFSET_SECS: i32 = 14 * 3600;
const MINUTES_PER_DAY: u16 = 24 * 60;

/// Errors returned when parsing `--timezone` or `--schedule`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleError {
    #[error("invalid timezone '{input}': expected '0', 'UTC', or fixed offset [+-]HH:MM in -14:00..=+14:00 (IANA names are not supported)")]
    InvalidTimezone { input: String },

    #[error("invalid schedule window '{input}': expected HH:MM-HH:MM with 00:00..=24:00 and start != end")]
    InvalidWindow { input: String },

    #[error("empty window segment in schedule '{input}'")]
    EmptyWindowSegment { input: String },
}

/// Fixed UTC offset (`-14:00..=+14:00`), rejecting IANA timezone names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TimezoneOffset {
    offset_secs: i32,
}

impl TimezoneOffset {
    /// UTC (`+00:00`).
    pub const UTC: Self = Self { offset_secs: 0 };

    /// Parses `"0"`, `"UTC"`, or `[+-]HH:MM` within `-14:00..=+14:00`.
    pub fn parse(input: &str) -> Result<Self, ScheduleError> {
        let s = input.trim();
        if s == "0" || s.eq_ignore_ascii_case("utc") {
            return Ok(Self::UTC);
        }

        let bytes = s.as_bytes();
        if bytes.len() != 6 || bytes[3] != b':' {
            return Err(ScheduleError::InvalidTimezone {
                input: input.to_string(),
            });
        }

        let sign: i32 = match bytes[0] {
            b'+' => 1,
            b'-' => -1,
            _ => {
                return Err(ScheduleError::InvalidTimezone {
                    input: input.to_string(),
                })
            }
        };

        let hh_str = &s[1..3];
        let mm_str = &s[4..6];
        if !hh_str.bytes().all(|b| b.is_ascii_digit())
            || !mm_str.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(ScheduleError::InvalidTimezone {
                input: input.to_string(),
            });
        }

        let hh: i32 = hh_str.parse().map_err(|_| ScheduleError::InvalidTimezone {
            input: input.to_string(),
        })?;
        let mm: i32 = mm_str.parse().map_err(|_| ScheduleError::InvalidTimezone {
            input: input.to_string(),
        })?;

        if mm >= 60 {
            return Err(ScheduleError::InvalidTimezone {
                input: input.to_string(),
            });
        }

        let total_secs = sign * (hh * 3600 + mm * 60);
        if !(-MAX_OFFSET_SECS..=MAX_OFFSET_SECS).contains(&total_secs) {
            return Err(ScheduleError::InvalidTimezone {
                input: input.to_string(),
            });
        }

        Ok(Self {
            offset_secs: total_secs,
        })
    }

    /// Returns the offset in seconds east of UTC.
    pub const fn as_secs(self) -> i32 {
        self.offset_secs
    }

    /// Converts to a `time::UtcOffset` for timestamp formatting.
    pub fn to_utc_offset(self) -> UtcOffset {
        UtcOffset::from_whole_seconds(self.offset_secs)
            .expect("TimezoneOffset is always within -14:00..=+14:00")
    }
}

impl fmt::Display for TimezoneOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.offset_secs == 0 {
            return f.write_str("UTC");
        }
        let sign = if self.offset_secs < 0 { '-' } else { '+' };
        let abs = self.offset_secs.unsigned_abs();
        let hh = abs / 3600;
        let mm = (abs % 3600) / 60;
        write!(f, "{sign}{hh:02}:{mm:02}")
    }
}

impl FromStr for TimezoneOffset {
    type Err = ScheduleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for TimezoneOffset {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for TimezoneOffset {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// A single daily time window `HH:MM-HH:MM` supporting midnight wrap (e.g. `22:00-06:00`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TimeWindow {
    start_minute: u16,
    end_minute: u16,
}

impl TimeWindow {
    /// Parses `HH:MM-HH:MM` where endpoints are in `00:00..=24:00` and `start != end`.
    pub fn parse(input: &str) -> Result<Self, ScheduleError> {
        let s = input.trim();
        let Some((start_s, end_s)) = s.split_once('-') else {
            return Err(ScheduleError::InvalidWindow {
                input: input.to_string(),
            });
        };

        let start_minute = parse_hhmm(start_s).ok_or_else(|| ScheduleError::InvalidWindow {
            input: input.to_string(),
        })?;
        let end_minute = parse_hhmm(end_s).ok_or_else(|| ScheduleError::InvalidWindow {
            input: input.to_string(),
        })?;

        if start_minute == end_minute {
            return Err(ScheduleError::InvalidWindow {
                input: input.to_string(),
            });
        }

        Ok(Self {
            start_minute,
            end_minute,
        })
    }

    /// Start time in minutes since midnight (`0..=1440`).
    pub const fn start_minute(self) -> u16 {
        self.start_minute
    }

    /// End time in minutes since midnight (`0..=1440`).
    pub const fn end_minute(self) -> u16 {
        self.end_minute
    }

    /// Returns `true` if `minute_of_day` (`0..1440`) falls within this window.
    pub const fn contains_minute(self, minute_of_day: u16) -> bool {
        if self.start_minute < self.end_minute {
            minute_of_day >= self.start_minute && minute_of_day < self.end_minute
        } else {
            // Midnight-wrapping window, e.g. 22:00-06:00.
            minute_of_day >= self.start_minute || minute_of_day < self.end_minute
        }
    }
}

fn parse_hhmm(s: &str) -> Option<u16> {
    let bytes = s.as_bytes();
    if bytes.len() != 5 || bytes[2] != b':' {
        return None;
    }
    if !bytes[0].is_ascii_digit()
        || !bytes[1].is_ascii_digit()
        || !bytes[3].is_ascii_digit()
        || !bytes[4].is_ascii_digit()
    {
        return None;
    }
    let hh: u16 = s[0..2].parse().ok()?;
    let mm: u16 = s[3..5].parse().ok()?;
    if hh == 24 && mm == 0 {
        return Some(MINUTES_PER_DAY);
    }
    if hh < 24 && mm < 60 {
        return Some(hh * 60 + mm);
    }
    None
}

impl fmt::Display for TimeWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02}:{:02}-{:02}:{:02}",
            self.start_minute / 60,
            self.start_minute % 60,
            self.end_minute / 60,
            self.end_minute % 60
        )
    }
}

/// Per-GPU mining schedule consisting of `/`-separated daily [`TimeWindow`]s.
///
/// An empty window list means 24/7 active.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpuSchedule {
    windows: Vec<TimeWindow>,
}

impl GpuSchedule {
    /// Unconstrained 24/7 schedule.
    pub const fn always_active() -> Self {
        Self {
            windows: Vec::new(),
        }
    }

    /// Parses a `/`-separated list of `HH:MM-HH:MM` windows. Empty input yields 24/7 active.
    pub fn parse(input: &str) -> Result<Self, ScheduleError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(Self::always_active());
        }

        let mut windows = Vec::new();
        for segment in trimmed.split('/') {
            let seg = segment.trim();
            if seg.is_empty() {
                return Err(ScheduleError::EmptyWindowSegment {
                    input: input.to_string(),
                });
            }
            windows.push(TimeWindow::parse(seg)?);
        }
        Ok(Self { windows })
    }

    /// Returns the parsed windows (empty means 24/7).
    pub fn windows(&self) -> &[TimeWindow] {
        &self.windows
    }

    /// Returns `true` when no schedule restriction is configured (24/7).
    pub fn is_always_active(&self) -> bool {
        self.windows.is_empty()
    }

    /// Evaluates whether the GPU is scheduled to mine at `unix_secs` under fixed offset `tz`.
    pub fn is_active_at(&self, unix_secs: i64, tz: TimezoneOffset) -> bool {
        if self.windows.is_empty() {
            return true;
        }
        let local_secs = unix_secs + i64::from(tz.as_secs());
        let sec_of_day = local_secs.rem_euclid(86_400) as u32;
        let minute_of_day = (sec_of_day / 60) as u16;
        self.windows
            .iter()
            .any(|w| w.contains_minute(minute_of_day))
    }
}

impl fmt::Display for GpuSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.windows.is_empty() {
            return f.write_str("00:00-24:00");
        }
        for (i, w) in self.windows.iter().enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            write!(f, "{w}")?;
        }
        Ok(())
    }
}

impl FromStr for GpuSchedule {
    type Err = ScheduleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for GpuSchedule {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for GpuSchedule {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timezone_offset_parsing() {
        assert_eq!(TimezoneOffset::parse("0").unwrap().as_secs(), 0);
        assert_eq!(TimezoneOffset::parse("UTC").unwrap().as_secs(), 0);
        assert_eq!(TimezoneOffset::parse("+02:00").unwrap().as_secs(), 7200);
        assert_eq!(TimezoneOffset::parse("-07:30").unwrap().as_secs(), -27000);
        assert_eq!(TimezoneOffset::parse("+14:00").unwrap().as_secs(), 50400);
        assert_eq!(TimezoneOffset::parse("-14:00").unwrap().as_secs(), -50400);

        for bad in [
            "America/New_York",
            "Europe/Berlin",
            "+14:01",
            "-14:30",
            "+15:00",
            "+02:60",
            "02:00",
            "UTC+2",
        ] {
            assert!(
                TimezoneOffset::parse(bad).is_err(),
                "expected error for timezone {bad:?}"
            );
        }
    }

    #[test]
    fn schedule_windows_and_midnight_wrap() {
        let always = GpuSchedule::parse("").unwrap();
        assert!(always.is_always_active());
        assert!(always.is_active_at(0, TimezoneOffset::UTC));

        let full_day = GpuSchedule::parse("00:00-24:00").unwrap();
        assert!(full_day.is_active_at(0, TimezoneOffset::UTC));
        assert!(full_day.is_active_at(86_399, TimezoneOffset::UTC));

        // Midnight wrap: 22:00-06:00 UTC.
        let night = GpuSchedule::parse("22:00-06:00").unwrap();
        assert!(night.is_active_at(22 * 3600, TimezoneOffset::UTC));
        assert!(night.is_active_at(23 * 3600 + 30 * 60, TimezoneOffset::UTC));
        assert!(night.is_active_at(0, TimezoneOffset::UTC));
        assert!(night.is_active_at(5 * 3600 + 59 * 60, TimezoneOffset::UTC));
        assert!(!night.is_active_at(6 * 3600, TimezoneOffset::UTC));
        assert!(!night.is_active_at(12 * 3600, TimezoneOffset::UTC));
        assert!(!night.is_active_at(21 * 3600 + 59 * 60, TimezoneOffset::UTC));

        // Multi-window with timezone offset +02:00: 20:00 UTC == 22:00 local.
        let multi = GpuSchedule::parse("00:00-06:00/22:00-24:00").unwrap();
        let tz = TimezoneOffset::parse("+02:00").unwrap();
        assert!(multi.is_active_at(20 * 3600, tz));
        assert!(!multi.is_active_at(19 * 3600, tz));
    }

    #[test]
    fn schedule_rejects_invalid_windows() {
        for bad in [
            "12:00-12:00",
            "00:00-00:00",
            "25:00-26:00",
            "24:01-24:00",
            "00:60-01:00",
            "00:00-06:00/",
            "/00:00-06:00",
            "not-a-window",
        ] {
            assert!(
                GpuSchedule::parse(bad).is_err(),
                "expected error for schedule {bad:?}"
            );
        }
    }
}
