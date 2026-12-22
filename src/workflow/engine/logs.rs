//! Per-node log ring buffers.
//!
//! Each node keeps at most [`MAX_LOG_LINES`] lines **or** [`MAX_LOG_BYTES`]
//! of encoded tail, whichever binds first: the oldest lines are evicted
//! until both caps hold. A line is encoded as
//! `timestamp level message` plus separators, so the byte cap measures
//! what a diagnostics panel would actually display. The newest line is
//! always retained: an over-long message is truncated on a UTF-8
//! boundary instead of being dropped. Evictions are counted so a UI can
//! say the log is a tail rather than pretend it is complete.

use std::collections::VecDeque;

/// Maximum retained lines per node.
pub(crate) const MAX_LOG_LINES: usize = 200;
/// Maximum retained encoded tail per node, in bytes (32 KiB).
pub(crate) const MAX_LOG_BYTES: usize = 32 * 1024;

/// Severity of one log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum LogLevel {
    /// Internal detail useful when debugging the engine itself.
    Debug,
    /// Normal lifecycle information.
    Info,
    /// Something the user should look at, but the run continued.
    Warn,
    /// A failure.
    Error,
}

impl LogLevel {
    /// Every level, least severe first.
    pub(crate) const ALL: [Self; 4] = [Self::Debug, Self::Info, Self::Warn, Self::Error];

    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }

    /// Parse a canonical wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|level| level.name() == name)
    }
}

/// One retained log line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LogLine {
    /// UTC epoch milliseconds.
    pub(crate) timestamp_ms: i64,
    /// Severity.
    pub(crate) level: LogLevel,
    /// Human-readable text.
    pub(crate) message: String,
}

impl LogLine {
    /// Bytes this line contributes to the tail cap.
    pub(crate) fn encoded_len(&self) -> usize {
        let timestamp = self.timestamp_ms.to_string();
        self.level.name().len() + 1 + timestamp.len() + 1 + self.message.len()
    }
}

fn truncate_message(message: &str, max_bytes: usize) -> String {
    if message.len() <= max_bytes {
        return message.to_owned();
    }
    if max_bytes <= 3 {
        let mut end = max_bytes.min(message.len());
        while end > 0 && !message.is_char_boundary(end) {
            end -= 1;
        }
        return message[..end].to_owned();
    }
    let keep = max_bytes - 3;
    let mut end = keep.min(message.len());
    while end > 0 && !message.is_char_boundary(end) {
        end -= 1;
    }
    let mut truncated = message[..end].to_owned();
    truncated.push_str("...");
    truncated
}

/// Ring buffer of one node's recent log lines.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NodeLogs {
    lines: VecDeque<LogLine>,
    bytes: usize,
    dropped: u64,
}

impl NodeLogs {
    /// Empty buffer.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Append one line, evicting the oldest until both caps hold.
    pub(crate) fn push(&mut self, timestamp_ms: i64, level: LogLevel, message: &str) {
        let envelope = level.name().len() + 1 + timestamp_ms.to_string().len() + 1;
        let allowed = MAX_LOG_BYTES.saturating_sub(envelope).max(1);
        let message = truncate_message(message, allowed);
        let line = LogLine {
            timestamp_ms,
            level,
            message,
        };
        let size = line.encoded_len();
        while !self.lines.is_empty()
            && (self.lines.len() >= MAX_LOG_LINES || self.bytes + size > MAX_LOG_BYTES)
        {
            if let Some(evicted) = self.lines.pop_front() {
                self.bytes = self.bytes.saturating_sub(evicted.encoded_len());
                self.dropped = self.dropped.saturating_add(1);
            }
        }
        self.bytes = self.bytes.saturating_add(size);
        self.lines.push_back(line);
    }

    /// Retained lines, oldest first.
    pub(crate) const fn lines(&self) -> &VecDeque<LogLine> {
        &self.lines
    }

    /// Number of retained lines.
    #[allow(
        clippy::missing_const_for_fn,
        reason = "VecDeque::len is not a const fn on this toolchain"
    )]
    pub(crate) fn len(&self) -> usize {
        self.lines.len()
    }

    /// Encoded bytes retained.
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Lines evicted over the buffer's lifetime.
    pub(crate) const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Render the tail as plain text (`level timestamp message`),
    /// oldest first, for a diagnostics panel or a test snapshot.
    pub(crate) fn tail_text(&self) -> String {
        let mut text = String::new();
        for line in &self.lines {
            text.push_str(line.level.name());
            text.push(' ');
            text.push_str(&line.timestamp_ms.to_string());
            text.push(' ');
            text.push_str(&line.message);
            text.push('\n');
        }
        text
    }
}
