//! Versioned outputs, the cache-key formula, and the session cache.
//!
//! An `outputVersionId` is monotonic per node/port/session (`v42`).
//! Cache keys are
//!
//! ```text
//! sha256(`${engineVersion}:${node.type}@${node.typeVersion}:${canonicalJson(params)}:${inputPorts.map(p => p.upstreamNodeId + ':' + p.upstreamPortId + ':' + p.upstreamOutputVersionId).sort().join(',')}`)
//! ```
//!
//! The cache is session-only and in memory: a reload constructs a new
//! [`SessionCache`] and a new [`VersionStore`], so no output survives a
//! reload.

use std::collections::BTreeMap;
use std::fmt;

use crate::workflow::json::{to_json_string, JsonValue};

use super::error::{EngineError, EngineErrorCode};
use super::sha256::sha256_hex;

/// Monotonic output version, rendered `v<n>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct OutputVersion(u64);

impl OutputVersion {
    /// Wrap an explicit version number (used for test fixtures).
    pub(crate) const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Raw version number.
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for OutputVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// One upstream output consumed by a node, in cache-key form.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct InputPortRef {
    /// Upstream node id.
    pub(crate) upstream_node_id: String,
    /// Upstream output port.
    pub(crate) upstream_port_id: String,
    /// Version of that upstream output.
    pub(crate) upstream_output_version_id: OutputVersion,
}

impl InputPortRef {
    /// Construct.
    pub(crate) fn new(
        upstream_node_id: impl Into<String>,
        upstream_port_id: impl Into<String>,
        upstream_output_version_id: OutputVersion,
    ) -> Self {
        Self {
            upstream_node_id: upstream_node_id.into(),
            upstream_port_id: upstream_port_id.into(),
            upstream_output_version_id,
        }
    }

    /// `node:port:vN`, the exact fragment used in the cache material.
    pub(crate) fn canonical(&self) -> String {
        format!(
            "{}:{}:{}",
            self.upstream_node_id, self.upstream_port_id, self.upstream_output_version_id
        )
    }
}

/// Session-scoped monotonic version counters, one per node/port.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct VersionStore {
    counters: BTreeMap<(String, String), u64>,
}

impl VersionStore {
    /// Fresh store (a reload).
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Bump and return the next version for `node:port`.
    pub(crate) fn next(&mut self, node_id: &str, port_id: &str) -> OutputVersion {
        let counter = self
            .counters
            .entry((node_id.to_owned(), port_id.to_owned()))
            .or_insert(0);
        *counter = counter.saturating_add(1);
        OutputVersion(*counter)
    }

    /// Current version without bumping.
    pub(crate) fn peek(&self, node_id: &str, port_id: &str) -> Option<OutputVersion> {
        self.counters
            .get(&(node_id.to_owned(), port_id.to_owned()))
            .copied()
            .map(OutputVersion)
    }

    /// Adopt an externally produced version for `node:port` when it is
    /// ahead of the counter, returning the effective version. The
    /// counter never moves backwards, so later versions stay
    /// monotonic.
    pub(crate) fn observe(
        &mut self,
        node_id: &str,
        port_id: &str,
        version: OutputVersion,
    ) -> OutputVersion {
        let counter = self
            .counters
            .entry((node_id.to_owned(), port_id.to_owned()))
            .or_insert(0);
        if version.get() > *counter {
            *counter = version.get();
        }
        OutputVersion(*counter)
    }

    /// Number of tracked node/port pairs.
    pub(crate) fn len(&self) -> usize {
        self.counters.len()
    }
}

/// Compute the versioned cache key for one node invocation.
pub(crate) fn cache_key(
    engine_version: &str,
    node_type: &str,
    type_version: u32,
    params: &BTreeMap<String, JsonValue>,
    input_ports: &[InputPortRef],
) -> Result<String, EngineError> {
    let canonical_params = to_json_string(&JsonValue::Object(params.clone())).map_err(|error| {
        EngineError::new(
            EngineErrorCode::CacheInvalid,
            format!("params are not canonical JSON: {error}"),
        )
    })?;
    let mut ports: Vec<String> = input_ports.iter().map(InputPortRef::canonical).collect();
    ports.sort();
    let material = format!(
        "{engine_version}:{node_type}@{type_version}:{canonical_params}:{}",
        ports.join(",")
    );
    Ok(sha256_hex(material.as_bytes()))
}

/// One cached node output, keyed by its cache key.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CacheEntry {
    /// The key this entry was produced for (rechecked on lookup).
    pub(crate) cache_key: String,
    /// Node that produced the output.
    pub(crate) node_id: String,
    /// Output values by port name.
    pub(crate) outputs: BTreeMap<String, JsonValue>,
    /// Output versions by port name, reused when the entry is adopted.
    pub(crate) output_versions: BTreeMap<String, OutputVersion>,
    /// Approximate retained size.
    pub(crate) size_bytes: usize,
}

impl CacheEntry {
    /// Build and validate an entry.
    pub(crate) fn new(
        cache_key: String,
        node_id: String,
        outputs: BTreeMap<String, JsonValue>,
        output_versions: BTreeMap<String, OutputVersion>,
    ) -> Result<Self, EngineError> {
        if cache_key.is_empty() {
            return Err(EngineError::new(
                EngineErrorCode::CacheInvalid,
                "cache key must not be empty",
            ));
        }
        if node_id.is_empty() {
            return Err(EngineError::new(
                EngineErrorCode::CacheInvalid,
                "cache entry needs a node id",
            ));
        }
        for port in output_versions.keys() {
            if !outputs.contains_key(port) {
                return Err(EngineError::new(
                    EngineErrorCode::CacheInvalid,
                    format!("cache entry has a version for missing output {port:?}"),
                ));
            }
        }
        let mut size_bytes = cache_key.len() + node_id.len();
        for (port, value) in &outputs {
            let value_len = to_json_string(value).map_or(0, |text| text.len());
            size_bytes = size_bytes
                .saturating_add(port.len())
                .saturating_add(value_len);
        }
        Ok(Self {
            cache_key,
            node_id,
            outputs,
            output_versions,
            size_bytes,
        })
    }
}

/// In-memory, session-only output cache.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct SessionCache {
    entries: BTreeMap<String, CacheEntry>,
    total_bytes: usize,
    hits: u64,
    misses: u64,
}

impl SessionCache {
    /// Empty cache (a reload).
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Look up a key, counting hits/misses. A stored entry whose own key
    /// disagrees with the map key is a [`EngineErrorCode::CacheInvalid`]
    /// error rather than a silent hit.
    pub(crate) fn lookup(&mut self, key: &str) -> Result<Option<&CacheEntry>, EngineError> {
        if self
            .entries
            .get(key)
            .is_some_and(|entry| entry.cache_key == key)
        {
            self.hits = self.hits.saturating_add(1);
            return Ok(self.entries.get(key));
        }
        if let Some(corrupt) = self.entries.remove(key) {
            // Removing the entry must also release its byte accounting,
            // or a corrupt entry leaks retained bytes forever.
            self.total_bytes = self.total_bytes.saturating_sub(corrupt.size_bytes);
            return Err(EngineError::new(
                EngineErrorCode::CacheInvalid,
                format!(
                    "cache entry stored under {key} declares key {}",
                    corrupt.cache_key
                ),
            ));
        }
        self.misses = self.misses.saturating_add(1);
        Ok(None)
    }

    /// Insert (or replace) an entry, returning the previous one.
    pub(crate) fn insert(&mut self, entry: CacheEntry) -> Option<CacheEntry> {
        let size = entry.size_bytes;
        let previous = self.entries.insert(entry.cache_key.clone(), entry);
        if let Some(old) = &previous {
            self.total_bytes = self.total_bytes.saturating_sub(old.size_bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(size);
        previous
    }

    /// Drop one key.
    pub(crate) fn invalidate(&mut self, key: &str) -> Option<CacheEntry> {
        let removed = self.entries.remove(key);
        if let Some(entry) = &removed {
            self.total_bytes = self.total_bytes.saturating_sub(entry.size_bytes);
        }
        removed
    }

    /// Drop every entry produced by one node.
    pub(crate) fn invalidate_node(&mut self, node_id: &str) {
        let keys: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.node_id == node_id)
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            self.invalidate(&key);
        }
    }

    /// Drop everything (reload).
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    /// Number of cached entries.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Test-only access to a stored entry, used to prove that a corrupted
    /// entry is reported instead of being served as a hit.
    #[cfg(test)]
    pub(crate) fn stored_entry_mut(&mut self, key: &str) -> Option<&mut CacheEntry> {
        self.entries.get_mut(key)
    }

    /// Approximate retained bytes.
    pub(crate) const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Successful lookups.
    pub(crate) const fn hits(&self) -> u64 {
        self.hits
    }

    /// Failed lookups.
    pub(crate) const fn misses(&self) -> u64 {
        self.misses
    }
}
