//! Deterministic identifiers and seeds.
//!
//! Workflow files are diffed and re-generated, so ids must not depend
//! on randomness, hash-map iteration order, or the process. This
//! module defines:
//!
//! * a content-derived id: `stable_id(prefix, parts)` hashes the
//!   length-prefixed UTF-8 parts with FNV-1a 64 and renders
//!   `"{prefix}_{hash:016x}"` (lowercase hex);
//! * the id syntax shared by node and edge ids: 1-128 ASCII bytes of
//!   `[A-Za-z0-9_.:-]`;
//! * port names: 1-256 ASCII bytes of `[A-Za-z0-9_.:%-]` (colon and percent allowed for
//!   deterministic dynamic port IDs such as `out:col:*` / `out:series:*`);
//! * a [`Seed`] newtype (default 0) with `derive` for child seeds, so a
//!   workflow's randomness is a pure function of its recorded seed and
//!   a label path.
//!
//! Timestamps are `i64` UTC epoch milliseconds, matching the crate's
//! data contract; the JSON schema stores them as JSON integers.

use std::fmt;

use super::error::WorkflowError;

/// Longest accepted node/edge id.
pub(crate) const MAX_ID_BYTES: usize = 128;
/// Longest accepted port name.
pub(crate) const MAX_PORT_NAME_BYTES: usize = 256;
/// Default workflow seed: explicit zero, never a hidden entropy source.
pub(crate) const DEFAULT_SEED: u64 = 0;
/// FNV-1a 64-bit offset basis.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a64(parts: &[&str]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for part in parts {
        let length = u64::try_from(part.len()).unwrap_or(u64::MAX);
        for byte in length.to_le_bytes().iter().chain(part.as_bytes()) {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

/// Deterministic content-derived id, e.g. `node_0f3a...`.
///
/// The parts are length-prefixed, so `["ab", "c"]` and `["a", "bc"]`
/// hash differently (no delimiter injection).
pub(crate) fn stable_id(prefix: &str, parts: &[&str]) -> String {
    format!("{prefix}_{:016x}", fnv1a64(parts))
}

fn validate_chars(id: &str, allowed_extra: &[u8]) -> Result<(), &'static str> {
    if id.is_empty() {
        return Err("must not be empty");
    }
    for byte in id.bytes() {
        let ok = byte.is_ascii_alphanumeric()
            || matches!(byte, b'_' | b'-' | b'.')
            || allowed_extra.contains(&byte);
        if !ok {
            return Err("contains a byte outside the allowed ASCII set");
        }
    }
    Ok(())
}

/// Validate a node or edge id.
pub(crate) fn validate_id(id: &str) -> Result<(), WorkflowError> {
    if id.len() > MAX_ID_BYTES {
        return Err(WorkflowError::InvalidId {
            id: id.to_owned(),
            reason: "longer than 128 bytes",
        });
    }
    validate_chars(id, b":").map_err(|reason| WorkflowError::InvalidId {
        id: id.to_owned(),
        reason,
    })
}

/// Validate a port name.
pub(crate) fn validate_port_name(name: &str) -> Result<(), WorkflowError> {
    if name.len() > MAX_PORT_NAME_BYTES {
        return Err(WorkflowError::InvalidPortName {
            name: name.to_owned(),
        });
    }
    validate_chars(name, b":%").map_err(|_| WorkflowError::InvalidPortName {
        name: name.to_owned(),
    })
}

/// Validated workflow node id.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeId(String);

impl NodeId {
    /// Validate and wrap a node id.
    pub(crate) fn new(id: impl Into<String>) -> Result<Self, WorkflowError> {
        let id = id.into();
        validate_id(&id)?;
        Ok(Self(id))
    }

    /// Generate a deterministic content-derived node id.
    pub(crate) fn generate(prefix: &str, parts: &[&str]) -> Result<Self, WorkflowError> {
        Self::new(stable_id(prefix, parts))
    }

    /// Borrow the id text.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated workflow edge id.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EdgeId(String);

impl EdgeId {
    /// Validate and wrap an edge id.
    pub(crate) fn new(id: impl Into<String>) -> Result<Self, WorkflowError> {
        let id = id.into();
        validate_id(&id)?;
        Ok(Self(id))
    }

    /// Generate a deterministic content-derived edge id.
    pub(crate) fn generate(prefix: &str, parts: &[&str]) -> Result<Self, WorkflowError> {
        Self::new(stable_id(prefix, parts))
    }

    /// Borrow the id text.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EdgeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A workflow seed.
///
/// The seed is recorded in the workflow JSON and threaded through every
/// stochastic node; nothing reads ambient entropy. `derive` produces a
/// child seed from a label path, so the same workflow always produces
/// the same sequence regardless of execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Seed(u64);

impl Seed {
    /// Wrap an explicit seed value.
    pub(crate) const fn new(value: u64) -> Self {
        Self(value)
    }

    /// The default workflow seed, 0 (explicit, not random).
    pub(crate) const fn default_seed() -> Self {
        Self(DEFAULT_SEED)
    }

    /// The raw value recorded in the schema.
    pub(crate) const fn get(self) -> u64 {
        self.0
    }

    /// Derive a child seed from this one and a label path.
    pub(crate) fn derive(self, parts: &[&str]) -> Self {
        let mut hash = fnv1a64(parts) ^ self.0;
        hash = hash.wrapping_mul(FNV_PRIME);
        Self(hash)
    }
}

impl Default for Seed {
    fn default() -> Self {
        Self::default_seed()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        stable_id, validate_id, validate_port_name, EdgeId, NodeId, Seed, MAX_ID_BYTES,
        MAX_PORT_NAME_BYTES,
    };
    use crate::workflow::error::WorkflowError;

    #[test]
    fn stable_ids_are_deterministic_and_length_prefixed() {
        assert_eq!(
            stable_id("node", &["a", "b"]),
            stable_id("node", &["a", "b"])
        );
        assert_ne!(
            stable_id("node", &["ab", "c"]),
            stable_id("node", &["a", "bc"]),
            "length prefixes prevent delimiter injection"
        );
        let id = stable_id("node", &["a"]);
        assert!(id.starts_with("node_"));
        assert_eq!(id.len(), "node_".len() + 16);
        assert!(id["node_".len()..]
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()));
    }

    #[test]
    fn ids_validate_syntax_and_length() {
        for ok in ["n0", "node_0123abcd", "a.b-c:d", "_"] {
            validate_id(ok).unwrap_or_else(|error| panic!("{ok:?} should be valid: {error}"));
        }
        for bad in ["", "with space", "slash/", "é"] {
            assert!(matches!(
                validate_id(bad),
                Err(WorkflowError::InvalidId { .. })
            ));
        }
        let long = "a".repeat(MAX_ID_BYTES + 1);
        assert!(matches!(
            validate_id(&long),
            Err(WorkflowError::InvalidId { .. })
        ));
        validate_id(&"a".repeat(MAX_ID_BYTES)).expect("at the cap");
    }

    #[test]
    fn port_names_allow_dynamic_ids_and_enforce_limits() {
        for ok in [
            "series",
            "forecast",
            "a.b-c_1",
            "out:col:temp",
            "out:series:region%3DUS",
        ] {
            validate_port_name(ok).expect("valid");
        }
        for bad in [
            "",
            "with space",
            "bad/port",
            &"a".repeat(MAX_PORT_NAME_BYTES + 1),
        ] {
            assert!(matches!(
                validate_port_name(bad),
                Err(WorkflowError::InvalidPortName { .. })
            ));
        }
        validate_port_name(&"a".repeat(MAX_PORT_NAME_BYTES)).expect("at the cap");
    }

    #[test]
    fn node_and_edge_ids_are_validated_newtypes() {
        let node = NodeId::new("node_1").expect("valid");
        assert_eq!(node.as_str(), "node_1");
        assert_eq!(node.to_string(), "node_1");
        assert!(NodeId::new("bad id").is_err());
        let edge = EdgeId::generate("edge", &["from", "to"]).expect("valid");
        assert!(edge.as_str().starts_with("edge_"));
        assert!(EdgeId::new("").is_err());
    }

    #[test]
    fn seed_derivation_is_deterministic_and_order_sensitive() {
        let base = Seed::new(42);
        assert_eq!(base.derive(&["a", "b"]), base.derive(&["a", "b"]));
        assert_ne!(base.derive(&["a", "b"]), base.derive(&["b", "a"]));
        assert_ne!(base.derive(&["a"]), Seed::new(42).derive(&["b"]));
        assert_eq!(Seed::default().get(), 0);
        assert_eq!(Seed::new(7).get(), 7);
    }
}
