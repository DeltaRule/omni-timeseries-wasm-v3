//! `time-series-wasm-v3`: time series analyser in Rust/WebAssembly.
//!
//! Minimal scaffold: this exposes only a version string so the
//! `wasm-pack` pipeline (and the multi-stage `Dockerfile`) can be built and
//! size-checked end-to-end before the actual time-series API lands in
//! follow-up tickets. Replace/extend this surface there; keep exports small
//! and typed, keep fallible operations returning `Result` at the boundary,
//! and keep native unit tests working through the `rlib` crate type.

use wasm_bindgen::prelude::*;

/// Return the crate version (`CARGO_PKG_VERSION`).
///
/// Placeholder exported API used to prove the WebAssembly build pipeline;
/// the time-series functions will be added alongside it.
#[wasm_bindgen]
pub fn crate_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_version_matches_package_version() {
        assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
        assert!(!crate_version().is_empty());
    }
}

#[cfg(test)]
mod wasm_tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;

    #[wasm_bindgen_test]
    fn crate_version_is_exposed_to_wasm() {
        assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
    }
}
