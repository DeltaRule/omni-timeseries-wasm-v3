//! Build stub for the shared foundation's generated raw-node table.
//!
//! The main crate generates `raw_nodes.rs` from `src/ffi.rs` (the WASM
//! export surface). This standalone facade only consumes the workflow
//! foundation, not the analytics exports, so the raw-node table is empty.

use std::env;
use std::fs;
use std::path::Path;

fn main() {
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR is set by cargo");
    fs::write(
        Path::new(&out_dir).join("raw_nodes.rs"),
        "pub(crate) static RAW_NODE_SPECS: &[RawNodeSpec] = &[];\n",
    )
    .expect("write generated raw_nodes.rs");
}
