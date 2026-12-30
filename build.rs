//! Build-time generator for raw WASM node manifests.
//!
//! `src/ffi.rs` is the single source of truth for the exported
//! `#[wasm_bindgen]` surface. This script parses every exported
//! signature (parameter names/types, optionality, return type) and the
//! first line of its doc comment, then writes `$OUT_DIR/raw_nodes.rs`
//! as a `RAW_NODE_SPECS` table consumed by `src/workflow/registry.rs`.
//!
//! Nothing in the registry hand-maintains the raw node list: adding an
//! export in `src/ffi.rs` regenerates its node on the next build, and
//! `cargo:rerun-if-changed=src/ffi.rs` keeps it fresh.
//!
//! Type mapping (deliberately total: an unknown Rust type is a build
//! error rather than a silent guess):
//!
//! | Rust type                                   | Port type      |
//! |---------------------------------------------|----------------|
//! | `&[i64]`, `Vec<i64>`, `&[f64]`, `Vec<f64>`   | `TimeSeriesSet`|
//! | `&[u32]`, `Vec<u32>`, `&[bool]`, `Vec<bool>` | `Table`        |
//! | `&str`, `String`                            | `String`       |
//! | `bool`                                      | `Boolean`      |
//! | `i32`, `i64`, `u32`, `u64`, `usize`, `f64`   | `Number`       |
//! | `JsValue`                                   | `JSON`         |
//!
//! `Option<T>` becomes an optional port of `T`'s type, and
//! `Result<T, JsValue>` maps to `T`'s port (a unit return has no output
//! port).

use std::env;
use std::fs;
use std::path::Path;

struct RawPort {
    name: String,
    port_type: &'static str,
    optional: bool,
}

struct RawNode {
    name: String,
    description: String,
    inputs: Vec<RawPort>,
    outputs: Vec<RawPort>,
}

fn main() {
    println!("cargo:rerun-if-changed=src/ffi.rs");
    let source = fs::read_to_string("src/ffi.rs").expect("read src/ffi.rs");
    let nodes = parse_nodes(&source);
    let output = render(&nodes);
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR is set by cargo");
    fs::write(Path::new(&out_dir).join("raw_nodes.rs"), output)
        .expect("write generated raw_nodes.rs");
}

fn parse_nodes(source: &str) -> Vec<RawNode> {
    let mut nodes = Vec::new();
    let mut search_from = 0;
    while let Some(relative) = source[search_from..].find("#[wasm_bindgen") {
        let attr_start = search_from + relative;
        let line_start = source[..attr_start]
            .rfind('\n')
            .map_or(0, |index| index + 1);
        // Only accept an actual attribute at line start (possibly indented).
        let prefix = source[line_start..attr_start].trim();
        if !prefix.is_empty() {
            search_from = attr_start + "#[wasm_bindgen".len();
            continue;
        }
        // Parse the full attribute (may be multi-line / have args).
        let bracket = attr_start + '#'.len_utf8(); // points to '['
        let Some((attr_body, attr_end)) = take_balanced_from(source, bracket, '[', ']') else {
            search_from = attr_start + "#[wasm_bindgen".len();
            continue;
        };
        let inner = attr_body.trim();
        // Must be exactly `wasm_bindgen` or `wasm_bindgen(...)`.
        let is_wasm_bindgen = inner == "wasm_bindgen"
            || inner.starts_with("wasm_bindgen(")
            || inner.starts_with("wasm_bindgen ")
            || inner.starts_with("wasm_bindgen\t");
        if !is_wasm_bindgen {
            // e.g. wasm_bindgen_test, or a doc mention
            search_from = attr_end;
            continue;
        }
        let js_name = parse_js_name(inner);
        let Some(fn_offset) = source[attr_end..].find("pub fn ") else {
            search_from = attr_end;
            continue;
        };
        let fn_start = attr_end + fn_offset;
        let rest = &source[fn_start + "pub fn ".len()..];
        let Some(paren) = rest.find('(') else {
            search_from = fn_start;
            continue;
        };
        let rust_name = rest[..paren].trim().to_owned();
        let name = js_name.unwrap_or_else(|| rust_name.clone());
        let (params_text, after_params) = take_balanced(rest, paren, '(', ')');
        let return_text = parse_return(after_params);
        let description = doc_summary(source, line_start);
        let inputs = split_top_level(&params_text)
            .into_iter()
            .map(|param| parse_param(&param, &name))
            .collect();
        let outputs = match map_return(&return_text, &name) {
            Some(port_type) => vec![RawPort {
                name: "output".to_owned(),
                port_type,
                optional: false,
            }],
            None => Vec::new(),
        };
        // If js_name was used, keep the signature docs clear by noting the Rust name.
        let description = if name != rust_name && !description.is_empty() {
            format!("{description} (Rust: {rust_name})")
        } else if name != rust_name {
            format!("Raw WASM export `{name}` (Rust: {rust_name}).")
        } else {
            description
        };
        nodes.push(RawNode {
            name,
            description,
            inputs,
            outputs,
        });
        // Advance past this function's params to avoid re-matching nested attrs.
        search_from = fn_start + "pub fn ".len() + paren + params_text.len() + 1;
    }
    nodes
}

fn take_balanced_from(
    text: &str,
    open_index: usize,
    open: char,
    close: char,
) -> Option<(String, usize)> {
    let mut depth = 0_usize;
    let mut index = open_index;
    let mut content_start = open_index + open.len_utf8();
    while index < text.len() {
        let ch = text[index..].chars().next()?;
        if ch == open {
            depth += 1;
            if depth == 1 {
                content_start = index + ch.len_utf8();
            }
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some((text[content_start..index].to_owned(), index + ch.len_utf8()));
            }
        }
        index += ch.len_utf8();
    }
    None
}

fn parse_js_name(attr_inner: &str) -> Option<String> {
    // attr_inner is like `wasm_bindgen` or `wasm_bindgen(js_name = foo, ...)`
    let rest = attr_inner.strip_prefix("wasm_bindgen")?.trim();
    let rest = rest.strip_prefix('(')?;
    let rest = rest.strip_suffix(')')?;
    // Split top-level by comma and look for js_name = ...
    for part in split_top_level(rest) {
        let part = part.trim();
        let Some((k, v)) = part.split_once('=') else {
            continue;
        };
        if k.trim() != "js_name" {
            continue;
        }
        let v = v.trim();
        // quoted or bare identifier
        let v = v
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(v);
        if !v.is_empty() {
            return Some(v.to_owned());
        }
    }
    None
}

/// Collect the doc block immediately above the attribute, skipping
/// intervening (possibly multi-line) attribute lines, and return its
/// first paragraph joined into one line.
fn doc_summary(source: &str, attr_start: usize) -> String {
    let mut docs: Vec<&str> = Vec::new();
    let mut lines = source[..attr_start].lines().rev();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(doc) = trimmed.strip_prefix("///") {
            docs.push(doc.trim());
            continue;
        }
        if trimmed.starts_with("#[") || trimmed.starts_with("#![") {
            // Skip the rest of a multi-line attribute.
            let mut balance = bracket_balance(trimmed);
            while balance > 0 {
                let Some(next) = lines.next() else { break };
                balance += bracket_balance(next.trim());
            }
            continue;
        }
        // A multi-line attribute's closing line (`)]`) does not start
        // with `#[`. Collect until balanced; only treat the block as an
        // attribute if the earliest line really opened one.
        let mut balance = bracket_balance(trimmed);
        if balance < 0 {
            let mut block = vec![trimmed];
            while balance < 0 {
                let Some(next) = lines.next() else { break };
                block.push(next.trim());
                balance += bracket_balance(next.trim());
            }
            if block.last().is_some_and(|line| line.starts_with("#[")) {
                continue;
            }
        }
        break;
    }
    docs.reverse();
    let mut summary = String::new();
    for doc in docs {
        if doc.is_empty() {
            break;
        }
        if !summary.is_empty() {
            summary.push(' ');
        }
        summary.push_str(doc);
    }
    summary
}

/// Net `[` minus `]` count of one line, ignoring string and char
/// literals so punctuation inside an attribute argument cannot unbalance
/// the scan.
fn bracket_balance(line: &str) -> i32 {
    let bytes = line.as_bytes();
    let mut balance = 0_i32;
    let mut index = 0_usize;
    while index < bytes.len() {
        match bytes[index] {
            b'[' => balance += 1,
            b']' => balance -= 1,
            b'"' => {
                index += 1;
                while index < bytes.len() {
                    match bytes[index] {
                        b'\\' => index += 2,
                        b'"' => break,
                        _ => index += 1,
                    }
                }
            }
            b'\'' => {
                // A char literal is `'x'`, `'\x'` or `'\u{...}'`; anything
                // else (a lifetime such as `'static`) has no closing quote.
                if bytes.get(index + 1) == Some(&b'\\') {
                    index += 2;
                    while index < bytes.len() && bytes[index] != b'\'' {
                        index += 1;
                    }
                } else if bytes.get(index + 2) == Some(&b'\'') {
                    index += 2;
                }
            }
            _ => {}
        }
        index += 1;
    }
    balance
}

/// Starting at `open_index` (the opening delimiter inside `text`), return
/// the contents between the balanced pair and the text after the close.
fn take_balanced(text: &str, open_index: usize, open: char, close: char) -> (String, &str) {
    let bytes = text.as_bytes();
    let mut depth = 0_usize;
    let mut index = open_index;
    let mut content_start = open_index + open.len_utf8();
    while index < bytes.len() {
        let ch = text[index..].chars().next().expect("valid char boundary");
        if ch == open {
            depth += 1;
            if depth == 1 {
                content_start = index + ch.len_utf8();
            }
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return (
                    text[content_start..index].to_owned(),
                    &text[index + ch.len_utf8()..],
                );
            }
        }
        index += ch.len_utf8();
    }
    panic!("unbalanced {open}{close} in WASM export signature");
}

/// Return type text between `->` and the function body's `{`.
fn parse_return(after_params: &str) -> String {
    let trimmed = after_params.trim_start();
    let Some(rest) = trimmed.strip_prefix("->") else {
        return String::new();
    };
    let rest = rest.trim_start();
    let mut depth = 0_usize;
    for (index, ch) in rest.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            '{' if depth == 0 => return rest[..index].trim().to_owned(),
            _ => {}
        }
    }
    panic!("WASM export return type has no function body");
}

fn split_top_level(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0_usize;
    let mut start = 0_usize;
    for (index, ch) in text.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(text[start..index].trim().to_owned());
                start = index + 1;
            }
            _ => {}
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_owned());
    }
    parts
}

fn parse_param(param: &str, export: &str) -> RawPort {
    let (name, ty) = param
        .split_once(':')
        .unwrap_or_else(|| panic!("parameter {param:?} of {export} has no type"));
    let name = name.trim().trim_start_matches("mut ").trim().to_owned();
    let ty = ty.trim();
    let (ty, optional) = match ty
        .strip_prefix("Option<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        Some(inner) => (inner.trim(), true),
        None => (ty, false),
    };
    RawPort {
        name,
        port_type: port_type(ty, export),
        optional,
    }
}

fn map_return(return_text: &str, export: &str) -> Option<&'static str> {
    if return_text.is_empty() {
        return None;
    }
    let inner = if let Some(rest) = return_text.strip_prefix("Result<") {
        let rest = rest.strip_suffix('>').unwrap_or(rest);
        let parts = split_top_level(rest);
        parts
            .first()
            .map_or_else(|| panic!("empty Result in {export}"), String::as_str)
            .to_owned()
    } else {
        return_text.to_owned()
    };
    if inner.trim() == "()" {
        None
    } else {
        Some(port_type(inner.trim(), export))
    }
}

fn port_type(rust_type: &str, export: &str) -> &'static str {
    match rust_type.trim() {
        "&[i64]" | "Vec<i64>" | "&[f64]" | "Vec<f64>" => "TimeSeriesSet",
        "&[u32]" | "Vec<u32>" | "&[bool]" | "Vec<bool>" => "Table",
        "&str" | "String" => "String",
        "bool" => "Boolean",
        "i32" | "i64" | "u32" | "u64" | "usize" | "f64" => "Number",
        "JsValue" => "JSON",
        other => panic!(
            "unmapped Rust type {other:?} in WASM export {export}: extend the port-type \
             mapping in build.rs (do not guess)"
        ),
    }
}

fn render(nodes: &[RawNode]) -> String {
    let mut output = String::from(
        "// @generated by build.rs from src/ffi.rs -- do not edit by hand.\n\
         // Every #[wasm_bindgen] export becomes one raw node spec.\n",
    );
    output.push_str("pub(crate) static RAW_NODE_SPECS: &[RawNodeSpec] = &[\n");
    for node in nodes {
        output.push_str("    RawNodeSpec {\n");
        output.push_str(&format!("        name: {:?},\n", node.name));
        output.push_str(&format!("        description: {:?},\n", node.description));
        output.push_str("        inputs: &[\n");
        for port in &node.inputs {
            output.push_str(&format!(
                "            RawPortSpec {{ name: {:?}, port_type: {:?}, optional: {} }},\n",
                port.name, port.port_type, port.optional
            ));
        }
        output.push_str("        ],\n");
        output.push_str("        outputs: &[\n");
        for port in &node.outputs {
            output.push_str(&format!(
                "            RawPortSpec {{ name: {:?}, port_type: {:?}, optional: {} }},\n",
                port.name, port.port_type, port.optional
            ));
        }
        output.push_str("        ],\n");
        output.push_str("    },\n");
    }
    output.push_str("];\n");
    output
}
