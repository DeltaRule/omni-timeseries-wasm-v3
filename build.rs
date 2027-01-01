//! Build-time generator for raw WASM node manifests.

use std::env;
use std::fs;
use std::path::Path;

struct RawPort {
    name: String,
    port_type: String,
    optional: bool,
}
struct RawParam {
    name: String,
    param_type: String,
    required: bool,
    default: String, // "__none__", "__null__", "time", "value", or JSON literal string
    description: String,
}
struct RawNode {
    name: String,
    description: String,
    inputs: Vec<RawPort>,
    outputs: Vec<RawPort>,
    params: Vec<RawParam>,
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

#[allow(
    clippy::too_many_lines,
    reason = "declarative parser keeps the full node extraction flow cohesive"
)]
fn parse_nodes(source: &str) -> Vec<RawNode> {
    let mut nodes = Vec::new();
    let mut search_from = 0;
    while let Some(relative) = source[search_from..].find("#[wasm_bindgen") {
        let attr_start = search_from + relative;
        let line_start = source[..attr_start]
            .rfind('\n')
            .map_or(0, |index| index + 1);
        let prefix = source[line_start..attr_start].trim();
        if !prefix.is_empty() {
            search_from = attr_start + "#[wasm_bindgen".len();
            continue;
        }
        let bracket = attr_start + '#'.len_utf8();
        let Some((attr_body, attr_end)) = take_balanced_from(source, bracket, '[', ']') else {
            search_from = attr_start + "#[wasm_bindgen".len();
            continue;
        };
        let inner = attr_body.trim();
        let is_wasm_bindgen = inner == "wasm_bindgen"
            || inner.starts_with("wasm_bindgen(")
            || inner.starts_with("wasm_bindgen ")
            || inner.starts_with("wasm_bindgen\t");
        if !is_wasm_bindgen {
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
        let description_base = doc_summary(source, line_start);
        let mut inputs: Vec<RawPort> = Vec::new();
        let mut params: Vec<RawParam> = Vec::new();
        for param in split_top_level(&params_text) {
            let (pname, rust_type, optional) = parse_param_parts(&param, &name);
            let is_array = is_array_rust_type(&rust_type);
            if is_array {
                let port_type = port_type_or_json(&rust_type);
                let default = if pname == "timestamps_ms" {
                    "time"
                } else {
                    "value"
                };
                params.push(RawParam {
                    name: format!("{pname}Column"),
                    param_type: "String".to_owned(),
                    required: !optional,
                    default: default.to_owned(),
                    description: format!(
                        "Column selector for Rust array parameter `{pname}: {rust_type}`"
                    ),
                });
                inputs.push(RawPort {
                    name: pname,
                    port_type,
                    optional,
                    //description
                });
            } else {
                let description = format!("Rust parameter `{pname}: {rust_type}`");
                params.push(RawParam {
                    name: pname,
                    param_type: scalar_param_type(&rust_type).to_owned(),
                    required: !optional,
                    default: "__none__".to_owned(),
                    description,
                });
            }
        }
        let outputs = match map_return(&return_text) {
            Some(port_type) => vec![RawPort {
                name: "output".to_owned(),
                port_type,
                optional: false,
            }],
            None => Vec::new(),
        };
        let sig = format!(
            "{name}({}){}",
            split_top_level(&params_text)
                .into_iter()
                .map(|p| {
                    let (pn, rt, _) = parse_param_parts(&p, &name);
                    format!("{pn}: {rt}")
                })
                .collect::<Vec<_>>()
                .join(", "),
            if return_text.is_empty() {
                String::new()
            } else {
                format!(" -> {return_text}")
            }
        );
        let mut description = if description_base.is_empty() {
            format!("Raw WASM export `{name}` (signature generated from src/ffi.rs).")
        } else {
            description_base
        };
        if name != rust_name {
            description = format!("{description} (Rust: {rust_name})");
        }
        description = format!("{description}\n\nSignature: {sig}");
        nodes.push(RawNode {
            name,
            description,
            inputs,
            outputs,
            params,
        });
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
    let rest = attr_inner.strip_prefix("wasm_bindgen")?.trim();
    let rest = rest.strip_prefix('(')?;
    let rest = rest.strip_suffix(')')?;
    for part in split_top_level(rest) {
        let part = part.trim();
        let Some((k, v)) = part.split_once('=') else {
            continue;
        };
        if k.trim() != "js_name" {
            continue;
        }
        let v = v.trim();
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
            let mut balance = bracket_balance(trimmed);
            while balance > 0 {
                let Some(next) = lines.next() else { break };
                balance += bracket_balance(next.trim());
            }
            continue;
        }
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

fn parse_param_parts(param: &str, export: &str) -> (String, String, bool) {
    let (name, ty) = param
        .split_once(':')
        .unwrap_or_else(|| panic!("parameter {param:?} of {export} has no type"));
    let name = name.trim().trim_start_matches("mut ").trim().to_owned();
    let ty = ty.trim().to_owned();
    let (ty, optional) = match ty
        .strip_prefix("Option<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        Some(inner) => (inner.trim().to_owned(), true),
        None => (ty, false),
    };
    (name, ty, optional)
}

fn is_array_rust_type(rust_type: &str) -> bool {
    matches!(
        compact(rust_type).as_str(),
        "&[i64]"
            | "Vec<i64>"
            | "&[f64]"
            | "Vec<f64>"
            | "&[u32]"
            | "Vec<u32>"
            | "&[bool]"
            | "Vec<bool>"
    )
}

fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn port_type_or_json(rust_type: &str) -> String {
    match compact(rust_type).as_str() {
        "&[i64]" | "Vec<i64>" | "&[f64]" | "Vec<f64]" => "TimeSeriesSet".to_owned(),
        "&[u32]" | "Vec<u32>" | "&[bool]" | "Vec<bool]" => "Table".to_owned(),
        "&str" | "String" => "String".to_owned(),
        "bool" => "Boolean".to_owned(),
        "i32" | "i64" | "u32" | "u64" | "usize" | "f64" => "Number".to_owned(),
        "JsValue" => "JSON".to_owned(),
        _ => "JSON".to_owned(), // unsupported/unknown => JSON (no panic)
    }
}

fn scalar_param_type(rust_type: &str) -> &'static str {
    match compact(rust_type).as_str() {
        "i32" | "i64" | "u32" | "u64" | "usize" => "Integer",
        "f64" => "Number",
        "bool" => "Boolean",
        "&str" | "String" => "String",
        "JsValue" => "JSON",
        _ => "JSON",
    }
}

fn map_return(return_text: &str) -> Option<String> {
    if return_text.is_empty() {
        return None;
    }
    let inner = if let Some(rest) = return_text.strip_prefix("Result<") {
        let rest = rest.strip_suffix('>').unwrap_or(rest);
        let parts = split_top_level(rest);
        parts.first().cloned().unwrap_or_else(|| "()".to_owned())
    } else {
        return_text.to_owned()
    };
    if inner.trim() == "()" {
        return None;
    }
    Some(port_type_or_json(inner.trim()))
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
        output.push_str("        params: &[\n");
        for p in &node.params {
            output.push_str(&format!(
                "            RawParamSpec {{ name: {:?}, param_type: {:?}, required: {}, default: {:?}, description: {:?} }},\n",
                p.name, p.param_type, p.required, p.default, p.description
            ));
        }
        output.push_str("        ],\n");
        output.push_str("    },\n");
    }
    output.push_str("];\n");
    output
}
