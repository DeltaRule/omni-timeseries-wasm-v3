// Raw WASM export nodes generated from the Rust boundary at build time.
//
// `src/ffi.rs` is the single source of truth: this parser mirrors build.rs
// (parameter names/types/optionality, return type, first doc paragraph) and
// turns every `#[wasm_bindgen]` export into one palette node. The Rust text
// is imported with Vite's `?raw`, so a new export appears automatically and
// can never drift from its signature.
//
// Type mapping (identical to build.rs):
//   &[i64] | Vec<i64> | &[f64] | Vec<f64>  -> TimeSeriesSet
//   &[u32] | Vec<u32> | &[bool] | Vec<bool> -> Table
//   &str | String                          -> String
//   bool                                   -> Boolean
//   i32 | i64 | u32 | u64 | usize | f64      -> Number
//   JsValue                                -> JSON

import ffiSource from "../../../../src/ffi.rs?raw";
import type {
  NodeManifest,
  ParamSpec,
  PortSpec,
  PortType,
  RawPortSpec,
} from "./types";

export interface ParsedFfiPort {
  name: string;
  rustType: string;
  optional: boolean;
}

export interface ParsedFfiNode {
  name: string;
  description: string;
  inputs: ParsedFfiPort[];
  returnType: string | null;
}

/** Normalise a Rust type for comparison (all whitespace is insignificant). */
function compactType(rustType: string): string {
  return rustType.replace(/\s+/g, "");
}

/** Map a concrete Rust type to the shared port type, or null if unknown. */
export function mapPortType(rustType: string): PortType | null {
  switch (compactType(rustType)) {
    case "&[i64]":
    case "Vec<i64>":
    case "&[f64]":
    case "Vec<f64>":
      return "TimeSeriesSet";
    case "&[u32]":
    case "Vec<u32>":
    case "&[bool]":
    case "Vec<bool>":
      return "Table";
    case "&str":
    case "String":
      return "String";
    case "bool":
      return "Boolean";
    case "i32":
    case "i64":
    case "u32":
    case "u64":
    case "usize":
    case "f64":
      return "Number";
    case "JsValue":
      return "JSON";
    default:
      return null;
  }
}

/** Split `Option<T>` into its inner type; other types pass through. */
export function stripOption(rustType: string): {
  inner: string;
  optional: boolean;
} {
  const trimmed = rustType.trim();
  if (trimmed.startsWith("Option<") && trimmed.endsWith(">")) {
    return { inner: trimmed.slice("Option<".length, -1).trim(), optional: true };
  }
  return { inner: trimmed, optional: false };
}

/** Contents of a balanced delimiter pair starting at `openIndex`. */
function takeBalanced(
  text: string,
  openIndex: number,
  open: string,
  close: string,
): { content: string; rest: string } {
  let depth = 0;
  let contentStart = openIndex + 1;
  for (let index = openIndex; index < text.length; index += 1) {
    const char = text[index];
    if (char === open) {
      depth += 1;
      if (depth === 1) {
        contentStart = index + 1;
      }
    } else if (char === close) {
      depth -= 1;
      if (depth === 0) {
        return {
          content: text.slice(contentStart, index),
          rest: text.slice(index + 1),
        };
      }
    }
  }
  throw new Error(`unbalanced ${open}${close} in WASM export signature`);
}

/** Split a comma-separated type/parameter list at top level only. */
export function splitTopLevel(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === "<" || char === "(" || char === "[") {
      depth += 1;
    } else if (char === ">" || char === ")" || char === "]") {
      depth = Math.max(0, depth - 1);
    } else if (char === "," && depth === 0) {
      parts.push(text.slice(start, index).trim());
      start = index + 1;
    }
  }
  const tail = text.slice(start).trim();
  if (tail !== "") {
    parts.push(tail);
  }
  return parts;
}

/** Return type text between `->` and the function body's `{`. */
function parseReturn(afterParams: string): string | null {
  const trimmed = afterParams.trimStart();
  if (!trimmed.startsWith("->")) {
    return null;
  }
  const rest = trimmed.slice(2).trimStart();
  let depth = 0;
  for (let index = 0; index < rest.length; index += 1) {
    const char = rest[index];
    if (char === "<" || char === "(" || char === "[") {
      depth += 1;
    } else if (char === ">" || char === ")" || char === "]") {
      depth = Math.max(0, depth - 1);
    } else if (char === "{" && depth === 0) {
      return rest.slice(0, index).trim();
    }
  }
  throw new Error("WASM export return type has no function body");
}

/** Net `[` minus `]`, ignoring punctuation inside string/char literals. */
function bracketBalance(line: string): number {
  let balance = 0;
  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    if (char === "[") {
      balance += 1;
    } else if (char === "]") {
      balance -= 1;
    } else if (char === '"') {
      index += 1;
      while (index < line.length) {
        if (line[index] === "\\") {
          index += 2;
        } else if (line[index] === '"') {
          break;
        } else {
          index += 1;
        }
      }
    } else if (char === "'") {
      if (line[index + 1] === "\\") {
        index += 2;
        while (index < line.length && line[index] !== "'") {
          index += 1;
        }
      } else if (line[index + 2] === "'") {
        index += 2;
      }
    }
  }
  return balance;
}

/** First doc paragraph immediately above an attribute, as build.rs does. */
export function docSummary(source: string, attrStart: number): string {
  const docs: string[] = [];
  const lines = source.slice(0, attrStart).split("\n").reverse();
  let skipAttributes = 0;
  for (let index = 0; index < lines.length; index += 1) {
    const trimmed = lines[index].trim();
    if (trimmed === "") {
      continue;
    }
    if (trimmed.startsWith("///")) {
      docs.push(trimmed.slice(3).trim());
      continue;
    }
    if (skipAttributes > 0) {
      skipAttributes += bracketBalance(trimmed);
      continue;
    }
    if (trimmed.startsWith("#[") || trimmed.startsWith("#![")) {
      skipAttributes = bracketBalance(trimmed);
      continue;
    }
    const balance = bracketBalance(trimmed);
    if (balance < 0) {
      // Closing line of a multi-line attribute: consume the block.
      let remaining = balance;
      const block: string[] = [trimmed];
      while (remaining < 0 && index + 1 < lines.length) {
        index += 1;
        block.push(lines[index].trim());
        remaining += bracketBalance(lines[index].trim());
      }
      if (block[block.length - 1].startsWith("#[")) {
        continue;
      }
    }
    break;
  }
  docs.reverse();
  const summary: string[] = [];
  for (const doc of docs) {
    if (doc === "") {
      break;
    }
    summary.push(doc);
  }
  return summary.join(" ");
}

function parseParam(param: string): ParsedFfiPort {
  const separator = param.indexOf(":");
  if (separator < 0) {
    throw new Error(`WASM parameter ${param} has no type`);
  }
  const name = param
    .slice(0, separator)
    .trim()
    .replace(/^mut\s+/, "")
    .trim();
  const { inner, optional } = stripOption(param.slice(separator + 1).trim());
  return { name, rustType: inner, optional };
}

/** Parse every `#[wasm_bindgen] pub fn` export out of ffi.rs text. */
function parseJsName(attrInner: string): string | null {
  // attrInner like `wasm_bindgen` or `wasm_bindgen(js_name = foo, ...)`
  const trimmed = attrInner.trim();
  if (trimmed === "wasm_bindgen") return null;
  if (!trimmed.startsWith("wasm_bindgen(") && !trimmed.startsWith("wasm_bindgen ")) {
    return null;
  }
  const open = trimmed.indexOf("(");
  const close = trimmed.lastIndexOf(")");
  if (open < 0 || close < open) return null;
  const body = trimmed.slice(open + 1, close);
  for (const part of splitTopLevel(body)) {
    const eq = part.indexOf("=");
    if (eq < 0) continue;
    const key = part.slice(0, eq).trim();
    if (key !== "js_name") continue;
    let value = part.slice(eq + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }
    return value || null;
  }
  return null;
}

function takeBalancedAttr(source: string, openIndex: number): { content: string; end: number } | null {
  let depth = 0;
  let contentStart = openIndex + 1;
  for (let index = openIndex; index < source.length; index += 1) {
    const char = source[index];
    if (char === "[") {
      depth += 1;
      if (depth === 1) contentStart = index + 1;
    } else if (char === "]") {
      depth -= 1;
      if (depth === 0) {
        return { content: source.slice(contentStart, index), end: index + 1 };
      }
    }
  }
  return null;
}

export function parseFfiNodes(source: string): ParsedFfiNode[] {
  const nodes: ParsedFfiNode[] = [];
  let searchFrom = 0;
  while (searchFrom < source.length) {
    const relative = source.indexOf("#[wasm_bindgen", searchFrom);
    if (relative < 0) {
      break;
    }
    const attrStart = relative;
    const lineStart = source.lastIndexOf("\n", attrStart) + 1;
    const prefix = source.slice(lineStart, attrStart).trim();
    if (prefix !== "") {
      searchFrom = attrStart + "#[wasm_bindgen".length;
      continue;
    }
    const bracket = source.indexOf("[", attrStart);
    if (bracket < 0) {
      break;
    }
    const attr = takeBalancedAttr(source, bracket);
    if (!attr) {
      searchFrom = attrStart + "#[wasm_bindgen".length;
      continue;
    }
    const attrInner = attr.content.trim();
    const isWasmBindgen =
      attrInner === "wasm_bindgen" ||
      attrInner.startsWith("wasm_bindgen(") ||
      attrInner.startsWith("wasm_bindgen ") ||
      attrInner.startsWith("wasm_bindgen\t");
    if (!isWasmBindgen) {
      // e.g. wasm_bindgen_test, or a doc mention
      searchFrom = attr.end;
      continue;
    }
    const jsName = parseJsName(attrInner);
    const fnOffset = source.indexOf("pub fn ", attr.end);
    if (fnOffset < 0) {
      break;
    }
    const afterFn = source.slice(fnOffset + "pub fn ".length);
    const paren = afterFn.indexOf("(");
    if (paren < 0) {
      searchFrom = fnOffset + 6;
      continue;
    }
    const rustName = afterFn.slice(0, paren).trim();
    const name = jsName ?? rustName;
    const { content, rest } = takeBalanced(afterFn, paren, "(", ")");
    const returnType = parseReturn(rest);
    let description = docSummary(source, lineStart);
    if (jsName && jsName !== rustName) {
      description = description
        ? `${description} (Rust: ${rustName})`
        : `Raw WASM export \`${name}\` (Rust: ${rustName}).`;
    }
    const inputs = splitTopLevel(content).map(parseParam);
    nodes.push({ name, description, inputs, returnType });
    searchFrom = fnOffset + "pub fn ".length + paren + content.length + 2;
  }
  return nodes;
}

function portTypeOrJson(rustType: string): PortType {
  return mapPortType(rustType) ?? "JSON";
}

function isArrayRustType(rustType: string): boolean {
  const c = compactType(rustType);
  return c === "&[i64]" || c === "Vec<i64>" || c === "&[f64]" || c === "Vec<f64>" ||
    c === "&[u32]" || c === "Vec<u32>" || c === "&[bool]" || c === "Vec<bool>";
}

function scalarParamType(rustType: string): ParamSpec["type"] {
  const c = compactType(rustType);
  switch (c) {
    case "i32":
    case "i64":
    case "u32":
    case "u64":
    case "usize":
      return "Integer";
    case "f64":
      return "Number";
    case "bool":
      return "Boolean";
    case "&str":
    case "String":
      return "String";
    case "JsValue":
      return "JSON";
    default:
      return "JSON";
  }
}

/** The declared output port type of a Rust return type (unit -> none). */
export function returnPortType(returnType: string | null): PortType | null {
  if (returnType === null || returnType.trim() === "" || returnType.trim() === "()") {
    return null;
  }
  let inner = returnType.trim();
  if (inner.startsWith("Result<") && inner.endsWith(">")) {
    const parts = splitTopLevel(inner.slice("Result<".length, -1));
    inner = parts[0] ?? "()";
  }
  if (inner.trim() === "()") {
    return null;
  }
  // Unsupported/unknown return types become JSON per contract.
  const mapped = mapPortType(inner.trim());
  return mapped ?? "JSON";
}

/** Convert one parsed FFI export into a palette manifest. */
export function rawManifestFromFfi(node: ParsedFfiNode): NodeManifest {
  const outputType = returnPortType(node.returnType);
  const rawParams: RawPortSpec[] = node.inputs.map((input) => ({
    name: input.name,
    rustType: input.rustType,
    optional: input.optional,
  }));

  // Contract: Array args map to column selector params; scalar args map to node params.
  // Array args also require a data input port so the series/table can be wired in.
  const inputs: PortSpec[] = [];
  const params: ParamSpec[] = [];

  for (const input of node.inputs) {
    if (isArrayRustType(input.rustType)) {
      const portType = portTypeOrJson(input.rustType);
      // Column selector param for this array arg.
      params.push({
        name: `${input.name}Column`,
        type: "String",
        required: !input.optional,
        default: input.name === "timestamps_ms" ? "time" : "value",
        description: `Column selector for Rust array parameter \`${input.name}: ${input.rustType}\``,
      });
      // Keep a typed data port for wiring the source payload.
      inputs.push({
        name: input.name,
        type: portType,
        optional: input.optional,
        description: `Rust parameter \`${input.name}: ${input.rustType}\` (array/column source)`,
      });
    } else {
      // Scalar arg -> node param.
      params.push({
        name: input.name,
        type: scalarParamType(input.rustType),
        required: !input.optional,
        default: undefined,
        description: `Rust parameter \`${input.name}: ${input.rustType}\``,
      });
    }
  }

  // If the function takes array args, also expose a single convenience data input
  // (non-breaking) so callers can wire one payload. Keep specific ports too.
  // (No-op if already present by name.)

  const description =
    (node.description ||
      `Raw WASM export \`${node.name}\` (signature generated from src/ffi.rs).`) +
    `\n\nSignature: ${node.name}(${node.inputs
      .map((i) => `${i.name}: ${i.rustType}`)
      .join(", ")})${node.returnType ? ` -> ${node.returnType}` : ""}`;

  return {
    name: node.name,
    category: "Advanced",
    description,
    inputs,
    outputs:
      outputType === null
        ? []
        : [
            {
              name: "output",
              type: outputType,
              optional: false,
              description: `Rust return \`${
                node.returnType ?? outputType
              }\``,
            },
          ],
    params,
    workBudget: { kind: "CrateLimits", notes: "bounded by the crate's documented MAX_* work budgets" },
    cancellation: { kind: "Unsupported", reason: "raw WASM calls run as a single synchronous FFI invocation; use the worker/runtime work-budget guard instead of mid-flight cancellation" },
    source: { kind: "RawWasm", export: node.name },
    raw: {
      params: rawParams,
      returnType: node.returnType,
    },
  };
}

/** Every raw WASM node, generated from the imported ffi.rs text. */
export function rawWasmManifests(source: string = ffiSource): NodeManifest[] {
  try {
    return parseFfiNodes(source).map(rawManifestFromFfi);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    const err = new Error(`[RAW_NODE_GENERATION_FAILED] failed to generate raw WASM node manifests: ${message}`);
    (err as Error & { code?: string }).code = "RAW_NODE_GENERATION_FAILED";
    throw err;
  }
}

export { ffiSource };
