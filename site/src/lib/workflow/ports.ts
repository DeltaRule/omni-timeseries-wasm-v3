// Strict port compatibility: the exact matrix from the shared contract
// (node/src/ports.js and src/workflow/port.rs). There is no `Any` type
// and no implicit numeric/string coercion; only representational
// widenings where the source value already is a valid target value.

import { PORT_TYPES, type PortType } from "./types";

const KNOWN = new Set<string>(PORT_TYPES);

/** Whether a `target` input accepts an `source` output. */
export function portTypeAccepts(target: PortType, source: PortType): boolean {
  if (!KNOWN.has(target) || !KNOWN.has(source)) {
    return false;
  }
  if (target === source) {
    return true;
  }
  if (target === "Table") {
    return source === "TimeSeriesSet" || source === "Dataset" || source === "Forecast";
  }
  if (target === "TimeSeriesSet") {
    return source === "Forecast";
  }
  if (target === "JSON") {
    return source !== "Error";
  }
  return false;
}

/** Whether a type carries rows and a time axis. */
export function isTabular(type: PortType): boolean {
  return (
    type === "Table" ||
    type === "Dataset" ||
    type === "TimeSeriesSet" ||
    type === "Forecast"
  );
}

/** Whether a string is a canonical port type name. */
export function isPortType(value: string): value is PortType {
  return KNOWN.has(value);
}

/** Human explanation of a rejected pair, used by the inline tooltip. */
export function incompatiblePortReason(
  target: PortType,
  source: PortType,
): string {
  if (!KNOWN.has(target) || !KNOWN.has(source)) {
    return `unknown port type (${String(source)} -> ${String(target)})`;
  }
  return `${source} output cannot connect to a ${target} input`;
}
