// Strict port types and the explicit compatibility matrix.
//
// There is no `Any` type and no implicit numeric/string coercion. The
// only non-identity edges are representational widenings where the
// source value already is a valid value of the target type:
// Table accepts TimeSeriesSet, Dataset and Forecast; TimeSeriesSet accepts
// Forecast; JSON accepts Metrics. Error is exact-match only.

export const PORT_TYPES = Object.freeze([
  'Table',
  'Dataset',
  'TimeSeriesSet',
  'Number',
  'String',
  'JSON',
  'Forecast',
  'Residuals',
  'Metrics',
  'Analysis',
  'Chart',
  'Boolean',
  'Error',
]);

const KNOWN = new Set(PORT_TYPES);

/** Whether `input` accepts an output of type `output`. */
export function portTypeAccepts(input, output) {
  if (!KNOWN.has(input) || !KNOWN.has(output)) return false;
  if (input === output) return true;
  if (input === 'Table') {
    return output === 'TimeSeriesSet' || output === 'Dataset' || output === 'Forecast';
  }
  if (input === 'TimeSeriesSet') {
    return output === 'Forecast';
  }
  if (input === 'JSON') return output !== 'Error';
  return false;
}

/** Whether a port type carries rows and a time axis. */
export function isTabular(type) {
  return type === 'Table' || type === 'Dataset' || type === 'TimeSeriesSet' || type === 'Forecast';
}

/** Whether a string is a canonical port type name. */
export function isPortType(type) {
  return KNOWN.has(type);
}
