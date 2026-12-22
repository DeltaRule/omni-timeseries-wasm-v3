// Future-rows editor state for the multivariate card: the draft the user is
// editing and the text the pipeline actually applied. Kept as pure
// transitions so App's wiring (edit / apply / clear / dataset reset) is
// unit-testable without rendering the page.

export interface FutureRowsState {
  /** Text currently in the editor (draft). */
  draft: string;
  /** Text the pipeline was last run with. */
  applied: string;
}

export const EMPTY_FUTURE_ROWS: FutureRowsState = { draft: "", applied: "" };

/**
 * Typing, pasting or uploading only edits the draft: the applied text (and
 * therefore every forecast model) stays untouched until the user applies.
 */
export function editFutureRows(
  state: FutureRowsState,
  text: string,
): FutureRowsState {
  return state.draft === text ? state : { ...state, draft: text };
}

/** Apply the draft, so the next render parses it and feeds the pipeline. */
export function applyFutureRows(state: FutureRowsState): FutureRowsState {
  return state.applied === state.draft
    ? state
    : { ...state, applied: state.draft };
}

/**
 * Clear both the draft and the applied rows: the pipeline then reports the
 * required future values as missing instead of using stale rows.
 */
export function clearFutureRows(): FutureRowsState {
  return EMPTY_FUTURE_ROWS;
}

/** A new dataset must never inherit the previous file's future rows. */
export function resetFutureRows(): FutureRowsState {
  return EMPTY_FUTURE_ROWS;
}

/**
 * True when the editor text is exactly what the pipeline is using: the Apply
 * button's predicate. An empty text is never "applied". This describes the
 * editor only; the run trace describes the applied text the job ran with
 * (see futureRowsTrace in run-trace.ts), which editing the draft must not
 * change.
 */
export function futureRowsApplied(state: FutureRowsState): boolean {
  return state.applied !== "" && state.draft === state.applied;
}
