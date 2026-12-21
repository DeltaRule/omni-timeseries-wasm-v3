// Pure state transitions for the worker-backed function showcase.
//
// The showcase re-runs when the loaded series changes or when a card's
// input is edited. Two details keep that pleasant:
//   * re-running the same series keeps the previous cards mounted, so the
//     input the user is typing in never disappears (and never loses
//     focus) while the worker recomputes;
//   * the pending input value is overlaid on the last computed result, so
//     a controlled input shows what was typed before the worker answers.
import type { ComputeProgress } from "./compute-progress";
import type {
  ShowcaseParamOverrides,
  ShowcaseResult,
} from "./showcase";

export interface ShowcaseSessionState {
  status: "idle" | "running" | "done" | "cancelled" | "error";
  progress: ComputeProgress | null;
  results: ShowcaseResult[];
  error: string | null;
}

export const IDLE_SHOWCASE_SESSION: ShowcaseSessionState = {
  status: "idle",
  progress: null,
  results: [],
  error: null,
};

/**
 * State for the start of a showcase run. `sameSeries` is true when the
 * previous results belong to the still-loaded series (an input edit or an
 * explicit retry), so they stay visible while the new run is in flight;
 * a different series clears them because their summaries would be stale
 * in a way the user cannot see.
 */
export function startShowcaseRun(
  previous: ShowcaseSessionState,
  { sameSeries }: { sameSeries: boolean },
): ShowcaseSessionState {
  return {
    status: "running",
    progress: null,
    results: sameSeries ? previous.results : [],
    error: null,
  };
}

/**
 * Overlay pending (not yet computed) input values onto the last results.
 * Returns the original array/objects when nothing is pending so callers
 * can cheaply skip re-rendering.
 */
export function applyShowcaseOverrides(
  results: ShowcaseResult[],
  overrides: ShowcaseParamOverrides,
): ShowcaseResult[] {
  if (Object.keys(overrides).length === 0) {
    return results;
  }
  return results.map((result) => {
    const pending = overrides[result.name];
    if (!pending) {
      return result;
    }
    let changed = false;
    const params = result.params.map((state) => {
      if (!(state.spec.key in pending)) {
        return state;
      }
      const value = pending[state.spec.key];
      if (value === state.value) {
        return state;
      }
      changed = true;
      return { ...state, value };
    });
    return changed ? { ...result, params } : result;
  });
}
