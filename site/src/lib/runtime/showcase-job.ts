// The "showcase" worker operation: run all live WASM function cards
// against one cleaned series off the main thread, reusing the page's
// per-series result cache (shipped in and back as plain entries) so
// editing one card's inputs still re-runs only that function.
import type { CleanSeries } from "../pipeline";
import {
  makeShowcaseContext,
  runShowcase,
  type ShowcaseParamOverrides,
  type ShowcaseResult,
  type ShowcaseRunCache,
} from "../showcase";
import type { TimeSeriesWasm } from "../wasm";
import type { OperationContext } from "./protocol";

/** Serialisable form of one cache entry. */
export interface ShowcaseCacheEntry {
  key: string;
  result: ShowcaseResult;
}

export interface ShowcaseJobPayload {
  clean: CleanSeries;
  units?: string;
  overrides: ShowcaseParamOverrides;
  /** Previous cache entries for this series (see ShowcaseRunCache). */
  cache: [string, ShowcaseCacheEntry][];
}

export interface ShowcaseJobResult {
  results: ShowcaseResult[];
  cache: [string, ShowcaseCacheEntry][];
}

export function runShowcaseJob(
  payload: ShowcaseJobPayload,
  context: OperationContext,
  wasm: TimeSeriesWasm,
): ShowcaseJobResult {
  context.report({
    fraction: 0,
    phase: "showcase",
    detail: "Preparing the function showcase for this series",
  });
  const ctx = makeShowcaseContext(wasm, payload.clean, payload.units);
  const cache: ShowcaseRunCache = new Map(payload.cache);
  const results = runShowcase(ctx, payload.overrides, cache, {
    shouldCancel: context.shouldCancel,
    onProgress: ({ completed, total, name }) => {
      context.report({
        fraction: total === 0 ? 1 : completed / total,
        phase: "showcase",
        detail:
          completed >= total
            ? `${completed} of ${total} functions complete`
            : `${completed} of ${total} functions complete; running ${name}`,
      });
    },
  });
  return { results, cache: [...cache.entries()] };
}
