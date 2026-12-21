// Test-only minimal WASM surface for the runtime job tests.
//
// It implements exactly the exports `cleanSeries` needs (sort,
// de-duplicate, gap measurement) and throws a catchable error for every
// other export. The pipeline is built to capture per-section failures, so
// the jobs still run end-to-end: what is under test here is progress,
// cancellation, structured-cloneability and determinism, not numerics
// (real-wasm.test.ts covers the numerics against the actual package).
import type { TimeSeriesWasm } from "../wasm";

export function createMinimalWasmStub(calls: string[] = []): TimeSeriesWasm {
  const sortValues = (timestamps: readonly bigint[], values: readonly number[]) => {
    const order = values
      .map((_, index) => index)
      .sort((a, b) => {
        const ta = timestamps[a] as bigint;
        const tb = timestamps[b] as bigint;
        return ta < tb ? -1 : ta > tb ? 1 : a - b;
      });
    return Float64Array.from(order.map((index) => values[index] as number));
  };
  const dedupe = (
    timestamps: readonly bigint[],
    values: readonly number[],
    policy: string,
  ) => {
    const groups = new Map<bigint, number[]>();
    timestamps.forEach((timestamp, index) => {
      const group = groups.get(timestamp) ?? [];
      group.push(values[index] as number);
      groups.set(timestamp, group);
    });
    if (policy === "error" && [...groups.values()].some((group) => group.length > 1)) {
      throw new Error("[DUPLICATE_TIMESTAMP] duplicate timestamp");
    }
    return Float64Array.from(
      [...groups.values()].map(
        (group) => group.reduce((sum, value) => sum + value, 0) / group.length,
      ),
    );
  };
  const implemented: Record<string, (...args: never[]) => unknown> = {
    sort_series: ((timestamps: readonly bigint[], values: readonly number[], direction: string) => {
      calls.push("sort_series");
      if (direction !== "ascending") {
        throw new Error(`[UNSUPPORTED_STUB] sort_series(${direction})`);
      }
      return sortValues(timestamps, values);
    }) as (...args: never[]) => unknown,
    deduplicate_series: ((
      timestamps: readonly bigint[],
      values: readonly number[],
      policy: string,
    ) => {
      calls.push("deduplicate_series");
      return dedupe(timestamps, values, policy);
    }) as (...args: never[]) => unknown,
    largest_gap_ms: ((timestamps: readonly bigint[]) => {
      calls.push("largest_gap_ms");
      let largest = 0n;
      for (let index = 1; index < timestamps.length; index += 1) {
        const gap = (timestamps[index] as bigint) - (timestamps[index - 1] as bigint);
        if (gap > largest) {
          largest = gap;
        }
      }
      return largest;
    }) as (...args: never[]) => unknown,
  };
  return new Proxy(implemented, {
    get(target, property) {
      if (typeof property !== "string") {
        return undefined;
      }
      const own = target[property];
      if (own !== undefined) {
        return own;
      }
      return (..._args: unknown[]) => {
        calls.push(property);
        throw new Error(
          `[UNSUPPORTED_STUB] ${property} is not implemented by the unit-test stub`,
        );
      };
    },
  }) as unknown as TimeSeriesWasm;
}
