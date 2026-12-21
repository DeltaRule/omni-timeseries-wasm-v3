import { describe, expect, it } from "vitest";

import {
  EMPTY_FUTURE_ROWS,
  applyFutureRows,
  clearFutureRows,
  editFutureRows,
  futureRowsApplied,
  resetFutureRows,
} from "./future-rows";

describe("future-rows editor state", () => {
  it("keeps typing in the draft: nothing is applied until the user applies it", () => {
    const typed = editFutureRows(EMPTY_FUTURE_ROWS, "time,humidity\n1,50");
    expect(typed).toEqual({ draft: "time,humidity\n1,50", applied: "" });
    expect(futureRowsApplied(typed)).toBe(false);
  });

  it("applies the draft and reports the applied text as in use", () => {
    const typed = editFutureRows(EMPTY_FUTURE_ROWS, "time,humidity\n1,50");
    const applied = applyFutureRows(typed);
    expect(applied).toEqual({ draft: "time,humidity\n1,50", applied: "time,humidity\n1,50" });
    expect(futureRowsApplied(applied)).toBe(true);
  });

  it("stops reporting applied as soon as the draft is edited again", () => {
    const applied = applyFutureRows(
      editFutureRows(EMPTY_FUTURE_ROWS, "time,humidity\n1,50"),
    );
    const edited = editFutureRows(applied, "time,humidity\n1,55");
    // The pipeline still uses the old text until the edit is applied.
    expect(edited.applied).toBe("time,humidity\n1,50");
    expect(futureRowsApplied(edited)).toBe(false);
    expect(futureRowsApplied(applyFutureRows(edited))).toBe(true);
  });

  it("never treats an empty text as applied", () => {
    expect(futureRowsApplied(EMPTY_FUTURE_ROWS)).toBe(false);
    expect(futureRowsApplied(applyFutureRows(EMPTY_FUTURE_ROWS))).toBe(false);
  });

  it("clears both draft and applied rows", () => {
    const applied = applyFutureRows(editFutureRows(EMPTY_FUTURE_ROWS, "a,b\n1,2"));
    expect(futureRowsApplied(applied)).toBe(true);
    const cleared = clearFutureRows();
    expect(cleared).toEqual(EMPTY_FUTURE_ROWS);
    expect(futureRowsApplied(cleared)).toBe(false);
  });

  it("resets on a new dataset so the previous file's rows never leak", () => {
    const applied = applyFutureRows(editFutureRows(EMPTY_FUTURE_ROWS, "a,b\n1,2"));
    expect(futureRowsApplied(applied)).toBe(true);
    expect(resetFutureRows()).toEqual(EMPTY_FUTURE_ROWS);
    expect(futureRowsApplied(resetFutureRows())).toBe(false);
  });
});
