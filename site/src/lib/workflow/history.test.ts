import { describe, expect, it } from "vitest";

import { MIN_UNDO_STEPS, HistoryStack } from "./history";
import { WORKFLOW_ERROR } from "./types";

describe("HistoryStack", () => {
  it("requires at least 50 steps and defaults to 100", () => {
    expect(() => new HistoryStack<number>(MIN_UNDO_STEPS - 1)).toThrow(
      /at least 50/,
    );
    expect(new HistoryStack<number>().limit).toBe(100);
    expect(new HistoryStack<number>(50).limit).toBe(50);
  });

  it("records, undoes and redoes snapshots", () => {
    const history = new HistoryStack<string>();
    history.record("a");
    history.record("b");
    expect(history.canUndo()).toBe(true);
    expect(history.undo("c")).toBe("b");
    expect(history.undo("b")).toBe("a");
    expect(history.canUndo()).toBe(false);
    expect(history.canRedo()).toBe(true);
    expect(history.redo("a")).toBe("b");
    expect(history.redo("b")).toBe("c");
    expect(history.canRedo()).toBe(false);
  });

  it("throws UNDO_STACK_EMPTY when there is nothing to undo or redo", () => {
    const history = new HistoryStack<number>();
    expect(() => history.undo(1)).toThrowError(
      new RegExp(WORKFLOW_ERROR.UNDO_STACK_EMPTY),
    );
    expect(() => history.redo(1)).toThrowError(
      new RegExp(WORKFLOW_ERROR.UNDO_STACK_EMPTY),
    );
  });

  it("drops the redo branch when a new edit is recorded", () => {
    const history = new HistoryStack<number>();
    history.record(1);
    expect(history.undo(2)).toBe(1);
    expect(history.canRedo()).toBe(true);
    history.record(10);
    expect(history.canRedo()).toBe(false);
  });

  it("keeps at least 50 steps and trims to the configured limit", () => {
    const history = new HistoryStack<number>(50);
    for (let value = 0; value < 120; value += 1) {
      history.record(value);
    }
    expect(history.undoDepth).toBe(50);
    let current = 120;
    for (let step = 0; step < 50; step += 1) {
      current = history.undo(current);
    }
    expect(current).toBe(70);
    expect(() => history.undo(current)).toThrow();
  });

  it("clears both directions", () => {
    const history = new HistoryStack<number>();
    history.record(1);
    history.undo(2);
    history.clear();
    expect(history.canUndo()).toBe(false);
    expect(history.canRedo()).toBe(false);
  });
});
