// Undo/redo history for graph snapshots.
//
// The ticket requires at least 50 undo steps; the default keeps 100.
// Snapshots are immutable values, so a stack entry can never be mutated by
// a later edit. `record` stores the state *before* a change, which keeps
// the hook's update path a plain `record(graph); setGraph(next)`.

import { WORKFLOW_ERROR, WorkflowEditorError } from "./types";

/** Minimum supported depth; constructing a shallower stack is a bug. */
export const MIN_UNDO_STEPS = 50;

export class HistoryStack<T> {
  readonly limit: number;
  private readonly past: T[] = [];
  private readonly future: T[] = [];

  constructor(limit = 100) {
    if (!Number.isInteger(limit) || limit < MIN_UNDO_STEPS) {
      throw new Error(
        `undo history needs at least ${MIN_UNDO_STEPS} steps, got ${limit}`,
      );
    }
    this.limit = limit;
  }

  get undoDepth(): number {
    return this.past.length;
  }

  get redoDepth(): number {
    return this.future.length;
  }

  canUndo(): boolean {
    return this.past.length > 0;
  }

  canRedo(): boolean {
    return this.future.length > 0;
  }

  /** Record the state before a change and drop the redo branch. */
  record(previous: T): void {
    this.past.push(previous);
    if (this.past.length > this.limit) {
      this.past.shift();
    }
    this.future.length = 0;
  }

  /** Return the previous state, saving `current` for redo. */
  undo(current: T): T {
    const previous = this.past.pop();
    if (previous === undefined) {
      throw new WorkflowEditorError(
        WORKFLOW_ERROR.UNDO_STACK_EMPTY,
        "nothing to undo",
      );
    }
    this.future.push(current);
    return previous;
  }

  /** Return the next state, saving `current` for undo. */
  redo(current: T): T {
    const next = this.future.pop();
    if (next === undefined) {
      throw new WorkflowEditorError(
        WORKFLOW_ERROR.UNDO_STACK_EMPTY,
        "nothing to redo",
      );
    }
    this.past.push(current);
    if (this.past.length > this.limit) {
      this.past.shift();
    }
    return next;
  }

  clear(): void {
    this.past.length = 0;
    this.future.length = 0;
  }
}
