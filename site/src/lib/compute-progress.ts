// Shared progress/cancellation contract for the worker-backed compute
// runtime. Dependency-free on purpose: the analysis and showcase modules
// report through it, and the runtime (protocol/pool/jobs) consumes it,
// without either side importing the other.

export interface ComputeProgress {
  /** Completion in [0, 1]; clamped by the reporters. */
  fraction: number;
  /** Short machine-ish phase id ("clean", "auto-forecast", "showcase"). */
  phase: string;
  /** One-line human-readable description for the progress UI. */
  detail: string;
}

export type ProgressReporter = (progress: ComputeProgress) => void;
export type CancelCheck = () => boolean;

/** Thrown when a cooperative cancellation check fires. */
export class ComputeCancelledError extends Error {
  constructor(message = "computation cancelled") {
    super(message);
    this.name = "ComputeCancelledError";
  }
}

export function clampFraction(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.min(1, Math.max(0, value));
}

/** Throw ComputeCancelledError when the caller asked to cancel. */
export function throwIfCancelled(shouldCancel?: CancelCheck): void {
  if (shouldCancel?.()) {
    throw new ComputeCancelledError();
  }
}

/**
 * Map a reporter's 0..1 progress into [start, end] of an outer scale,
 * optionally prefixing the phase (e.g. "auto" -> "auto-forecast").
 */
export function scaledReporter(
  report: ProgressReporter | undefined,
  start: number,
  end: number,
  phasePrefix?: string,
): ProgressReporter {
  const span = end - start;
  return (progress) => {
    report?.({
      fraction: clampFraction(start + span * clampFraction(progress.fraction)),
      phase:
        phasePrefix === undefined
          ? progress.phase
          : `${phasePrefix}-${progress.phase}`,
      detail: progress.detail,
    });
  };
}

/** Stable one-line error text for cross-worker messages. */
export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
