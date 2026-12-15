// Pure helpers for the CSV drop zone in App.tsx.
//
// Kept free of React/DOM globals so the drag/drop rules can be unit
// tested directly: whether a drag carries files, which file a drop
// carries, and whether a dragleave really left the drop zone (as
// opposed to merely moving between two of its child elements).

/** Structural view of `DataTransfer` used by the drop-zone handlers. */
export interface DataTransferLike {
  files?: ArrayLike<File> | null;
  types?: readonly string[];
}

/** Anything with a DOM-style `contains` (an element, in practice). */
export interface ContainsLike {
  contains(other: unknown): boolean;
}

/**
 * Does this drag carry files? `types` is the reliable signal during
 * dragover (browsers hide `files` then); fall back to `files.length`
 * for events/hosts that expose only that.
 */
export function hasFileDrag(
  dataTransfer: DataTransferLike | null | undefined,
): boolean {
  if (!dataTransfer) {
    return false;
  }
  if (dataTransfer.types != null) {
    // `types` is a string array in modern browsers but a DOMStringList
    // in older ones (no `.includes`); index/length works for both.
    const types = dataTransfer.types as readonly string[] & {
      length?: number;
    };
    for (let i = 0; i < (types.length ?? 0); i += 1) {
      if (types[i] === "Files") {
        return true;
      }
    }
    return false;
  }
  return (dataTransfer.files?.length ?? 0) > 0;
}

/**
 * Monotonically increasing sequencing token for async file handling.
 *
 * `handleFile` awaits the WASM load and `file.text()` before publishing
 * its result; without sequencing, a slower earlier drop/pick can finish
 * after a later one and overwrite it (wrong dataset *and* wrong label).
 * Each call begins a new request (`begin()`); after every `await` the
 * caller checks `isCurrent(token)` and abandons stale completions —
 * including stale parse/load errors — instead of publishing them.
 * The bundled-dataset loader shares the same tracker (its request is
 * begun by the selector change that caused it), so a bundled load
 * and a drop/pick also supersede each other instead of whichever
 * finishes last overwriting the user's latest selection.
 */
export interface LatestRequestTracker {
  /** Start a new request and return its token (superseding older ones). */
  begin(): number;
  /** True only while `token` is the most recently begun request. */
  isCurrent(token: number): boolean;
  /**
   * The most recently begun token, or 0 when none has begun. Lets a
   * second loader sharing this tracker tell "no user request is in
   * flight" (0, or its own last token) from "a different loader's
   * request superseded mine" without beginning a new request itself
   * — the bundled-dataset loader relies on this so an automated
   * initial load cannot supersede a file dropped while WASM was
   * still loading.
   */
  peek(): number;
  /**
   * Mark `token` finished. If it is still the latest token, the
   * tracker returns to "no request in flight" (`peek() === 0`, and
   * `isCurrent(token)` becomes false) so a later automated load may
   * begin afresh; finishing a superseded token is a no-op and never
   * clears a newer request.
   */
  finish(token: number): void;
}

export function createLatestRequestTracker(): LatestRequestTracker {
  // `counter` only ever increases (tokens stay unique/monotonic
  // even across finish()); `inFlight` is the latest begun token
  // that has not finished, or 0 when none is in flight.
  let counter = 0;
  let inFlight = 0;
  return {
    begin() {
      counter += 1;
      inFlight = counter;
      return counter;
    },
    isCurrent(token: number) {
      return token === inFlight && token !== 0;
    },
    peek() {
      return inFlight;
    },
    finish(token: number) {
      if (token !== 0 && token === inFlight) {
        inFlight = 0;
      }
    },
  };
}

/** The first file of a drop, or null when the drop carries none. */
export function firstDroppedFile(
  dataTransfer: DataTransferLike | null | undefined,
): File | null {
  return dataTransfer?.files?.[0] ?? null;
}

/**
 * Should a `dragleave` on the drop zone clear its active highlight?
 *
 * Moving the pointer between child elements of the card fires a
 * dragleave on the card whose `relatedTarget` is the child being
 * entered — still inside the card — so the highlight must stay.
 * Only when the pointer truly leaves the card (relatedTarget is
 * outside it, or null when leaving the window) should it clear.
 * Clearing unconditionally flickers the highlight on every
 * child-to-child move.
 */
export function dragLeaveClearsActive(
  currentTarget: ContainsLike,
  relatedTarget: unknown,
): boolean {
  return relatedTarget == null || !currentTarget.contains(relatedTarget);
}
