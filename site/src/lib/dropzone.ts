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
 */
export interface LatestRequestTracker {
  /** Start a new request and return its token (superseding older ones). */
  begin(): number;
  /** True only while `token` is the most recently begun request. */
  isCurrent(token: number): boolean;
}

export function createLatestRequestTracker(): LatestRequestTracker {
  let latest = 0;
  return {
    begin() {
      latest += 1;
      return latest;
    },
    isCurrent(token: number) {
      return token === latest && token !== 0;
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
