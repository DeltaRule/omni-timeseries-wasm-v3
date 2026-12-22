// Planning for a bundled-dataset selection (dataset selector, example
// gallery, tutorial action).
//
// Every selection begins a shared request token so an in-flight file
// drop/pick or an earlier bundled load is superseded. Selecting the
// dataset that is already current is a real user request too (retry after
// a failed load, reload after editing future rows): `setDatasetKey` would
// bail out because the value is unchanged, so the caller must re-run its
// loader explicitly when `reload` is true instead of leaving the begun
// token unconsumed.
import type { LatestRequestTracker } from "./dropzone";

export interface BundledSelectionPlan {
  /** The superseding request token. */
  token: number;
  datasetKey: string;
  /** True when the dataset is already current and the loader must re-run. */
  reload: boolean;
}

/**
 * Begin a bundled-dataset selection. Always begins a token (so the newest
 * choice wins over anything in flight); `reload` tells the caller to
 * re-trigger the loader even though the selected key did not change.
 */
export function planBundledSelection(
  tracker: LatestRequestTracker,
  currentDatasetKey: string,
  requestedDatasetKey: string,
): BundledSelectionPlan {
  return {
    token: tracker.begin(),
    datasetKey: requestedDatasetKey,
    reload: requestedDatasetKey === currentDatasetKey,
  };
}
