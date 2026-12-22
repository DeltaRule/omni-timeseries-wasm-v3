// App-level interaction test for bundled-dataset selection from the help
// centre (jsdom). The compute runtime and WASM loader are stubbed so the test
// focuses on the selection/loading sequence: choosing the already-loaded
// example (or the same tutorial action) must really reload instead of
// superseding the in-flight request with a token the loader never consumes.
// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";

vi.mock("@/lib/wasm", () => ({
  loadWasm: vi.fn(async () => ({
    wasm: { crate_version: () => "0.0.0-test" },
    wasmBytes: new Uint8Array([0, 1, 2]),
  })),
  createLoadOnce: <T,>(load: () => Promise<T>) => {
    let cached: Promise<T> | null = null;
    return () => (cached ??= load());
  },
}));

vi.mock("@/lib/runtime/operations", () => ({
  createWasmTaskPool: () => ({
    run: () => Promise.reject(new Error("[NO_DATA] stub analysis failure")),
    dispose: () => {},
  }),
}));

const DATASETS = [
  {
    id: "air_passengers",
    file: "air_passengers.csv",
    title: "AirPassengers",
    units: "passengers",
  },
  {
    id: "mauna_loa_co2",
    file: "mauna_loa_co2.csv",
    title: "Mauna Loa CO2",
    units: "ppm",
  },
  {
    id: "weather_hourly",
    file: "weather_hourly.csv",
    title: "Hourly weather",
    units: "mixed",
  },
];
const CSV = "timestamp_ms,value\n0,1\n86400000,2\n172800000,3\n259200000,4\n";

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("datasets.json")) {
      return new Response(JSON.stringify(DATASETS), { status: 200 });
    }
    if (url.endsWith(".csv")) {
      return new Response(CSV, { status: 200 });
    }
    return new Response("not found", { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function fetchCount(file: string): number {
  return fetchMock.mock.calls.filter(([input]) =>
    String(input).endsWith(file),
  ).length;
}

describe("App bundled selection from the help centre", () => {
  it("reloads the same example and the same tutorial dataset instead of dropping the request", async () => {
    render(<App />);
    await waitFor(() => expect(fetchCount("air_passengers.csv")).toBeGreaterThan(0));
    const airBaseline = fetchCount("air_passengers.csv");

    // Example gallery: AirPassengers is already selected, so its button
    // reads "Reload example" and must fetch the file again.
    fireEvent.click(screen.getByRole("button", { name: "Example datasets" }));
    fireEvent.click(screen.getByRole("button", { name: /^Reload example: AirPassengers$/ }));
    await waitFor(() =>
      expect(fetchCount("air_passengers.csv")).toBe(airBaseline + 1),
    );

    // A different example loads its own file.
    const maunaBefore = fetchCount("mauna_loa_co2.csv");
    const maunaHeading = screen.getByRole("heading", { name: "Mauna Loa CO₂" });
    const maunaArticle = maunaHeading.closest("article") as HTMLElement;
    fireEvent.click(
      within(maunaArticle).getByRole("button", { name: /^Load example: / }),
    );
    await waitFor(() =>
      expect(fetchCount("mauna_loa_co2.csv")).toBe(maunaBefore + 1),
    );
    const airAfterMauna = fetchCount("air_passengers.csv");

    // Tutorial action: switching back to AirPassengers loads it once...
    fireEvent.click(screen.getByRole("button", { name: "Guided tutorials" }));
    fireEvent.click(screen.getByRole("button", { name: "Load AirPassengers" }));
    await waitFor(() =>
      expect(fetchCount("air_passengers.csv")).toBe(airAfterMauna + 1),
    );
    // ...and pressing the same action again reloads it rather than
    // clearing the parse error and doing nothing.
    fireEvent.click(screen.getByRole("button", { name: "Load AirPassengers" }));
    await waitFor(() =>
      expect(fetchCount("air_passengers.csv")).toBe(airAfterMauna + 2),
    );
  });

  it("opens the Hosting reference from a tutorial before any analysis has run", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Guided tutorials" }));
    fireEvent.click(
      screen.getByRole("button", {
        name: "Configure, share and use it offline",
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Open the hosting tab" }));
    // The Hosting tab used to live only inside the Tabs block gated on a
    // cleaned series, so this action silently did nothing before a run.
    expect(
      screen.getByText(/Hosted on GitHub Pages by the Pages workflow/),
    ).toBeTruthy();
  });

  it("renders the run trace with the caught worker error when analysis fails", async () => {
    render(<App />);
    await waitFor(() =>
      expect(fetchCount("air_passengers.csv")).toBeGreaterThan(0),
    );
    expect(screen.getByRole("heading", { name: "What ran (run trace)" })).toBeTruthy();
    await waitFor(() =>
      expect(screen.getAllByText(/stub analysis failure/).length).toBeGreaterThan(0),
    );
  });
});
