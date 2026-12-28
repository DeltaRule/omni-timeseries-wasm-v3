// @vitest-environment jsdom
import React from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("recharts", async () => {
  const actual = await vi.importActual<typeof import("recharts")>("recharts");
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: React.ReactNode }) => (
      <div style={{ width: 400, height: 200 }}>{children}</div>
    ),
  };
});

import { WorkflowOutputPreview } from "./WorkflowOutputPreview";
import { isGraphablePayload, payloadToSeries, serializePayload, payloadToTable, buildGraphChartData } from "@/lib/workflow/preview";

afterEach(cleanup);

describe("WorkflowOutputPreview", () => {
  it("renders CSV/TSV/JSON/Graph tabs and samples rows", () => {
    const rows = Array.from({ length: 10 }, (_, i) => ({ a: i, b: i * 2 }));
    render(
      <WorkflowOutputPreview
        outputs={{ out: rows }}
        ports={["out"]}
        previewMaxPoints={3}
      />,
    );
    expect(screen.getByRole("tab", { name: "CSV" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "TSV" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "JSON" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Graph" })).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "JSON" }));
    const pre = screen.getByRole("tabpanel", { name: "JSON preview" });
    expect(pre.textContent).toContain('"a": 0');
    expect(pre.textContent).not.toContain('"a": 9');
    expect(screen.getByText(/PREVIEW_TOO_LARGE/)).toBeTruthy();
  });

  it("shows empty state", () => {
    render(<WorkflowOutputPreview outputs={{ out: [] }} ports={["out"]} />);
    expect(screen.getByText("No rows")).toBeTruthy();
  });

  it("shows error state with code", () => {
    render(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        state="error"
        error={{ code: "BOOM", message: "bad" }}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("BOOM");
  });

  it("downloads per format", () => {
    const onDownload = (format: string, port: string) => {
      (window as any).__last = `${format}:${port}`;
    };
    render(
      <WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} onDownload={onDownload} />,
    );
    fireEvent.click(screen.getByText(/Download CSV/));
    expect((window as any).__last).toBe("csv:out");
  });

  it("downloads all outputs per format", () => {
    const calls: string[] = [];
    const onDownloadAll = (format: string) => {
      calls.push(format);
    };
    render(
      <WorkflowOutputPreview
        outputs={{ a: [{ v: 1 }], b: [{ v: 2 }] }}
        ports={["a", "b"]}
        onDownloadAll={onDownloadAll}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Download all CSV/ }));
    fireEvent.click(screen.getByRole("button", { name: /Download all TSV/ }));
    fireEvent.click(screen.getByRole("button", { name: /Download all JSON/ }));
    expect(calls).toEqual(["csv", "tsv", "json"]);
  });

  it("does not treat empty forecast bands as present", () => {
    const payload = {
      timestamps: [1, 2, 3],
      mean: [1, 2, 3],
      lower: [],
      upper: [],
    };
    render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText(/Zoom\/pan: not supported/)).toBeTruthy();
  });

  it("treats structurally series-shaped payloads with non-numeric values as not graphable", () => {
    const payload = {
      series: [
        { name: "s1", timestamps: [1, 2, 3], values: ["a", "b", "c"] },
      ],
    };
    expect(isGraphablePayload(payload)).toBe(false);
    const { container } = render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText("Graph not supported for this output")).toBeTruthy();
    expect(container.querySelector(".recharts-line")).toBeNull();
  });

  it("treats forecast-shaped payloads with non-numeric mean as not graphable", () => {
    const payload = { timestamps: [1, 2], mean: ["x", "y"], lower: ["a", "b"], upper: ["c", "d"] };
    expect(isGraphablePayload(payload)).toBe(false);
    render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText("Graph not supported for this output")).toBeTruthy();
  });

  it("renders forecast band and legend toggle", () => {
    const payload = {
      timestamps: [1, 2, 3],
      mean: [1, 2, 3],
      lower: [0, 1, 2],
      upper: [2, 3, 4],
    };
    // Data-level: chart rows include the forecast interval band.
    const chartRows = buildGraphChartData(payloadToSeries(payload), 2000);
    expect(chartRows.map((r) => r.band)).toEqual([
      [0, 2],
      [1, 3],
      [2, 4],
    ]);

    const { container } = render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText(/Zoom\/pan: not supported/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /Hide legend/ })).toBeTruthy();
    // Forecast shaded band is actually rendered (Area for interval band).
    expect(container.querySelector(".recharts-area")).toBeTruthy();
    // Mean line is rendered.
    expect(container.querySelectorAll(".recharts-line").length).toBeGreaterThan(0);
  });

  it("shows stale badge while running and still shows last successful preview data", () => {
    render(
      <WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} state="running" stale />,
    );
    expect(screen.getByLabelText("stale")).toBeTruthy();
    expect(screen.getByText(/Running/)).toBeTruthy();
    // stale-while-running must still show last successful preview data
    expect(screen.getByText("1")).toBeTruthy();
    expect(screen.queryByText("No rows")).toBeNull();
    expect(screen.queryByText("No preview available.")).toBeNull();
  });

  it("cancel action click in preview calls onCancel", () => {
    const onCancel = vi.fn();
    render(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        state="running"
        stale
        onCancel={onCancel}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("shows PORT_NOT_FOUND for an invalid controlled selectedPort without coercion", () => {
    const { rerender } = render(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        selectedPort="missing"
        onPortChange={() => {}}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("PORT_NOT_FOUND");
    expect(screen.getByRole("alert").textContent).toContain("missing");
    // The controlled value must not be coerced to the first available port.
    expect(
      (screen.getByRole("combobox", { name: "Output port" }) as HTMLSelectElement).value,
    ).toBe("missing");

    // Updating to a valid port clears the error.
    rerender(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        selectedPort="out"
        onPortChange={() => {}}
      />,
    );
    expect(screen.queryByText(/PORT_NOT_FOUND/)).toBeNull();
  });

  it("shows PORT_NOT_FOUND for controlled missing port when ports list is empty", () => {
    render(
      <WorkflowOutputPreview
        outputs={{}}
        ports={[]}
        selectedPort="missing"
        onPortChange={() => {}}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("PORT_NOT_FOUND");
    expect(screen.getByRole("alert").textContent).toContain("missing");
  });

  it("hides stale payload when explicit port list becomes empty (all outputs hidden)", () => {
    const { rerender, container } = render(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        workflowName="wf"
        nodeId="n1"
      />,
    );
    expect(container.textContent).toContain("1");

    rerender(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={[]}
        workflowName="wf"
        nodeId="n1"
      />,
    );
    // The hidden port's data must not be rendered.
    expect(screen.queryByText("1")).toBeNull();
    expect(screen.getByText("No rows")).toBeTruthy();
    expect(screen.queryByText(/PORT_NOT_FOUND/)).toBeNull();
  });

  it("shows explicit No rows for stale-without-data and hides stale data on error", () => {
    const { rerender } = render(
      <WorkflowOutputPreview outputs={{ out: [] }} ports={["out"]} state="stale" stale />,
    );
    expect(screen.getByText("No rows")).toBeTruthy();
    expect(screen.getByLabelText("stale")).toBeTruthy();

    rerender(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1, b: 2 }] }}
        ports={["out"]}
        state="error"
        error={{ code: "BOOM", message: "bad" }}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("BOOM");
    expect(screen.queryByText("1")).toBeNull();
    expect(screen.queryByText("2")).toBeNull();
    expect(screen.getByText("No preview available.")).toBeTruthy();
  });

  it("virtualizes large tables (renders only visible rows)", () => {
    const rows = Array.from({ length: 200 }, (_, i) => ({ idx: i, v: `row-${i}` }));
    render(<WorkflowOutputPreview outputs={{ out: rows }} ports={["out"]} previewMaxPoints={500} />);
    // full dataset is 200 rows; virtualized table should not render all of them
    const rendered = screen.getAllByRole("row");
    // header + visible window rows only (fallback viewport => ~15 rows), not 201
    expect(rendered.length).toBeLessThan(60);
    expect(rendered.length).toBeGreaterThan(1);
    // first row is visible
    expect(screen.getByText("row-0")).toBeTruthy();
    // a far row should not be in DOM
    expect(screen.queryByText("row-199")).toBeNull();
  });

  it("renders graph with multi-series lines, band, and legend toggle", () => {
    const forecastPayload = {
      timestamps: [1, 2, 3],
      mean: [10, 20, 30],
      lower: [8, 18, 28],
      upper: [12, 22, 32],
    };
    const multiSeriesPayload = {
      series: [
        { name: "s1", timestamps_ms: [1, 2, 3], values: [1, 2, 3] },
        { name: "s2", timestamps_ms: [1, 2, 3], values: [3, 2, 1] },
      ],
    };

    // data-shape assertions (multi-series + band)
    expect(isGraphablePayload(multiSeriesPayload)).toBe(true);
    expect(isGraphablePayload(forecastPayload)).toBe(true);
    const ms = payloadToSeries(multiSeriesPayload);
    expect(ms.map((s) => s.name)).toEqual(["s1", "s2"]);
    const fs = payloadToSeries(forecastPayload);
    expect(fs[0].name).toBe("mean");
    expect(fs[0].lower).toEqual([8, 18, 28]);
    expect(fs[0].upper).toEqual([12, 22, 32]);

    // DOM assertions: graph tab renders chart controls for graphable payload
    const { container } = render(
      <WorkflowOutputPreview
        outputs={{ out: multiSeriesPayload }}
        ports={["out"]}
      />,
    );
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText(/Zoom\/pan: not supported/)).toBeTruthy();
    const toggle = screen.getByRole("button", { name: /Hide legend/ });
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
    // chart container rendered (real chart, not the "not supported" fallback)
    expect(screen.queryByText("Graph not supported for this output")).toBeNull();
    expect(container.querySelector('[data-chart]')).toBeTruthy();
    fireEvent.click(toggle);
    expect(screen.getByRole("button", { name: /Show legend/ }).getAttribute("aria-pressed")).toBe("false");
  });

  it("aligns multi-series graph rows by timestamp (not by index)", () => {
    // s2 is missing t=2 and has an extra t=4; index alignment would wrongly pair s2's t=3 value with t=2.
    const series = [
      { name: "s1", timestamps: [1, 2, 3], values: [10, 20, 30] },
      { name: "s2", timestamps: [1, 3, 4], values: [100, 300, 400] },
    ];
    const rows = buildGraphChartData(series);
    expect(rows.map((r) => r.t)).toEqual([
      "1970-01-01T00:00:00.001Z",
      "1970-01-01T00:00:00.002Z",
      "1970-01-01T00:00:00.003Z",
      "1970-01-01T00:00:00.004Z",
    ]);
    const byT = Object.fromEntries(rows.map((r) => [r.t, r]));
    expect(byT["1970-01-01T00:00:00.001Z"]).toMatchObject({ s1: 10, s2: 100 });
    expect(byT["1970-01-01T00:00:00.002Z"]).toMatchObject({ s1: 20 });
    expect(byT["1970-01-01T00:00:00.002Z"].s2).toBeNull();
    expect(byT["1970-01-01T00:00:00.003Z"]).toMatchObject({ s1: 30, s2: 300 });
    expect(byT["1970-01-01T00:00:00.004Z"].s2).toBe(400);
    expect(byT["1970-01-01T00:00:00.004Z"].s1).toBeNull();

    // Render through component too: graph tab should show real chart for misaligned series.
    const payload = {
      series: [
        { name: "s1", timestamps: [1, 2, 3], values: [10, 20, 30] },
        { name: "s2", timestamps: [1, 3, 4], values: [100, 300, 400] },
      ],
    };
    const { container } = render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.queryByText("Graph not supported for this output")).toBeNull();
    expect(container.querySelector('[data-chart]')).toBeTruthy();
  });

  it("reacts when defaultOutputFormat changes", () => {
    const { rerender } = render(
      <WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} defaultOutputFormat="json" />,
    );
    expect(screen.getByRole("tab", { name: "JSON" }).getAttribute("aria-selected")).toBe("true");

    rerender(<WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} defaultOutputFormat="csv" />);
    expect(screen.getByRole("tab", { name: "CSV" }).getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tab", { name: "JSON" }).getAttribute("aria-selected")).toBe("false");

    rerender(<WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} defaultOutputFormat="tsv" />);
    expect(screen.getByRole("tab", { name: "TSV" }).getAttribute("aria-selected")).toBe("true");
  });

  it("downloads full data with real filename and no auto-download on render", async () => {
    const rows = Array.from({ length: 10 }, (_, i) => ({ a: i, b: i * 2, extra: `x${i}` }));
    const clicks: string[] = [];
    const blobTexts: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const origClick = HTMLAnchorElement.prototype.click;
    const OrigBlob = globalThis.Blob;
    // @ts-ignore
    globalThis.Blob = class extends OrigBlob {
      constructor(parts?: any[], options?: any) {
        super(parts, options);
        blobTexts.push((parts ?? []).map((p) => String(p)).join(""));
      }
    };
    // @ts-ignore
    URL.createObjectURL = () => "blob:test";
    // @ts-ignore
    URL.revokeObjectURL = () => {};
    HTMLAnchorElement.prototype.click = function () { clicks.push((this as HTMLAnchorElement).download); };

    try {
      render(
        <WorkflowOutputPreview
          outputs={{ out: rows }}
          ports={["out"]}
          previewMaxPoints={3}
          workflowName="myflow"
          nodeId="node-7"
        />,
      );
      // no auto-download on render
      expect(clicks).toEqual([]);

      fireEvent.click(screen.getByText(/Download CSV/));
      expect(clicks).toEqual(["myflow__node-7__out.csv"]);
      // full data serialized (all 10 rows), not preview sample (3 rows)
      const csv = blobTexts[0] ?? "";
      expect(csv).toContain("a,b,extra");
      expect(csv).toContain("9,18,x9");
      const dataLines = csv.trim().split("\n");
      expect(dataLines.length).toBe(11); // header + 10 rows

      // preview still sampled
      expect(screen.getByText(/PREVIEW_TOO_LARGE/)).toBeTruthy();
    } finally {
      globalThis.Blob = OrigBlob;
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      HTMLAnchorElement.prototype.click = origClick;
    }
  });

  it("download-all uses filename contract per output port and supports all formats", () => {
    const clicks: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const origClick = HTMLAnchorElement.prototype.click;
    // @ts-ignore
    URL.createObjectURL = () => "blob:test";
    // @ts-ignore
    URL.revokeObjectURL = () => {};
    HTMLAnchorElement.prototype.click = function () { clicks.push((this as HTMLAnchorElement).download); };
    try {
      render(
        <WorkflowOutputPreview
          outputs={{ a: [{ v: 1 }], b: [{ v: 2 }] }}
          ports={["a", "b"]}
          workflowName="wf"
          nodeId="n1"
        />,
      );
      fireEvent.click(screen.getByRole("button", { name: /Download all JSON/ }));
      expect(clicks).toContain("wf__n1__a.json");
      expect(clicks).toContain("wf__n1__b.json");

      fireEvent.click(screen.getByRole("button", { name: /Download all CSV/ }));
      expect(clicks).toContain("wf__n1__a.csv");
      expect(clicks).toContain("wf__n1__b.csv");

      fireEvent.click(screen.getByRole("button", { name: /Download all TSV/ }));
      expect(clicks).toContain("wf__n1__a.tsv");
      expect(clicks).toContain("wf__n1__b.tsv");
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      HTMLAnchorElement.prototype.click = origClick;
    }
  });

  it("sanitizes path/control chars in download filenames", () => {
    const clicks: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const origClick = HTMLAnchorElement.prototype.click;
    // @ts-ignore
    URL.createObjectURL = () => "blob:test";
    // @ts-ignore
    URL.revokeObjectURL = () => {};
    HTMLAnchorElement.prototype.click = function () { clicks.push((this as HTMLAnchorElement).download); };
    try {
      render(
        <WorkflowOutputPreview
          outputs={{ "po/rt\u0000id": [{ a: 1 }], "b": [{ v: 2 }] }}
          ports={["po/rt\u0000id", "b"]}
          workflowName={"my flow/../evil"}
          nodeId={"no\nde\tid"}
        />,
      );
      fireEvent.click(screen.getByRole("button", { name: "Download CSV" }));
      expect(clicks.length).toBe(1);
      const name = clicks[0];
      expect(name).toMatch(/\.csv$/);
      expect(name).not.toMatch(/[\/\\\n\r\t]/);
      expect(name).not.toContain("\0");
      expect(name).not.toContain("..");
      expect(name).toContain("__");

      fireEvent.click(screen.getByRole("button", { name: /Download all JSON/ }));
      // Both produced ports downloaded with sanitized names.
      const allNames = clicks.slice(1);
      expect(allNames.length).toBe(2);
      for (const n of allNames) {
        expect(n).toMatch(/\.json$/);
        expect(n).not.toMatch(/[\/\\\n\r\t]/);
        expect(n).not.toContain("\0");
      }
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      HTMLAnchorElement.prototype.click = origClick;
    }
  });

  it("shows PORT_NOT_FOUND for a declared-but-unproduced output port (consistent with download)", () => {
    render(
      <WorkflowOutputPreview
        outputs={{}}
        ports={["out"]}
        selectedPort="out"
        onPortChange={() => {}}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("PORT_NOT_FOUND");
    expect(screen.getByText("No preview available.")).toBeTruthy();
    expect(screen.queryByText("No rows")).toBeNull();
  });

  it("does not show No rows alongside PORT_NOT_FOUND for an invalid controlled port", () => {
    render(
      <WorkflowOutputPreview
        outputs={{}}
        ports={["out"]}
        selectedPort="missing"
        onPortChange={() => {}}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("PORT_NOT_FOUND");
    expect(screen.queryByText("No rows")).toBeNull();
  });

  it("shows DOWNLOAD_FAILED when a download handler rejects", async () => {
    const onDownload = () => Promise.reject(new Error("boom"));
    const alerts: string[] = [];
    const origAlert = window.alert;
    // @ts-ignore
    window.alert = (msg: string) => { alerts.push(String(msg)); };
    try {
      render(
        <WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} onDownload={onDownload} />,
      );
      fireEvent.click(screen.getByText(/Download CSV/));
      await Promise.resolve();
      expect(alerts).toContain("DOWNLOAD_FAILED");
    } finally {
      window.alert = origAlert;
    }
  });

  it("shows DOWNLOAD_FAILED and does not export an empty file when serialization fails", async () => {
    const circular: any = { a: 1 };
    circular.self = circular;
    const clicks: string[] = [];
    const alerts: string[] = [];
    const origAlert = window.alert;
    const origClick = HTMLAnchorElement.prototype.click;
    // @ts-ignore
    window.alert = (msg: string) => { alerts.push(String(msg)); };
    HTMLAnchorElement.prototype.click = function () { clicks.push((this as HTMLAnchorElement).download); };
    try {
      render(
        <WorkflowOutputPreview
          outputs={{ out: [circular] }}
          ports={["out"]}
          workflowName="wf"
          nodeId="n1"
        />,
      );
      fireEvent.click(screen.getByText(/Download JSON/));
      await Promise.resolve();
      expect(alerts).toContain("DOWNLOAD_FAILED");
      expect(clicks).toEqual([]);
    } finally {
      window.alert = origAlert;
      HTMLAnchorElement.prototype.click = origClick;
    }
  });

  it("shows an error instead of a blank JSON preview when serialization fails", () => {
    const circular: any = { a: 1 };
    circular.self = circular;
    render(
      <WorkflowOutputPreview outputs={{ out: [circular] }} ports={["out"]} />,
    );
    fireEvent.click(screen.getByRole("tab", { name: "JSON" }));
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("DOWNLOAD_FAILED");
    const pre = screen.queryByRole("tabpanel", { name: "JSON preview" })?.querySelector("pre");
    expect(pre).toBeNull();
  });

  it("does not silently download an empty file for a declared-but-unproduced port", () => {
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const alerts: string[] = [];
    const origAlert = window.alert;
    window.alert = (msg?: any) => { alerts.push(String(msg)); };
    try {
      render(<WorkflowOutputPreview outputs={{}} ports={["out"]} />);
      fireEvent.click(screen.getByRole("button", { name: /Download CSV/ }));
      expect(alerts.join(" ")).toMatch(/PORT_NOT_FOUND/);
      expect(click).not.toHaveBeenCalled();
    } finally {
      window.alert = origAlert;
      click.mockRestore();
    }
  });

  it("download-all downloads produced outputs and reports missing ports (no silent empty files)", () => {
    const clicks: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const origClick = HTMLAnchorElement.prototype.click;
    // @ts-ignore
    URL.createObjectURL = () => "blob:test";
    // @ts-ignore
    URL.revokeObjectURL = () => {};
    HTMLAnchorElement.prototype.click = function () { clicks.push((this as HTMLAnchorElement).download); };
    const alerts: string[] = [];
    const origAlert = window.alert;
    window.alert = (msg?: any) => { alerts.push(String(msg)); };
    try {
      render(
        <WorkflowOutputPreview
          outputs={{ a: [{ v: 1 }] }}
          ports={["a", "b"]}
          workflowName="wf"
          nodeId="n1"
        />,
      );
      fireEvent.click(screen.getByRole("button", { name: /Download all CSV/ }));
      // Produced output is still downloaded.
      expect(clicks).toContain("wf__n1__a.csv");
      // Missing output is reported explicitly (no silent empty file).
      expect(alerts.join(" ")).toMatch(/PORT_NOT_FOUND/);
      expect(alerts.join(" ")).toMatch(/b/);
      expect(clicks.some((name) => name.includes("__b."))).toBe(false);
    } finally {
      window.alert = origAlert;
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      HTMLAnchorElement.prototype.click = origClick;
    }
  });

  it("keeps forecast preview columns aligned with full download when values appear after sample window", () => {
    // lower/upper only become non-null after the preview window.
    const timestamps = [1, 2, 3, 4, 5];
    const mean = [10, 20, 30, 40, 50];
    const lower = [null, null, null, 35, 45];
    const upper = [null, null, null, 45, 55];
    const payload = { timestamps, mean, lower, upper };

    const preview = payloadToTable(payload, 2);
    expect(preview.columns.map((c) => c.key)).toEqual(["timestamp", "mean", "lower", "upper"]);
    expect(preview.rows).toHaveLength(2);

    const full = payloadToTable(payload);
    expect(full.columns.map((c) => c.key)).toEqual(["timestamp", "mean", "lower", "upper"]);
    expect(full.rows).toHaveLength(5);

    // Download (full) and preview must agree on schema/columns.
    const previewJson = JSON.parse(serializePayload(payload, "json", 2));
    const fullJson = JSON.parse(serializePayload(payload, "json"));
    expect(Object.keys(previewJson[0])).toEqual(Object.keys(fullJson[0]));
  });

  it("download-all can target all outputs including hidden ports via downloadPorts", () => {
    const clicks: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const origClick = HTMLAnchorElement.prototype.click;
    // @ts-ignore
    URL.createObjectURL = () => "blob:test";
    // @ts-ignore
    URL.revokeObjectURL = () => {};
    HTMLAnchorElement.prototype.click = function () { clicks.push((this as HTMLAnchorElement).download); };
    try {
      render(
        <WorkflowOutputPreview
          outputs={{ visible: [{ v: 1 }], hidden: [{ v: 2 }] }}
          ports={["visible"]}
          downloadPorts={["visible", "hidden"]}
          workflowName="wf"
          nodeId="n1"
        />,
      );
      fireEvent.click(screen.getByRole("button", { name: /Download all JSON/ }));
      expect(clicks).toContain("wf__n1__visible.json");
      expect(clicks).toContain("wf__n1__hidden.json");
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      HTMLAnchorElement.prototype.click = origClick;
    }
  });

  it("samples graph preview data to previewMaxPoints", () => {
    const timestamps = Array.from({ length: 10 }, (_, i) => i);
    const values = Array.from({ length: 10 }, (_, i) => i * 10);
    const payload = { timestamps, mean: values };
    const { container } = render(
      <WorkflowOutputPreview
        outputs={{ out: payload }}
        ports={["out"]}
        previewMaxPoints={3}
      />,
    );
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText(/PREVIEW_TOO_LARGE/)).toBeTruthy();
    expect(container.querySelector('[data-chart]') || container.querySelector('svg') || screen.getByText(/Zoom\/pan/)).toBeTruthy();
  });

  it("normalizes bigint timestamps (ms/us/ns) without precision loss", () => {
    // ms bigint (within safe range)
    const ms = payloadToTable([{ timestamp: 1704067200000n, v: 1 }]);
    expect(ms.rows[0].timestamp).toBe("2024-01-01T00:00:00.000Z");

    // microseconds bigint
    const us = payloadToTable([{ timestamp: 1704067200000000n, v: 1 }]);
    expect(us.rows[0].timestamp).toBe("2024-01-01T00:00:00.000Z");

    // nanoseconds bigint (would lose precision via Number(bigint))
    const ns = payloadToTable([{ timestamp: 1704067200000000000n, v: 1 }]);
    expect(ns.rows[0].timestamp).toBe("2024-01-01T00:00:00.000Z");

    // columnar + serialization paths
    const columnar = { columns: [{ name: "timestamp", values: [1704067200000000000n] }, { name: "v", values: [1] }] };
    expect(payloadToTable(columnar).rows[0].timestamp).toBe("2024-01-01T00:00:00.000Z");
    const csv = serializePayload(columnar, "csv");
    expect(csv).toContain("2024-01-01T00:00:00.000Z");
    expect(csv).not.toContain("1704067200000000000");
  });

  it("normalizes timestamps to ISO-8601 UTC for Table/record-shaped previews and downloads", () => {
    const recordPayload = [
      { timestamp: 1704067200000, value: 1 },
      { timestamp: 1704153600000, value: 2 },
    ];

    // Record-shaped (array of records): table normalization
    const table = payloadToTable(recordPayload);
    expect(table.rows[0].timestamp).toBe("2024-01-01T00:00:00.000Z");
    expect(table.rows[1].timestamp).toBe("2024-01-02T00:00:00.000Z");

    // CSV/TSV/JSON serialization uses ISO timestamps (preview + download path)
    const csv = serializePayload(recordPayload, "csv");
    expect(csv).toContain("timestamp,value");
    expect(csv).toContain("2024-01-01T00:00:00.000Z,1");
    expect(csv).toContain("2024-01-02T00:00:00.000Z,2");
    expect(csv).not.toContain("1704067200000");

    const tsv = serializePayload(recordPayload, "tsv");
    expect(tsv).toContain("2024-01-01T00:00:00.000Z\t1");
    expect(tsv).not.toContain("1704067200000");

    const json = serializePayload(recordPayload, "json");
    expect(json).toContain('"timestamp": "2024-01-01T00:00:00.000Z"');
    expect(json).not.toContain("1704067200000");

    // Columnar table payload
    const columnar = {
      columns: [
        { name: "timestamp", values: [1704067200000, 1704153600000] },
        { name: "value", values: [10, 20] },
      ],
    };
    const columnarTable = payloadToTable(columnar);
    expect(columnarTable.rows[0].timestamp).toBe("2024-01-01T00:00:00.000Z");
    expect(serializePayload(columnar, "csv")).toContain("2024-01-01T00:00:00.000Z");

    // Row-based table payload
    const rowTable = { rows: [{ timestamp_ms: 1704067200000, v: 5 }] };
    const rowTableNormalized = payloadToTable(rowTable);
    expect(rowTableNormalized.rows[0].timestamp_ms).toBe("2024-01-01T00:00:00.000Z");
    expect(serializePayload(rowTable, "json")).toContain("2024-01-01T00:00:00.000Z");

    // Rendered preview shows ISO timestamp (not raw epoch)
    const { container } = render(
      <WorkflowOutputPreview outputs={{ out: recordPayload }} ports={["out"]} workflowName="wf" nodeId="n1" />,
    );
    expect(container.textContent).toContain("2024-01-01T00:00:00.000Z");
    expect(container.textContent).not.toContain("1704067200000");

    // JSON tab preview also shows ISO
    fireEvent.click(screen.getByRole("tab", { name: "JSON" }));
    const pre = screen.getByRole("tabpanel", { name: "JSON preview" });
    expect(pre.textContent).toContain("2024-01-01T00:00:00.000Z");
    expect(pre.textContent).not.toContain("1704067200000");
  });
});
