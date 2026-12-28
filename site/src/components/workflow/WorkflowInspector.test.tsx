// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { NodeManifest } from "@/lib/workflow/types";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowInspector } from "./WorkflowInspector";

afterEach(cleanup);

const CATALOG: NodeManifest[] = [
  {
    name: "sorter",
    category: "Transform",
    description: "Sort a series",
    inputs: [],
    outputs: [],
    params: [
      {
        name: "order",
        type: "Enum(ascending|descending)",
        required: false,
        default: "ascending",
        description: "Sort direction",
      },
    ],
    source: { kind: "Curated" },
  },
  {
    name: "scaler",
    category: "Transform",
    description: "Scale a series",
    inputs: [],
    outputs: [],
    params: [
      {
        name: "factor",
        type: "Number",
        required: false,
        default: 1,
        description: "Scale factor",
      },
    ],
    source: { kind: "Curated" },
  },
  {
    name: "producer",
    category: "Advanced",
    description: "Produces a number",
    inputs: [],
    outputs: [
      { name: "output", type: "Number", optional: false, description: "" },
    ],
    params: [],
    source: { kind: "Curated" },
  },
  {
    name: "raw_counter",
    category: "Advanced",
    description: "Raw counter",
    inputs: [
      {
        name: "timestamps",
        type: "TimeSeriesSet",
        optional: false,
        description: "",
      },
      { name: "start_ms", type: "Number", optional: false, description: "Start" },
      { name: "strict", type: "Boolean", optional: true, description: "Strict" },
      { name: "label", type: "String", optional: true, description: "Label" },
    ],
    outputs: [
      { name: "output", type: "Number", optional: false, description: "" },
    ],
    params: [],
    source: { kind: "RawWasm", export: "raw_counter" },
  },
  {
    name: "json_holder",
    category: "Meta",
    description: "Holds JSON",
    inputs: [],
    outputs: [],
    params: [
      {
        name: "payload",
        type: "JSON",
        required: false,
        description: "JSON payload",
      },
    ],
    source: { kind: "Curated" },
  },
];

function Harness() {
  const editor = useWorkflowEditor({
    catalog: CATALOG,
    executor: async () => ({ output: 42 }),
  });
  return (
    <>
      <button type="button" onClick={() => editor.addNode("sorter")}>
        add sorter
      </button>
      <button type="button" onClick={() => editor.addNode("scaler")}>
        add scaler
      </button>
      <button type="button" onClick={() => editor.addNode("producer")}>
        add producer
      </button>
      <button type="button" onClick={() => editor.addNode("raw_counter")}>
        add raw_counter
      </button>
      <button type="button" onClick={() => editor.addNode("json_holder")}>
        add json_holder
      </button>
      <button type="button" onClick={() => editor.runOnce()}>
        run workflow
      </button>
      <output aria-label="params">
        {JSON.stringify(editor.graph.nodes[0]?.params ?? null)}
      </output>
      <WorkflowInspector editor={editor} />
    </>
  );
}

describe("WorkflowInspector", () => {
  it("removes an enum override when (default) is selected", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add sorter"));
    expect(screen.getByLabelText("params").textContent).toBe(
      '{"order":"ascending"}',
    );
    fireEvent.change(screen.getByLabelText(/order/), {
      target: { value: "" },
    });
    expect(screen.getByLabelText("params").textContent).toBe("{}");
  });

  it("commits a numeric parameter on blur, not on every keystroke", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    const input = screen.getByLabelText(/factor/);
    // Intermediate text never reaches the graph (and never starts a rerun).
    fireEvent.change(input, { target: { value: "-" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":1}');
    fireEvent.change(input, { target: { value: "-5" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":1}');
    fireEvent.blur(input);
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":-5}');
    // Clearing while editing keeps the last valid value until blur.
    fireEvent.change(input, { target: { value: "" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":-5}');
    fireEvent.blur(input);
    expect(screen.getByLabelText("params").textContent).toBe("{}");
  });

  it("commits on Enter", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    const input = screen.getByLabelText(/factor/);
    input.focus();
    fireEvent.change(input, { target: { value: "7" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":7}');
  });

  it("exposes scalar help text via aria-describedby", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    const input = screen.getByLabelText(/factor/);
    expect(input.getAttribute("aria-describedby")).toBe("param-factor-help");
    expect(document.getElementById("param-factor-help")).toBeTruthy();
  });

  it("edits scalar and boolean Advanced inputs directly", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add raw_counter"));
    // Connect-only ports get no inline editor; scalar/boolean ones do.
    expect(document.querySelector("#param-timestamps")).toBeNull();
    expect(document.querySelector("#param-start_ms")).toBeTruthy();
    expect(document.querySelector("#param-strict")).toBeTruthy();
    expect(document.querySelector("#param-label")).toBeTruthy();

    const start = screen.getByRole("textbox", { name: /start_ms/ });
    fireEvent.change(start, { target: { value: "12" } });
    fireEvent.blur(start);
    fireEvent.click(screen.getByRole("checkbox", { name: /strict/ }));
    const label = screen.getByRole("textbox", { name: /label/ });
    fireEvent.change(label, { target: { value: "abc" } });
    fireEvent.blur(label);

    expect(screen.getByLabelText("params").textContent).toBe(
      '{"start_ms":12,"strict":true,"label":"abc"}',
    );
  });

  it("rejects non-finite numbers in JSON parameters", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add json_holder"));
    const field = screen.getByLabelText(/payload/);
    fireEvent.change(field, { target: { value: '{"value": 1e999}' } });
    fireEvent.blur(field);
    expect(screen.getByRole("alert").textContent).toContain("finite");
    expect(screen.getByLabelText("params").textContent).toBe("{}");
    fireEvent.change(field, { target: { value: '{"value": 2}' } });
    fireEvent.blur(field);
    expect(screen.getByLabelText("params").textContent).toBe(
      '{"payload":{"value":2}}',
    );
  });

  it("surfaces node outputs after a successful run", async () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add producer"));
    fireEvent.click(screen.getByText("run workflow"));
    await waitFor(() =>
      expect(screen.getByLabelText("Output output").textContent).toBe("42"),
    );
  });

  it("moves focus to the inspector heading after deleting the selected node", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add sorter"));
    const deleteButton = screen.getByRole("button", { name: "Delete node-1" });
    deleteButton.focus();
    fireEvent.click(deleteButton);
    expect(document.activeElement).toBe(
      screen.getByRole("heading", { name: "Inspector" }),
    );
  });

  it("toggles output port visibility and persists to node ui", () => {
    function UiHarness() {
      const editor = useWorkflowEditor({
        catalog: CATALOG,
        executor: async () => ({ output: 42 }),
      });
      return (
        <>
          <button type="button" onClick={() => editor.addNode("producer")}>
            add producer
          </button>
          <output aria-label="ui">
            {JSON.stringify(editor.graph.nodes[0]?.ui ?? null)}
          </output>
          <WorkflowInspector editor={editor} />
        </>
      );
    }
    render(<UiHarness />);
    fireEvent.click(screen.getByText("add producer"));

    const toggle = screen.getByRole("checkbox", {
      name: "output visibility output",
    }) as HTMLInputElement;
    expect(toggle.checked).toBe(true);
    fireEvent.click(toggle);
    expect((screen.getByLabelText("ui").textContent ?? "")).toContain('{"output":false}');
    fireEvent.click(toggle);
    expect((screen.getByLabelText("ui").textContent ?? "")).toContain('{"output":true}');
  });

  it("shows form validation errors for required/invalid scalar and JSON params", () => {
    const requiredCatalog: NodeManifest[] = [
      {
        name: "needs_params",
        category: "Transform",
        description: "Needs params",
        inputs: [],
        outputs: [],
        params: [
          { name: "count", type: "Integer", required: true, description: "Count" },
          { name: "ratio", type: "Number", required: false, description: "Ratio" },
          { name: "config", type: "JSON", required: true, description: "Config" },
        ],
        source: { kind: "Curated" },
      },
    ];
    function RequiredHarness() {
      const editor = useWorkflowEditor({ catalog: requiredCatalog, executor: async () => ({}) });
      return (
        <>
          <button type="button" onClick={() => editor.addNode("needs_params")}>add</button>
          <output aria-label="params">{JSON.stringify(editor.graph.nodes[0]?.params ?? null)}</output>
          <WorkflowInspector editor={editor} />
        </>
      );
    }
    render(<RequiredHarness />);
    fireEvent.click(screen.getByText("add"));

    // Required scalar: empty on blur => validation error with path/name.
    const count = screen.getByRole("textbox", { name: /count/ });
    fireEvent.change(count, { target: { value: "" } });
    fireEvent.blur(count);
    expect(screen.getByText("FORM_VALIDATION_FAILED: required")).toBeTruthy();

    // Invalid number.
    const ratio = screen.getByRole("textbox", { name: /ratio/ });
    fireEvent.change(ratio, { target: { value: "abc" } });
    fireEvent.blur(ratio);
    expect(screen.getByText("FORM_VALIDATION_FAILED: invalid value for ratio")).toBeTruthy();

    // Required JSON: empty on blur => validation error.
    const config = screen.getByLabelText(/^config/);
    fireEvent.change(config, { target: { value: "" } });
    fireEvent.blur(config);
    expect(screen.getAllByText("FORM_VALIDATION_FAILED: required").length).toBeGreaterThan(0);

    // Invalid JSON syntax.
    fireEvent.change(config, { target: { value: "{" } });
    fireEvent.blur(config);
    expect(screen.getByText("FORM_VALIDATION_FAILED: Invalid JSON")).toBeTruthy();
  });

  it("supports Advanced JSON round-trip and shows validation path errors", () => {
    const catalog: NodeManifest[] = [
      {
        name: "cfg",
        category: "Transform",
        description: "cfg",
        inputs: [],
        outputs: [],
        params: [
          { name: "factor", type: "Number", required: false, default: 1, description: "Factor" },
          { name: "enabled", type: "Boolean", required: false, default: false, description: "Enabled" },
        ],
        source: { kind: "Curated" },
      },
    ];
    function AdvHarness() {
      const editor = useWorkflowEditor({ catalog, executor: async () => ({}) });
      return (
        <>
          <button type="button" onClick={() => editor.addNode("cfg")}>add</button>
          <output aria-label="params">{JSON.stringify(editor.graph.nodes[0]?.params ?? null)}</output>
          <WorkflowInspector editor={editor} />
        </>
      );
    }
    render(<AdvHarness />);
    fireEvent.click(screen.getByText("add"));

    // Switch to Advanced JSON and round-trip edit params.
    fireEvent.click(screen.getByRole("tab", { name: "Advanced JSON" }));
    const advanced = screen.getByLabelText("Advanced JSON") as HTMLTextAreaElement;
    expect(advanced.value).toContain('"factor"');
    fireEvent.change(advanced, { target: { value: '{\n  "factor": 3,\n  "enabled": true\n}' } });
    fireEvent.blur(advanced);
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":3,"enabled":true}');

    // Round-trip back to form reflects updated values.
    fireEvent.click(screen.getByRole("tab", { name: "Form" }));
    expect((screen.getByRole("textbox", { name: /factor/ }) as HTMLInputElement).value).toBe("3");
    expect((screen.getByRole("checkbox", { name: /enabled/ }) as HTMLInputElement).checked).toBe(true);

    // Invalid JSON shows ADVANCED_JSON_INVALID.
    fireEvent.click(screen.getByRole("tab", { name: "Advanced JSON" }));
    const adv2 = screen.getByLabelText("Advanced JSON");
    fireEvent.change(adv2, { target: { value: "{not json}" } });
    fireEvent.blur(adv2);
    expect(screen.getByRole("alert").textContent).toContain("ADVANCED_JSON_INVALID");

    // Non-finite/path validation error.
    fireEvent.change(adv2, { target: { value: '{"nested":{"x":1e999}}' } });
    fireEvent.blur(adv2);
    expect(screen.getByRole("alert").textContent).toContain("ADVANCED_JSON_INVALID");
    expect(screen.getByRole("alert").textContent).toContain("$.nested.x");

    // Missing required field validation.
    // (separate harness below)
  });

  it("rejects Advanced JSON missing required field with validation error", () => {
    const catalog: NodeManifest[] = [
      {
        name: "req",
        category: "Transform",
        description: "req",
        inputs: [],
        outputs: [],
        params: [{ name: "count", type: "Integer", required: true, description: "Count" }],
        source: { kind: "Curated" },
      },
    ];
    function H() {
      const editor = useWorkflowEditor({ catalog, executor: async () => ({}) });
      return (
        <>
          <button type="button" onClick={() => editor.addNode("req")}>add</button>
          <output aria-label="params">{JSON.stringify(editor.graph.nodes[0]?.params ?? null)}</output>
          <WorkflowInspector editor={editor} />
        </>
      );
    }
    render(<H />);
    fireEvent.click(screen.getByText("add"));
    fireEvent.click(screen.getByRole("tab", { name: "Advanced JSON" }));
    const adv = screen.getByLabelText("Advanced JSON");
    fireEvent.change(adv, { target: { value: "{}" } });
    fireEvent.blur(adv);
    expect(screen.getByRole("alert").textContent).toContain("ADVANCED_JSON_INVALID");
    expect(screen.getByRole("alert").textContent).toContain("missing required count");
    // params unchanged
    expect(screen.getByLabelText("params").textContent).not.toContain('"count"');
  });

  it("does not overwrite newer external param changes with a stale focused Advanced JSON draft on blur", async () => {
    let editorRef: ReturnType<typeof useWorkflowEditor> | null = null;
    function ExternalHarness() {
      const editor = useWorkflowEditor({ catalog: CATALOG, executor: async () => ({ output: 42 }) });
      editorRef = editor;
      return (
        <>
          <button type="button" onClick={() => editor.addNode("scaler")}>add scaler</button>
          <output aria-label="params">{JSON.stringify(editor.graph.nodes[0]?.params ?? null)}</output>
          <WorkflowInspector editor={editor} />
        </>
      );
    }
    render(<ExternalHarness />);
    fireEvent.click(screen.getByText("add scaler"));
    fireEvent.click(screen.getByRole("tab", { name: "Advanced JSON" }));
    const advanced = screen.getByLabelText("Advanced JSON") as HTMLTextAreaElement;

    // Focus with a stale draft, then change params externally while focused.
    advanced.focus();
    expect(document.activeElement).toBe(advanced);
    await waitFor(() => {
      expect(editorRef).not.toBeNull();
    });
    // External update without moving focus away from the textarea.
    act(() => {
      editorRef!.updateParams(editorRef!.graph.nodes[0]!.id, { factor: 99 });
    });
    await waitFor(() =>
      expect(screen.getByLabelText("params").textContent).toBe('{"factor":99}'),
    );
    expect(document.activeElement).toBe(advanced);

    // Blurring the stale draft must NOT overwrite the newer external params.
    fireEvent.blur(advanced);
    await waitFor(() =>
      expect(screen.getByLabelText("params").textContent).toBe('{"factor":99}'),
    );
    // Editor should reflect the external value (synced on blur).
    expect((screen.getByLabelText("Advanced JSON") as HTMLTextAreaElement).value).toContain('"factor": 99');
  });

  it("shows ADVANCED_JSON_INVALID for malformed/non-object/non-finite JSON", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    fireEvent.click(screen.getByRole("tab", { name: "Advanced JSON" }));
    const advanced = screen.getByLabelText("Advanced JSON") as HTMLTextAreaElement;

    // malformed JSON
    fireEvent.change(advanced, { target: { value: "{" } });
    fireEvent.blur(advanced);
    expect(screen.getByRole("alert").textContent).toContain("ADVANCED_JSON_INVALID");

    // non-object
    fireEvent.change(advanced, { target: { value: "[]" } });
    fireEvent.blur(advanced);
    expect(screen.getByRole("alert").textContent).toContain("ADVANCED_JSON_INVALID");
    expect(screen.getByRole("alert").textContent).toContain("JSON object");

    // non-finite number
    fireEvent.change(advanced, { target: { value: '{"factor": 1e309}' } });
    fireEvent.blur(advanced);
    expect(screen.getByRole("alert").textContent).toContain("ADVANCED_JSON_INVALID");
    expect(screen.getByRole("alert").textContent).toContain("non-finite");
  });

  it("shows node duration/timings after a run", async () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add producer"));
    fireEvent.click(screen.getByText("run workflow"));
    await waitFor(() =>
      expect(screen.getByLabelText("Output output").textContent).toBe("42"),
    );
    // Duration label is always shown; after a run it should render a real timing value.
    expect(screen.getByText("Duration")).toBeTruthy();
    const durationDt = screen.getByText("Duration");
    const durationDd = durationDt.nextElementSibling as HTMLElement | null;
    expect(durationDd).toBeTruthy();
    // Must be an actual timing (e.g. "0 ms", "12 ms", "1.2 s"), not the "—" placeholder.
    expect(durationDd?.textContent?.trim()).toMatch(/^\d+(?:\.\d+)?\s*(ms|s)$/);
  });

  it("hides hidden output ports from preview/output rendering", async () => {
    const executor = async () => ({ output: 42, debug: 7 });
    function UiHarness() {
      const editor = useWorkflowEditor({
        catalog: CATALOG,
        executor,
      });
      return (
        <>
          <button type="button" onClick={() => editor.addNode("producer")}>add producer</button>
          <button type="button" onClick={() => editor.runOnce()}>run workflow</button>
          <WorkflowInspector editor={editor} />
        </>
      );
    }
    render(<UiHarness />);
    fireEvent.click(screen.getByText("add producer"));
    fireEvent.click(screen.getByText("run workflow"));
    await waitFor(() => expect(screen.getByLabelText("Output output").textContent).toBe("42"));

    // Both ports are visible initially.
    expect(screen.getByRole("option", { name: "output" })).toBeTruthy();

    // Hide the output port.
    const toggle = screen.getByRole("checkbox", { name: "output visibility output" });
    fireEvent.click(toggle);

    // Hidden port should no longer be selectable in preview / rendered in outputs.
    expect(screen.queryByRole("option", { name: "output" })).toBeNull();
    expect(screen.queryByLabelText("Output output")).toBeNull();
  });

  it("applies settings.previewMaxPoints to output preview sampling", async () => {
    const ROWS_CATALOG: NodeManifest[] = [
      {
        name: "rows",
        category: "Input",
        description: "Rows",
        inputs: [],
        outputs: [{ name: "output", type: "JSON", optional: false, description: "" }],
        params: [],
        source: { kind: "Curated" },
      },
    ];
    const executor = async () => ({ output: Array.from({ length: 10 }, (_, i) => ({ i })) });
    function SettingsHarness() {
      const editor = useWorkflowEditor({
        catalog: ROWS_CATALOG,
        executor,
      });
      return (
        <>
          <button type="button" onClick={() => editor.addNode("rows")}>add rows</button>
          <button type="button" onClick={() => editor.runOnce()}>run workflow</button>
          <WorkflowInspector editor={editor} settings={{ previewMaxPoints: 2 }} />
        </>
      );
    }
    render(<SettingsHarness />);
    fireEvent.click(screen.getByText("add rows"));
    fireEvent.click(screen.getByText("run workflow"));
    await waitFor(() => expect(screen.getByText(/PREVIEW_TOO_LARGE/)).toBeTruthy());
    expect(screen.getByText(/showing 2 of 10 rows/)).toBeTruthy();
  });
});
