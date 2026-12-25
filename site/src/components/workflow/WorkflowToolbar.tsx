// Workflow toolbar: global Live/Pause, run-once, history, clipboard and
// viewport controls. Every control is a real button with an ARIA label.

import type { ReactNode } from "react";
import {
  Copy,
  CopyPlus,
  ClipboardPaste,
  Maximize,
  Play,
  Power,
  Redo2,
  Trash2,
  Undo2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useReactFlow, useViewport } from "@xyflow/react";

import type { WorkflowEditor } from "@/lib/workflow/use-workflow-editor";

function ToolButton({
  label,
  onClick,
  disabled = false,
  pressed,
  busy,
  children,
  tone = "neutral",
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  pressed?: boolean;
  busy?: boolean;
  children: ReactNode;
  tone?: "neutral" | "danger" | "live";
}) {
  const toneClass =
    tone === "danger"
      ? "text-red-700 hover:bg-red-50"
      : tone === "live" && pressed
        ? "bg-emerald-600 text-white hover:bg-emerald-700"
        : "text-slate-700 hover:bg-slate-100";
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      aria-pressed={pressed}
      aria-busy={busy === undefined ? undefined : busy}
      title={label}
      className={`inline-flex h-7 items-center gap-1 rounded border border-transparent px-1.5 text-[11px] font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:cursor-not-allowed disabled:opacity-40 ${toneClass}`}
    >
      {children}
    </button>
  );
}

function Divider() {
  return <span className="mx-1 h-5 w-px bg-slate-200" aria-hidden />;
}

export function WorkflowToolbar({
  editor,
  reduceMotion = false,
}: {
  editor: WorkflowEditor;
  reduceMotion?: boolean;
}) {
  const { zoomIn, zoomOut, fitView } = useReactFlow();
  const { zoom } = useViewport();
  return (
    <div
      className="flex flex-wrap items-center gap-0.5 rounded-lg border border-slate-200 bg-white px-1.5 py-1"
      role="toolbar"
      aria-label="Workflow toolbar"
    >
      <ToolButton
        label={editor.live ? "Pause live updates" : "Start live updates"}
        onClick={editor.toggleLive}
        pressed={editor.live}
        tone="live"
      >
        <Power className="h-3.5 w-3.5" aria-hidden />
        {editor.live ? "Live" : "Paused"}
      </ToolButton>
      <ToolButton
        label="Run workflow once"
        onClick={editor.runOnce}
        busy={editor.running}
      >
        <Play className="h-3.5 w-3.5" aria-hidden />
        Run
      </ToolButton>
      <Divider />
      <ToolButton
        label="Undo (Ctrl/Cmd+Z)"
        onClick={editor.undo}
        disabled={!editor.canUndo}
      >
        <Undo2 className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <ToolButton
        label="Redo (Ctrl/Cmd+Shift+Z or Ctrl/Cmd+Y)"
        onClick={editor.redo}
        disabled={!editor.canRedo}
      >
        <Redo2 className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <Divider />
      <ToolButton
        label="Copy selection (Ctrl/Cmd+C)"
        onClick={editor.copySelection}
        disabled={editor.selectedNodeIds.length === 0 && editor.selectedEdgeIds.length === 0}
      >
        <Copy className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <ToolButton
        label="Paste (Ctrl/Cmd+V)"
        onClick={editor.paste}
        disabled={!editor.canPaste}
      >
        <ClipboardPaste className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <ToolButton
        label="Duplicate selection (Ctrl/Cmd+D)"
        onClick={editor.duplicate}
        disabled={editor.selectedNodeIds.length === 0 && editor.selectedEdgeIds.length === 0}
      >
        <CopyPlus className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <ToolButton
        label="Delete selection (Delete or Backspace)"
        onClick={editor.deleteSelection}
        disabled={editor.selectedNodeIds.length === 0 && editor.selectedEdgeIds.length === 0}
        tone="danger"
      >
        <Trash2 className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <Divider />
      <ToolButton label="Zoom out" onClick={() => void zoomOut()}>
        <ZoomOut className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <span
        className="min-w-10 text-center text-[10px] font-medium tabular-nums text-slate-600"
        aria-label={`Zoom ${Math.round(zoom * 100)} percent`}
      >
        {Math.round(zoom * 100)}%
      </span>
      <ToolButton label="Zoom in" onClick={() => void zoomIn()}>
        <ZoomIn className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
      <ToolButton
        label="Fit view"
        onClick={() =>
          void fitView({ padding: 0.15, duration: reduceMotion ? 0 : 200 })
        }
      >
        <Maximize className="h-3.5 w-3.5" aria-hidden />
      </ToolButton>
    </div>
  );
}
