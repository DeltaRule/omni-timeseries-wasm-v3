// Keyboard shortcuts for the Workflow tab:
//   Delete / Backspace       delete selection
//   Ctrl/Cmd+Z               undo
//   Ctrl/Cmd+Shift+Z, Ctrl+Y  redo
//   Ctrl/Cmd+C / V / D       copy / paste / duplicate
// Shortcuts never fire while typing in an input, textarea, select or a
// contenteditable element.

import { useEffect } from "react";

import type { WorkflowEditor } from "@/lib/workflow/use-workflow-editor";

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  return (
    target.isContentEditable ||
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    tag === "OPTION"
  );
}

export function useWorkflowShortcuts(
  editor: WorkflowEditor,
  enabled = true,
): void {
  useEffect(() => {
    if (!enabled) {
      return;
    }
    const handler = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target) || event.defaultPrevented) {
        return;
      }
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      if (mod && key === "z") {
        event.preventDefault();
        if (event.shiftKey) {
          editor.redo();
        } else {
          editor.undo();
        }
        return;
      }
      if (mod && key === "y") {
        event.preventDefault();
        editor.redo();
        return;
      }
      if (mod && key === "c") {
        event.preventDefault();
        editor.copySelection();
        return;
      }
      if (mod && key === "v") {
        event.preventDefault();
        editor.paste();
        return;
      }
      if (mod && key === "d") {
        event.preventDefault();
        editor.duplicate();
        return;
      }
      if (
        !mod &&
        (key === "delete" || key === "backspace") &&
        (editor.selectedNodeIds.length > 0 || editor.selectedEdgeIds.length > 0)
      ) {
        event.preventDefault();
        editor.deleteSelection();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [editor, enabled]);
}
