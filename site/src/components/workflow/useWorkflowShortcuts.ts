// Keyboard shortcuts for the Workflow tab:
//   Delete / Backspace       delete selection
//   Ctrl/Cmd+Z               undo
//   Ctrl/Cmd+Shift+Z, Ctrl+Y  redo
//   Ctrl/Cmd+C / V / D       copy / paste / duplicate
// Shortcuts never fire while typing in an input, textarea, select or a
// contenteditable element, outside this workflow editor's scope, or while
// text is selected (so the browser's native copy keeps working).

import { useEffect, type RefObject } from "react";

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

/**
 * Whether a key event belongs to the workflow editor.
 *
 * Focus falls back to `<body>` whenever the focused node/edge control is
 * deleted, so the document itself must stay in scope or Ctrl+Z could never
 * undo a keyboard delete. Elements outside the editor (another tab, the
 * header) are still excluded.
 */
function isInScope(target: EventTarget | null, scope: HTMLElement): boolean {
  if (!(target instanceof Node)) {
    // Synthetic window/document key events have no element target.
    return true;
  }
  if (target === document.body || target === document.documentElement) {
    return true;
  }
  return scope.contains(target);
}

export function useWorkflowShortcuts(
  editor: WorkflowEditor,
  enabled = true,
  scopeRef?: RefObject<HTMLElement | null>,
): void {
  useEffect(() => {
    if (!enabled) {
      return;
    }
    const handler = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target) || event.defaultPrevented) {
        return;
      }
      const scope = scopeRef?.current;
      if (scope && !isInScope(event.target, scope)) {
        return;
      }
      // A non-collapsed selection means the user is copying/reading text in
      // a log or error message; leave the native editing shortcuts alone.
      const textSelection = window.getSelection?.()?.toString() ?? "";
      if (textSelection.length > 0) {
        return;
      }
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      const hasSelection =
        editor.selectedNodeIds.length > 0 || editor.selectedEdgeIds.length > 0;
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
        if (!hasSelection) {
          return;
        }
        event.preventDefault();
        editor.copySelection();
        return;
      }
      if (mod && key === "v") {
        if (!editor.canPaste) {
          return;
        }
        event.preventDefault();
        editor.paste();
        return;
      }
      if (mod && key === "d") {
        if (!hasSelection) {
          return;
        }
        event.preventDefault();
        editor.duplicate();
        return;
      }
      if (
        !mod &&
        (key === "delete" || key === "backspace") &&
        hasSelection
      ) {
        event.preventDefault();
        editor.deleteSelection();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [editor, enabled, scopeRef]);
}
