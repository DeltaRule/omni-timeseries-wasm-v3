// Shared help state for contextual doc links: InfoTips anywhere in the page
// can open a specific entry in the HelpCenter's docs browser without prop
// drilling. HelpCenter reads the same controller, so a tooltip link and a
// tutorial's "Docs" button land in exactly the same place.
import { createContext, useContext, type ReactNode } from "react";

export type HelpView = "tutorials" | "docs" | "examples";

export interface DocsFocusRequest {
  id: string;
  /** Bumped on every request so re-opening the same entry still works. */
  nonce: number;
}

export interface HelpController {
  /** Switch the help centre to the docs view and focus one entry. */
  openDoc: (id: string) => void;
}

const HelpContext = createContext<HelpController | null>(null);

export function HelpProvider({
  value,
  children,
}: {
  value: HelpController;
  children: ReactNode;
}) {
  return <HelpContext.Provider value={value}>{children}</HelpContext.Provider>;
}

/** The help controller, or null when rendered outside the provider (tests). */
export function useHelp(): HelpController | null {
  return useContext(HelpContext);
}
