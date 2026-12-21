import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "@/App";
import "@/index.css";
import { registerServiceWorker } from "@/pwa/register";

const rootElement = document.getElementById("root");
if (!rootElement) {
  throw new Error("missing #root element");
}

// The service worker is emitted only by the production build
// (site/scripts/pwa-plugin.mjs), so registration is production-only:
// dev keeps hot reload untouched and there is no sw.js to fetch.
if (import.meta.env.PROD) {
  registerServiceWorker();
}

createRoot(rootElement).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
