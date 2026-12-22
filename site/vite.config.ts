import path from "node:path";
import { fileURLToPath } from "node:url";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

import { pwaPlugin } from "./scripts/pwa-plugin.mjs";

const siteRoot = path.dirname(fileURLToPath(import.meta.url));

// GitHub Pages-ready build: a relative `base` keeps every asset resolvable
// when the built directory is served from a repository sub-path (the usual
// `https://<owner>.github.io/<repo>/` project-site shape) as well as from a
// domain root. The build output directory is `site/dist/` (see
// site/build.sh); .github/workflows/pages.yml deploys it to Pages.
export default defineConfig({
  base: "./",
  plugins: [react(), pwaPlugin()],
  resolve: {
    alias: {
      "@": path.resolve(siteRoot, "src"),
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    fs: {
      // docs/api-reference.md is imported ?raw so the offline docs inline
      // each export's inputs/output/notes; it lives at the repository root.
      allow: [path.resolve(siteRoot, "..")],
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
  test: {
    // Only the site's own TypeScript unit tests (scripts/*.test.mjs are
    // Node-stdlib tests run separately). Thread workers keep teardown
    // free of child-process signals.
    include: ["src/**/*.test.{ts,tsx}"],
    pool: "threads",
  },
});
