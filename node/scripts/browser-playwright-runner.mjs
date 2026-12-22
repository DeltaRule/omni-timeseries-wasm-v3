// Real-browser parity runner (optional).
//
// Serves the package over a local HTTP origin and runs the canonical
// multi-series fixture in Chromium through Playwright. The parent test
// compares its canonical output with the Node worker_threads run. When
// Playwright or its browser binary is unavailable the runner exits 3
// with a clear message, and the parity test skips instead of pretending
// a Node vm realm is a browser.
//
// Setup: npm install (playwright is a devDependency), then
//        npx playwright install chromium
//
// Usage: node scripts/browser-playwright-runner.mjs <workflow.json> <input.csv>

import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PACKAGE_ROOT = path.resolve(HERE, '..');
const [workflowFile, inputFile] = process.argv.slice(2);
if (!workflowFile || !inputFile) {
  console.error('usage: browser-playwright-runner.mjs <workflow.json> <input.csv>');
  process.exit(2);
}

const require = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = require('playwright'));
} catch {
  console.error('playwright is not installed; run `npm install` in node/ and `npx playwright install chromium`');
  process.exit(3);
}
if (!existsSync(chromium.executablePath())) {
  console.error('the Playwright Chromium binary is not installed; run `npx playwright install chromium`');
  process.exit(3);
}

const workflowText = readFileSync(workflowFile, 'utf8');
const inputText = readFileSync(inputFile, 'utf8');
const embedded = (text) => JSON.stringify(text).replace(/</g, '\\u003c');
const html = `<!doctype html>
<html>
  <body>
    <script type="application/json" id="workflow">${embedded(workflowText)}</script>
    <script type="application/json" id="input">${embedded(inputText)}</script>
    <script type="module" src="/scripts/browser-page-entry.mjs"></script>
  </body>
</html>`;

const MIME = {
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.json': 'application/json',
  '.html': 'text/html',
  '.csv': 'text/csv',
  '.tsv': 'text/tab-separated-values',
  '.wasm': 'application/wasm',
};

const server = createServer((request, response) => {
  const pathname = decodeURIComponent(new URL(request.url, 'http://127.0.0.1').pathname);
  if (pathname === '/') {
    response.setHeader('content-type', 'text/html; charset=utf-8');
    response.end(html);
    return;
  }
  const file = path.resolve(PACKAGE_ROOT, `.${pathname}`);
  if (!file.startsWith(`${PACKAGE_ROOT}${path.sep}`)) {
    response.statusCode = 403;
    response.end('forbidden');
    return;
  }
  let body;
  try {
    body = readFileSync(file);
  } catch {
    response.statusCode = 404;
    response.end('not found');
    return;
  }
  response.setHeader('content-type', MIME[path.extname(file)] ?? 'application/octet-stream');
  response.end(body);
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
let browser;
let exitCode = 0;
try {
  try {
    browser = await chromium.launch();
  } catch (error) {
    // The binary exists but cannot start here (missing shared libraries,
    // sandbox restrictions, ...): this is an unavailable environment, so
    // the parity test skips instead of failing.
    console.error(`could not launch Chromium: ${error.message}`);
    exitCode = 3;
  }
  if (browser) {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(`http://127.0.0.1:${port}/`);
    await page.waitForFunction(() => window.__result !== undefined || window.__error !== undefined, null, {
      timeout: 60_000,
    });
    const outcome = await page.evaluate(() => window.__result ?? { error: window.__error });
    if (outcome.error !== undefined || pageErrors.length > 0) {
      console.error(outcome.error ?? pageErrors.join('\n'));
      exitCode = 1;
    } else {
      process.stdout.write(JSON.stringify(outcome));
    }
  }
} finally {
  await browser?.close();
  await new Promise((resolve) => server.close(resolve));
}
process.exit(exitCode);
