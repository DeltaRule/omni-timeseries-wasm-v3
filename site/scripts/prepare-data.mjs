// Prepare the public assets Vite must copy into site/dist/:
//
//   * every existing verification fixture CSV
//     (verification/fixtures/*.csv) -> site/public/data/<id>.csv, plus a
//     generated site/public/data/datasets.json manifest (id, title,
//     units from each fixture's JSON) the dataset selector reads;
//   * the repository-root LICENSE and NOTICE -> site/public/, so the
//     built directory carries the crate licence and the bundled-dataset
//     attributions (the same files demo/build.sh copies into pkg/).
//
// The copies are build output (gitignored) regenerated from the
// canonical fixtures on every build — the fixtures remain the single
// source of truth and are never duplicated by hand. The generated
// data directory is cleared before copying, so a renamed/removed
// fixture cannot leave a stale CSV that Vite would ship forever.
// Node >= 20
// standard library only; run by the `predev`/`prebuild` npm hooks and
// by site/build.sh.
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const REPO_ROOT = path.resolve(SITE_ROOT, "..");
const FIXTURES_DIR = path.join(REPO_ROOT, "verification", "fixtures");
const DATA_DIR = path.join(SITE_ROOT, "public", "data");

/**
 * Extra examples that are not verification fixtures. The hourly weather
 * series is the site's own multi-column test fixture (used by the pipeline
 * and real-WASM suites); bundling it gives the gallery one example with
 * several numeric columns so the exogenous/multivariate path can be tried
 * end-to-end. Its provenance is the repository fixture itself, never
 * hand-copied data.
 */
export const SITE_EXAMPLES = [
  {
    id: "weather_hourly",
    file: "weather_hourly.csv",
    title: "Hourly weather (multi-column)",
    units: "°C, relative humidity %, wind km/h",
    source: path.join("src", "lib", "fixtures", "weather.csv"),
  },
];

export function collectDatasets(fixturesDir = FIXTURES_DIR) {
  const datasets = [];
  for (const name of readdirSync(fixturesDir).sort()) {
    if (!name.endsWith(".json")) {
      continue;
    }
    const manifest = JSON.parse(readFileSync(path.join(fixturesDir, name), "utf8"));
    const dataset = manifest.dataset ?? {};
    const id = dataset.id ?? name.replace(/\.json$/, "");
    const csvName = `${id}.csv`;
    if (!existsSync(path.join(fixturesDir, csvName))) {
      throw new Error(`fixture manifest ${name} has no matching ${csvName}`);
    }
    datasets.push({
      id,
      file: csvName,
      title: dataset.title ?? id,
      units: dataset.units ?? "",
    });
  }
  if (datasets.length === 0) {
    throw new Error(`no fixture manifests found in ${fixturesDir}`);
  }
  return datasets;
}

/**
 * Remove every regular file currently in the generated data
 * directory. The directory is build output regenerated from the
 * fixtures on every run, so a fixture that was renamed/removed
 * would otherwise leave its stale CSV behind forever — and Vite
 * would copy that stale file into every later `dist/` even though
 * `datasets.json` no longer lists it. Returns the removed names.
 */
export function removeStaleDatasets(dataDir) {
  if (!existsSync(dataDir)) {
    return [];
  }
  const removed = [];
  for (const name of readdirSync(dataDir).sort()) {
    rmSync(path.join(dataDir, name), { recursive: true, force: true });
    removed.push(name);
  }
  return removed;
}

export function prepareData(siteRoot = SITE_ROOT, repoRoot = REPO_ROOT) {
  const fixturesDir = path.join(repoRoot, "verification", "fixtures");
  const publicDir = path.join(siteRoot, "public");
  const dataDir = path.join(publicDir, "data");
  // Collect first (fails loudly on a broken fixture set), then
  // clear stale generated files before copying the current set.
  const datasets = collectDatasets(fixturesDir);
  mkdirSync(dataDir, { recursive: true });
  removeStaleDatasets(dataDir);
  for (const dataset of datasets) {
    copyFileSync(
      path.join(fixturesDir, dataset.file),
      path.join(dataDir, dataset.file),
    );
  }
  // Site-local examples (not verification fixtures): copied only when the
  // source exists, so the Node tests can run against a minimal fake repo.
  for (const example of SITE_EXAMPLES) {
    const source = path.join(siteRoot, example.source);
    if (!existsSync(source)) {
      continue;
    }
    copyFileSync(source, path.join(dataDir, example.file));
    datasets.push({
      id: example.id,
      file: example.file,
      title: example.title,
      units: example.units,
    });
  }
  writeFileSync(
    path.join(dataDir, "datasets.json"),
    `${JSON.stringify(datasets, null, 2)}\n`,
    "utf8",
  );
  for (const name of ["LICENSE", "NOTICE"]) {
    copyFileSync(path.join(repoRoot, name), path.join(publicDir, name));
  }
  const apiReference = path.join(repoRoot, "docs", "api-reference.md");
  if (existsSync(apiReference)) {
    copyFileSync(apiReference, path.join(publicDir, "api-reference.md"));
  }
  const parityReport = path.join(repoRoot, "docs", "parity-report.md");
  if (existsSync(parityReport)) {
    copyFileSync(parityReport, path.join(publicDir, "parity-report.md"));
  }
  return datasets;
}

const isEntryPoint =
  process.argv[1] !== undefined &&
  fileURLToPath(import.meta.url) === path.resolve(process.argv[1]);

if (isEntryPoint) {
  const datasets = prepareData();
  console.log(
    `prepare-data: copied ${datasets.length} fixture dataset(s) into site/public/data/ (${datasets.map((d) => d.id).join(", ")})`,
  );
}
