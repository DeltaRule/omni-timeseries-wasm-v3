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
// source of truth and are never duplicated by hand. Node >= 20
// standard library only; run by the `predev`/`prebuild` npm hooks and
// by site/build.sh.
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const REPO_ROOT = path.resolve(SITE_ROOT, "..");
const FIXTURES_DIR = path.join(REPO_ROOT, "verification", "fixtures");
const DATA_DIR = path.join(SITE_ROOT, "public", "data");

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

export function prepareData(siteRoot = SITE_ROOT, repoRoot = REPO_ROOT) {
  const fixturesDir = path.join(repoRoot, "verification", "fixtures");
  const publicDir = path.join(siteRoot, "public");
  const dataDir = path.join(publicDir, "data");
  mkdirSync(dataDir, { recursive: true });
  const datasets = collectDatasets(fixturesDir);
  for (const dataset of datasets) {
    copyFileSync(
      path.join(fixturesDir, dataset.file),
      path.join(dataDir, dataset.file),
    );
  }
  writeFileSync(
    path.join(dataDir, "datasets.json"),
    `${JSON.stringify(datasets, null, 2)}\n`,
    "utf8",
  );
  for (const name of ["LICENSE", "NOTICE"]) {
    copyFileSync(path.join(repoRoot, name), path.join(publicDir, name));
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
