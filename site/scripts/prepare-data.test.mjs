// Node-stdlib tests for prepare-data (no npm install needed):
// node --test site/scripts/prepare-data.test.mjs
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { prepareData, removeStaleDatasets } from "./prepare-data.mjs";

function fakeRepo(t) {
  const root = mkdtempSync(path.join(tmpdir(), "prepare-data-test-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const repoRoot = path.join(root, "repo");
  const siteRoot = path.join(root, "site");
  const fixtures = path.join(repoRoot, "verification", "fixtures");
  mkdirSync(fixtures, { recursive: true });
  mkdirSync(path.join(siteRoot, "public", "data"), { recursive: true });
  writeFileSync(path.join(repoRoot, "LICENSE"), "license\n");
  writeFileSync(path.join(repoRoot, "NOTICE"), "notice\n");
  const addFixture = (id) => {
    writeFileSync(
      path.join(fixtures, `${id}.json`),
      JSON.stringify({ dataset: { id, title: id, units: "u" } }),
    );
    writeFileSync(path.join(fixtures, `${id}.csv`), "timestamp_ms,value\n0,1\n");
  };
  return { repoRoot, siteRoot, fixtures, addFixture };
}

test("prepareData removes stale generated CSVs before copying the current set", (t) => {
  const { repoRoot, siteRoot, addFixture } = fakeRepo(t);
  addFixture("alpha");
  addFixture("beta");
  const dataDir = path.join(siteRoot, "public", "data");
  // A stale CSV from an earlier fixture set (plus a stray file):
  // neither may survive into the next build/dist.
  writeFileSync(path.join(dataDir, "removed_fixture.csv"), "stale\n");
  writeFileSync(path.join(dataDir, "stray.txt"), "stale\n");

  const datasets = prepareData(siteRoot, repoRoot);
  assert.deepEqual(
    datasets.map((d) => d.id),
    ["alpha", "beta"],
  );
  assert.equal(existsSync(path.join(dataDir, "removed_fixture.csv")), false);
  assert.equal(existsSync(path.join(dataDir, "stray.txt")), false);
  assert.equal(existsSync(path.join(dataDir, "alpha.csv")), true);
  assert.equal(existsSync(path.join(dataDir, "beta.csv")), true);
  assert.deepEqual(
    JSON.parse(readFileSync(path.join(dataDir, "datasets.json"), "utf8")).map((d) => d.id),
    ["alpha", "beta"],
  );

  // Renaming/removing a fixture and rebuilding drops its CSV too.
  rmSync(path.join(repoRoot, "verification", "fixtures", "beta.csv"));
  rmSync(path.join(repoRoot, "verification", "fixtures", "beta.json"));
  prepareData(siteRoot, repoRoot);
  assert.equal(existsSync(path.join(dataDir, "beta.csv")), false);
  assert.equal(existsSync(path.join(dataDir, "alpha.csv")), true);
});

test("removeStaleDatasets is a no-op for a missing directory", (t) => {
  const { siteRoot } = fakeRepo(t);
  assert.deepEqual(removeStaleDatasets(path.join(siteRoot, "public", "nope")), []);
});

test("prepareData bundles the multi-column site example and the API reference", (t) => {
  const { repoRoot, siteRoot, addFixture } = fakeRepo(t);
  addFixture("alpha");
  const weather = path.join(siteRoot, "src", "lib", "fixtures");
  mkdirSync(weather, { recursive: true });
  writeFileSync(
    path.join(weather, "weather.csv"),
    "time,temperature_2m,relative_humidity_2m\n2024-01-01T00:00,5.0,87\n",
  );
  mkdirSync(path.join(repoRoot, "docs"), { recursive: true });
  writeFileSync(path.join(repoRoot, "docs", "api-reference.md"), "# API\n");
  writeFileSync(path.join(repoRoot, "docs", "parity-report.md"), "# Parity\n");

  const datasets = prepareData(siteRoot, repoRoot);
  assert.deepEqual(
    datasets.map((d) => d.id),
    ["alpha", "weather_hourly"],
  );
  const weatherEntry = datasets.find((d) => d.id === "weather_hourly");
  assert.equal(weatherEntry.title, "Hourly weather (multi-column)");
  assert.equal(
    existsSync(path.join(siteRoot, "public", "data", "weather_hourly.csv")),
    true,
  );
  assert.equal(
    readFileSync(path.join(siteRoot, "public", "api-reference.md"), "utf8"),
    "# API\n",
  );
  assert.equal(
    readFileSync(path.join(siteRoot, "public", "parity-report.md"), "utf8"),
    "# Parity\n",
  );
  // The manifest the page reads carries the extra example too.
  assert.deepEqual(
    JSON.parse(
      readFileSync(path.join(siteRoot, "public", "data", "datasets.json"), "utf8"),
    ).map((d) => d.id),
    ["alpha", "weather_hourly"],
  );
});
