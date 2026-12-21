// Node-stdlib tests for the PWA icon generator (no image tooling needed):
//   node --test site/scripts/generate-icons.test.mjs
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { inflateSync } from "node:zlib";

import {
  ICON_FILES,
  drawIcon,
  encodePng,
  generateIcons,
  renderIconSvg,
} from "./generate-icons.mjs";

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Minimal PNG reader: dimensions plus the inflated raw scanline bytes. */
function readPng(buffer) {
  assert.deepEqual(buffer.subarray(0, 8), PNG_SIGNATURE, "PNG signature");
  let offset = 8;
  let width = 0;
  let height = 0;
  const idat = [];
  while (offset < buffer.length) {
    const length = buffer.readUInt32BE(offset);
    const type = buffer.subarray(offset + 4, offset + 8).toString("ascii");
    const data = buffer.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      assert.equal(data[8], 8, "bit depth");
      assert.equal(data[9], 6, "RGBA colour type");
    } else if (type === "IDAT") {
      idat.push(data);
    }
    offset += 12 + length;
    if (type === "IEND") {
      break;
    }
  }
  return { width, height, raw: inflateSync(Buffer.concat(idat)) };
}

test("generateIcons writes deterministic, valid PNGs and an SVG", (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), "icons-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const written = generateIcons(dir);
  assert.deepEqual(written, [...ICON_FILES.map((file) => file.name), "icon.svg"]);

  for (const file of ICON_FILES) {
    const buffer = readFileSync(path.join(dir, file.name));
    const png = readPng(buffer);
    assert.equal(png.width, file.size);
    assert.equal(png.height, file.size);
    assert.equal(png.raw.length, file.size * (1 + file.size * 4));
  }

  const first = readFileSync(path.join(dir, "icon-512.png"));
  generateIcons(dir);
  assert.deepEqual(readFileSync(path.join(dir, "icon-512.png")), first);
  assert.match(readFileSync(path.join(dir, "icon.svg"), "utf8"), /viewBox="0 0 512 512"/);
});

test("drawIcon is size-dependent and fully opaque", () => {
  const small = drawIcon(32);
  const large = drawIcon(64);
  assert.equal(small.length, 32 * 32 * 4);
  assert.equal(large.length, 64 * 64 * 4);
  assert.ok([...small].every((_, index) => index % 4 !== 3 || small[index] === 255));
  // Maskable icons keep the glyph inside the safe zone, so the border
  // stays background-coloured in both variants.
  for (const maskable of [false, true]) {
    const pixels = drawIcon(64, { maskable });
    const corner = (0 * 64 + 0) * 4;
    assert.deepEqual([...pixels.slice(corner, corner + 3)], [11, 18, 32]);
  }
});

test("encodePng rejects a pixel buffer that does not match its dimensions", () => {
  assert.throws(
    () => encodePng({ width: 2, height: 2, rgba: new Uint8Array(3) }),
    /expected 16/,
  );
  assert.throws(() => encodePng({ width: 0, height: 2, rgba: new Uint8Array(0) }), /dimensions/);
});

test("renderIconSvg is self-contained (no external references)", () => {
  const svg = renderIconSvg(192);
  assert.match(svg, /xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.doesNotMatch(svg, /https?:\/\/(?!www\.w3\.org)/);
});
