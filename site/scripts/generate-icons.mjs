// Generate the PWA icon set into site/public/icons/ as build output
// (gitignored, like the prepared datasets):
//   icon.svg             scalable icon referenced by index.html
//   icon-192.png         manifest "any" icon
//   icon-512.png         manifest "any" icon
//   icon-maskable-512.png manifest "maskable" icon (extra safe-zone padding)
//
// Pure Node >= 20 standard library: a tiny RGBA canvas plus a real PNG
// encoder (IHDR/IDAT/IEND with zlib deflate and CRC-32), so no image
// tooling has to be installed and the bytes are deterministic.
import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_ICON_DIR = path.resolve(HERE, "..", "public", "icons");

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

export function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc = (CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8)) >>> 0;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const typeBytes = Buffer.from(type, "ascii");
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length, 0);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBytes, data])), 0);
  return Buffer.concat([length, typeBytes, data, crc]);
}

/**
 * Encode 8-bit RGBA pixels as a PNG. Throws when the pixel buffer does
 * not match the declared dimensions (a silently truncated icon is worse
 * than a failed build).
 */
export function encodePng({ width, height, rgba }) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new Error(`invalid PNG dimensions ${width}x${height}`);
  }
  if (rgba.length !== width * height * 4) {
    throw new Error(
      `RGBA buffer has ${rgba.length} bytes, expected ${width * height * 4} for ${width}x${height}`,
    );
  }
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0; // filter: none
    Buffer.from(rgba.buffer, rgba.byteOffset + y * stride, stride).copy(
      raw,
      y * (stride + 1) + 1,
    );
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // colour type: RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  return Buffer.concat([
    PNG_SIGNATURE,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", deflateSync(raw, { level: 9 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

function canvas(size) {
  return { size, pixels: new Uint8Array(size * size * 4) };
}

function setPixel(c, x, y, [r, g, b, a = 255]) {
  if (x < 0 || y < 0 || x >= c.size || y >= c.size) {
    return;
  }
  const offset = (y * c.size + x) * 4;
  c.pixels[offset] = r;
  c.pixels[offset + 1] = g;
  c.pixels[offset + 2] = b;
  c.pixels[offset + 3] = a;
}

function fillRect(c, x0, y0, x1, y1, colour) {
  for (let y = Math.round(y0); y < Math.round(y1); y += 1) {
    for (let x = Math.round(x0); x < Math.round(x1); x += 1) {
      setPixel(c, x, y, colour);
    }
  }
}

function disc(c, cx, cy, radius, colour) {
  const r2 = radius * radius;
  for (let y = Math.floor(cy - radius); y <= Math.ceil(cy + radius); y += 1) {
    for (let x = Math.floor(cx - radius); x <= Math.ceil(cx + radius); x += 1) {
      const dx = x + 0.5 - cx;
      const dy = y + 0.5 - cy;
      if (dx * dx + dy * dy <= r2) {
        setPixel(c, x, y, colour);
      }
    }
  }
}

function line(c, x0, y0, x1, y1, thickness, colour) {
  const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0)));
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    disc(c, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, thickness / 2, colour);
  }
}

const BACKGROUND = [11, 18, 32, 255];
const GRID = [30, 41, 59, 255];
const SKY = [56, 189, 248, 255];
const AMBER = [245, 158, 11, 255];
const WHITE = [248, 250, 252, 255];

/** Normalised plot points (x, y from the bottom) shared by PNG and SVG. */
export const ICON_POINTS = [
  [0, 0.62],
  [0.18, 0.5],
  [0.36, 0.66],
  [0.56, 0.34],
  [0.76, 0.44],
  [1, 0.12],
];

/** Deterministic RGBA pixels for one icon. */
export function drawIcon(size, { maskable = false } = {}) {
  const c = canvas(size);
  fillRect(c, 0, 0, size, size, BACKGROUND);
  const pad = size * (maskable ? 0.26 : 0.18);
  const width = size - pad * 2;
  const height = width;
  const top = pad;
  for (let i = 1; i < 4; i += 1) {
    const y = top + (height * i) / 4;
    fillRect(c, pad, y, pad + width, y + Math.max(1, size * 0.004), GRID);
  }
  const toPixel = ([x, y]) => [pad + x * width, top + (1 - y) * height];
  const points = ICON_POINTS.map(toPixel);
  for (let i = 1; i < points.length; i += 1) {
    line(c, ...points[i - 1], ...points[i], size * 0.045, SKY);
  }
  for (const [x, y] of points) {
    disc(c, x, y, size * 0.032, WHITE);
  }
  // A shorter amber trend under the main line adds the "two series"
  // read at small sizes without clutter.
  const amber = [
    [0, 0.34],
    [0.3, 0.26],
    [0.6, 0.3],
    [1, 0.18],
  ].map(toPixel);
  for (let i = 1; i < amber.length; i += 1) {
    line(c, ...amber[i - 1], ...amber[i], size * 0.02, AMBER);
  }
  return c.pixels;
}

/** SVG twin of the PNG icon (same plot geometry, vector-friendly). */
export function renderIconSvg(size = 512) {
  const pad = size * 0.18;
  const width = size - pad * 2;
  const height = width;
  const top = pad;
  const toPixel = ([x, y]) => [pad + x * width, top + (1 - y) * height];
  const points = ICON_POINTS.map(toPixel)
    .map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`)
    .join(" ");
  const amber = [
    [0, 0.34],
    [0.3, 0.26],
    [0.6, 0.3],
    [1, 0.18],
  ]
    .map(toPixel)
    .map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`)
    .join(" ");
  const grid = [1, 2, 3]
    .map((i) => {
      const y = (top + (height * i) / 4).toFixed(1);
      return `<line x1="${pad}" y1="${y}" x2="${pad + width}" y2="${y}" stroke="#1e293b" stroke-width="${Math.max(1, size * 0.004)}"/>`;
    })
    .join("\n  ");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" role="img" aria-label="Time-series WASM explorer">
  <rect width="${size}" height="${size}" fill="#0b1220"/>
  ${grid}
  <polyline points="${amber}" fill="none" stroke="#f59e0b" stroke-width="${(size * 0.02).toFixed(1)}" stroke-linecap="round" stroke-linejoin="round"/>
  <polyline points="${points}" fill="none" stroke="#38bdf8" stroke-width="${(size * 0.045).toFixed(1)}" stroke-linecap="round" stroke-linejoin="round"/>
  ${ICON_POINTS.map(toPixel)
    .map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(size * 0.032).toFixed(1)}" fill="#f8fafc"/>`)
    .join("\n  ")}
</svg>
`;
}

export const ICON_FILES = [
  { name: "icon-192.png", size: 192, maskable: false },
  { name: "icon-512.png", size: 512, maskable: false },
  { name: "icon-maskable-512.png", size: 512, maskable: true },
];

/** Write the whole icon set into `outDir`; returns the written file names. */
export function generateIcons(outDir = DEFAULT_ICON_DIR) {
  mkdirSync(outDir, { recursive: true });
  const written = [];
  for (const file of ICON_FILES) {
    const png = encodePng({
      width: file.size,
      height: file.size,
      rgba: drawIcon(file.size, { maskable: file.maskable }),
    });
    writeFileSync(path.join(outDir, file.name), png);
    written.push(file.name);
  }
  writeFileSync(path.join(outDir, "icon.svg"), renderIconSvg());
  written.push("icon.svg");
  return written;
}

const isEntryPoint =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntryPoint) {
  const written = generateIcons();
  console.log(`generate-icons: wrote ${written.join(", ")} into site/public/icons/`);
}
