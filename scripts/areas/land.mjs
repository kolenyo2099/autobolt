// Writes public/data/land.bin: which quarter-degree squares of the world are land.
// A square counts as land when its middle lies in a Natural Earth 1:50m country, or when a photo of the
// training set or a listed town lies in it (that keeps small islands). Run-length coded, one byte pair per run.
//   node scripts/areas/land.mjs [points.f32]     points: lat, lng pairs as float32
import { readFileSync, writeFileSync } from 'node:fs';
import { feature } from 'topojson-client';

const W = 1440, H = 720, land = new Uint8Array(W * H);
const topo = JSON.parse(readFileSync(new URL('../../node_modules/world-atlas/land-50m.json', import.meta.url)));
const geo = feature(topo, topo.objects.land);
const polygons = (geo.features ?? [geo]).flatMap((f) => (f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates));
for (const rings of polygons) {
  const rows = new Map(); // row -> where the outline crosses the middle of the row
  for (const ring of rings) for (let i = 1; i < ring.length; i++) {
    const [x0, y0] = ring[i - 1], [x1, y1] = ring[i], lo = Math.min(y0, y1), hi = Math.max(y0, y1);
    for (let r = Math.max(0, Math.ceil((90 - hi) * 4 - 0.5)); r < H; r++) {
      const y = 90 - (r + 0.5) / 4;
      if (y < lo) break;
      if (y >= hi || y0 === y1) continue;
      if (!rows.has(r)) rows.set(r, []);
      rows.get(r).push(x0 + ((y - y0) / (y1 - y0)) * (x1 - x0));
    }
  }
  for (const [r, xs] of rows) {
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2)
      for (let c = Math.max(0, Math.ceil((xs[k] + 180) * 4 - 0.5)); c < W && (c + 0.5) / 4 - 180 < xs[k + 1]; c++) land[r * W + c] = 1;
  }
}
const mark = (lat, lng) => { land[Math.min(H - 1, Math.floor((90 - lat) * 4)) * W + (Math.floor((lng + 180) * 4) % W)] = 1; };
const inside = land.reduce((s, x) => s + x, 0);
if (process.argv[2]) { const b = readFileSync(process.argv[2]), p = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); for (let i = 0; i < p.length; i += 2) mark(p[i], p[i + 1]); }
for (const t of JSON.parse(readFileSync(new URL('../../public/data/towns.json', import.meta.url)))) mark(t[2], t[3]);
const runs = [];
for (let i = 0, v = 0; i < land.length; v ^= 1) { let n = 0; while (i < land.length && land[i] === v) { n++; i++; } runs.push(n); }
const out = new Uint32Array(runs), bytes = [];
for (let n of out) { do { bytes.push((n & 127) | (n > 127 ? 128 : 0)); n >>>= 7; } while (n); }
writeFileSync(new URL('../../public/data/land.bin', import.meta.url), Uint8Array.from(bytes));
let km2 = 0; land.forEach((v, i) => { if (v) km2 += (0.25 * 111.195) ** 2 * Math.cos(((90 - (Math.floor(i / W) + 0.5) / 4) * Math.PI) / 180); });
console.log(`${polygons.length} outlines, ${inside} land squares, ${land.reduce((s, x) => s + x, 0)} with islands, ${(km2 / 1e6).toFixed(1)} million km2, ${runs.length} runs, ${(bytes.length / 1000).toFixed(0)} KB`);
