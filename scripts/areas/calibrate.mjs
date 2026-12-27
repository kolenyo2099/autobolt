// Chooses how wide the areas have to be, on one half of the test photos, and checks them on the other half.
//   node scripts/areas/calibrate.mjs <folder> [--write]
// The folder is the one pack.py wrote: areas.raw.bin (its levels are still empty) and, per set of test photos,
// <set>.json ([{lat, lon, cc, group}]) and <set>.f32 (one vector per photo). Uses the page's own code.
// With --write: public/models/areas.bin and src/engine/tested.json.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { decodeLand, density, distanceKm, massBefore, rankSquares, squareKm2, topPlaces, GRID_W } from '../../src/engine/area.ts';
import { cellWeights, countryShares, readAreas } from '../../src/engine/locate.ts';

const dir = isMainThread ? process.argv[2] : workerData.dir;
const root = new URL('../../', import.meta.url);
const read = (p) => { const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const raw = read(`${dir}/areas.raw.bin`);
const setNames = readdirSync(dir).filter((f) => f.endsWith('.f32')).map((f) => f.replace('.f32', '')).sort();
const STEPS = 2000; // the size of the area is kept for this many shares of the weight

if (!isMainThread) {
  const areas = readAreas(raw);
  const land = decodeLand(new Uint8Array(read(new URL('public/data/land.bin', root))));
  let at = -1;
  for (const set of setNames) {
    const list = JSON.parse(readFileSync(`${dir}/${set}.json`, 'utf8'));
    const all = new Float32Array(read(`${dir}/${set}.f32`));
    for (let i = 0; i < Math.min(list.length, all.length / areas.dim); i++) {
      if (++at % workerData.of !== workerData.part) continue;
      const r = list[i];
      const p = cellWeights(all.subarray(i * areas.dim, (i + 1) * areas.dim), areas);
      const d = density(p, areas.cells, land, areas.spreadKm);
      const ranked = rankSquares(d, land);
      const size = new Float32Array(STEPS + 1);
      let sum = 0;
      for (let s = 0, k = 0; s < ranked.squares.length; s++) {
        sum += squareKm2(Math.floor(ranked.squares[s] / GRID_W));
        while (k <= STEPS && ranked.cumulative[s] >= k / STEPS) size[k++] = sum;
      }
      const km = topPlaces(p, areas.cells).map((q) => distanceKm(r.lat, r.lon, q.lat, q.lng));
      parentPort.postMessage({ at, set, group: r.group, half: i % 2, score: massBefore(d, ranked, land, r.lat, r.lon), first: km[0], best: Math.min(...km), country: countryShares(p, areas)[0].code === r.cc, size });
    }
  }
} else {
  const n = Math.max(1, availableParallelism() - 1);
  const photos = [];
  await Promise.all(Array.from({ length: n }, (_, part) => new Promise((ok, no) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { dir, part, of: n } });
    w.on('message', (m) => photos.push(m)).on('error', no).on('exit', (c) => (c ? no(new Error(`worker ended with ${c}`)) : ok()));
  })));
  photos.sort((a, b) => a.at - b.at);

  const quantile = (xs, q) => xs.toSorted((a, b) => a - b)[Math.min(xs.length - 1, Math.ceil((xs.length + 1) * q) - 1)];
  const median = (xs) => quantile(xs, 0.5);
  const share = (xs, f) => Math.round((100 * xs.filter(f).length) / xs.length);

  // Split conformal prediction: the share of the weight that had to be shaded to reach the true place, on one half of
  // the photos. Every set counts the same, so that the larger one does not decide alone. Indoor photos are only
  // reported: the areas are meant for outdoor photos.
  const outdoor = setNames.filter((s) => s !== 'indoor');
  const half = (s, h) => photos.filter((p) => p.set === s && p.half === h);
  const least = Math.min(...outdoor.map((s) => half(s, 0).length));
  const learn = outdoor.flatMap((s) => half(s, 0).slice(0, least));
  const levels = [5, 8, 9].map((of10) => ({ of10, mass: Number(Math.min(0.9999, quantile(learn.map((p) => p.score), of10 / 10)).toFixed(4)) }));

  const check = outdoor.flatMap((s) => half(s, 1));
  const row = (name, ps) => ({
    name, photos: ps.length, country: share(ps, (p) => p.country), median: Math.round(median(ps.map((p) => p.first))),
    within200: share(ps, (p) => p.first <= 200), five: share(ps, (p) => p.best <= 200), held: levels.map((l) => share(ps, (p) => p.score <= l.mass)),
    km2: levels.map((l) => Number(median(ps.map((p) => p.size[Math.min(STEPS, Math.ceil(l.mass * STEPS))])).toPrecision(2))),
  });
  const table = [row('All', check), ...setNames.map((s) => row(s, half(s, 1))), ...[...new Set(check.map((p) => p.group))].sort().map((g) => row(g, check.filter((p) => p.group === g)))];
  console.log('shaded share of the weight:', levels.map((l) => `${l.of10} of 10: ${l.mass}`).join(', '));
  console.table(table.map(({ held, km2, ...r }) => ({ ...r, 'in 5/8/9': held.join(' / '), 'million km²': km2.map((v) => (v / 1e6).toFixed(2)).join(' / ') })));

  if (process.argv.includes('--write')) {
    const len = new DataView(raw).getUint32(0, true);
    const header = { ...JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, len))), levels };
    const text = new TextEncoder().encode(JSON.stringify(header));
    // for the page's "Where it is weak"
    const rare = Object.entries(header.known ?? {}).filter(([, n]) => n > 0 && n < 100).map(([c]) => header.names[c]).sort();
    const few = rare.length ? `It learned from fewer than 100 photos in ${rare.length} countries and territories: ${rare.join(', ')}.` : '';
    const body = new Uint8Array(raw, Math.ceil((4 + len) / 4) * 4);
    const out = new Uint8Array(Math.ceil((4 + text.length) / 4) * 4 + body.length);
    new DataView(out.buffer).setUint32(0, text.length, true);
    out.set(text, 4);
    out.set(body, out.length - body.length);
    writeFileSync(new URL('public/models/areas.bin', root), out);
    writeFileSync(new URL('src/engine/tested.json', root), JSON.stringify({ made: new Date().toISOString().slice(0, 10), calibrated: learn.length, few, ...table[0], groups: table.slice(1) }, null, 1) + '\n');
    console.log(`written: areas.bin ${(out.length / 1e6).toFixed(1)} MB`);
  }
}
