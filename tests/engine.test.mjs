// The parts that turn the model's vector into areas, places, countries and clues. Run with: pnpm test
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { decodeLand, density, distanceKm, GRID_H, GRID_W, massBefore, rankSquares, searchArea, squareAt, squareKm2, topPlaces } from '../src/engine/area.ts';
import { cellWeights, countryShares, halfToFloat, namePlace, readAreas, reweight, unit } from '../src/engine/locate.ts';
import { codesOf, findClues } from '../src/engine/clues.ts';

const file = (p) => new URL(`../public/${p}`, import.meta.url);
const bytes = (p) => { const b = readFileSync(file(p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const land = decodeLand(new Uint8Array(bytes('data/land.bin')));
const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not within ${tol} of ${b}`);
const cells = (list) => ({ n: list.length, ll: Float32Array.from(list.flatMap(([lat, lng]) => [lat, lng])), r: Float32Array.from(list.map(([, , r]) => r ?? 30)) });

test('the land grid has the right size and knows land from sea', () => {
  let km2 = 0;
  for (let r = 0; r < GRID_H; r++) for (let c = 0; c < GRID_W; c++) if (land[r * GRID_W + c]) km2 += squareKm2(r);
  close(km2 / 1e6, 147, 4, 'land area in million km²');
  for (const [name, lat, lng, is] of [['Kyiv', 50.45, 30.52, 1], ['Aleppo', 36.2, 37.16, 1], ['Khartoum', 15.5, 32.56, 1], ['mid-Atlantic', 30, -40, 0], ['Suva', -18.14, 178.44, 1]])
    assert.equal(land[squareAt(lat, lng)], is, name);
});

test('distances', () => {
  close(distanceKm(52.52, 13.405, 48.857, 2.352), 878, 3, 'Berlin to Paris');
  close(distanceKm(0, 179.5, 0, -179.5), 111.2, 0.5, 'across the date line');
});

test('the weight on land adds up to one, also at a coast and across the date line', () => {
  for (const place of [[50, 30], [41.2, -8.6], [-17.8, 178], [66, -179.9], [78, 16]]) {
    const d = density([1], cells([place]), land, 60);
    let sum = 0;
    for (let s = 0; s < d.length; s++) if (land[s]) sum += d[s] * squareKm2(Math.floor(s / GRID_W));
    close(sum, 1, 1e-3, `weight around ${place}`);
  }
});

test('a larger share of the weight needs a larger area, and the area is the smallest one that holds it', () => {
  const d = density([0.7, 0.3], cells([[50, 30, 50], [15, 32, 50]]), land, 60);
  const ranked = rankSquares(d, land);
  const [half, most, all] = [0.5, 0.8, 0.99].map((m) => searchArea(d, ranked, m));
  assert.ok(half.km2 < most.km2 && most.km2 < all.km2);
  // a round bell curve holds half its weight within 1.177 widths
  close(half.km2, areaOf(0.7, 0.5, Math.hypot(60, 50)), 9000, 'area of the first half');
  assert.ok(massBefore(d, ranked, land, 50, 30) < 0.02);
  assert.equal(massBefore(d, ranked, land, -25, 133), 1);
});
/** Area of a bell curve with weight `w` that holds `mass` in total, while the lighter one stays below its edge. */
const areaOf = (w, mass, h) => 2 * Math.PI * h * h * -Math.log(1 - mass / w);

test('a place just off the coast counts as the nearest land', () => {
  const d = density([1], cells([[41.2, -8.6, 30]]), land, 60);
  assert.ok(massBefore(d, rankSquares(d, land), land, 41.15, -8.85) < 0.6);
});

test('places: nearby cells count together and each cell only once', () => {
  const c = cells([[50, 30], [50.3, 30.4], [15, 32], [-33, 151]]);
  const places = topPlaces([0.3, 0.25, 0.35, 0.1], c);
  assert.equal(places.length, 3);
  close(places[0].share, 0.55, 1e-6, 'two cells near Kyiv');
  close(places.reduce((s, p) => s + p.share, 0), 1, 1e-6, 'all shares');
});

const small = {
  dim: 2, hidden: 2, out: 2, cells: cells([[50, 30], [36, 37], [36.5, 36.5]]), spreadKm: 60, levels: {},
  countries: [[['UA', 1]], [['SY', 1]], [['SY', 0.4], ['TR', 0.6]]], regions: ['Kyiv', 'Aleppo', 'Hatay'], names: { UA: 'Ukraine', SY: 'Syria', TR: 'Turkey' },
};

test('countries and clues change the same weights', () => {
  const p = Float32Array.from([0.5, 0.3, 0.2]);
  const shares = Object.fromEntries(countryShares(p, small).map((c) => [c.code, c.share]));
  close(shares.UA, 0.5, 1e-6, 'Ukraine');
  close(shares.SY, 0.38, 1e-6, 'Syria');
  const only = reweight(p, small, (c) => (c === 'SY' ? 1 : 0));
  assert.equal(only[0], 0);
  close(only[1] + only[2], 1, 1e-6, 'all of it in Syria');
  assert.equal(reweight(p, small, () => 0), null);
});

test('a place gets the name of the country its weight lies in and of a larger town nearby', () => {
  const p = Float32Array.from([0, 1, 0]);
  const towns = [['Idlib', 'SY', 35.93, 36.63, 98, 0], ['Aleppo', 'SY', 36.2, 37.16, 1602, 0], ['Kilis', 'TR', 36.72, 37.12, 74, 0]];
  const n = namePlace(topPlaces(p, small.cells)[0], p, small, towns);
  assert.deepEqual([n.country, n.region, n.near], ['Syria', 'Aleppo', 'Aleppo']);
});

test('half-precision numbers and unit vectors', () => {
  assert.deepEqual([...halfToFloat(Uint16Array.from([0x3c00, 0xc000, 0x3555, 0]))].map((v) => Number(v.toFixed(4))), [1, -2, 0.3333, 0]);
  close(unit([3, 4])[0], 0.6, 1e-6, 'unit');
});

test('clues match whole country names, never parts of them', () => {
  const names = { NE: 'Niger', NG: 'Nigeria', OM: 'Oman', RO: 'Romania', GN: 'Guinea', PG: 'Papua New Guinea', GB: 'United Kingdom', US: 'United States', CD: 'DR Congo', CG: 'Congo', KP: 'North Korea', KR: 'South Korea' };
  assert.deepEqual(codesOf(['Niger'], names), ['NE']);
  assert.deepEqual(codesOf(['Oman', 'Guinea'], names).sort(), ['GN', 'OM']);
  assert.deepEqual(codesOf(['USA', 'UK', 'Democratic Republic of the Congo'], names).sort(), ['CD', 'GB', 'US']);
});

test('clue look-up on the real tables', () => {
  const tables = JSON.parse(readFileSync(file('data/clues_tables.json')));
  const { names } = readAreas(bytes('models/areas.bin'), bytes('models/places.bin'));
  assert.deepEqual(findClues('+380 44 123 45 67', tables, names)[0].codes, ['UA']);
  assert.deepEqual(findClues('+81', tables, names)[0].codes, ['JP']);
  const left = findClues('left', tables, names)[0].codes;
  assert.ok(left.includes('JP') && left.includes('GB') && !left.includes('DE'));
  assert.ok(findClues('06', tables, names).some((c) => c.title.includes('Turkey') && c.codes.join() === 'TR'));
  assert.deepEqual(findClues('nothing like this', tables, names), []);
});

test('the shipped areas file is complete', () => {
  const a = readAreas(bytes('models/areas.bin'), bytes('models/places.bin'));
  assert.equal(a.countries.length, a.cells.n);
  assert.equal(a.head.length, (a.cells.n - a.old.n) * a.out);
  assert.equal(a.oldHead.length, a.old.n * a.dim);
  for (const l of [a.levels.small, a.levels.large]) {
    assert.deepEqual(l.map((x) => x.of10), [5, 8, 9]);
    assert.ok(l[0].mass < l[1].mass && l[1].mass < l[2].mass && l[2].mass < 1);
  }
  for (const list of a.countries) for (const [code] of list) assert.ok(a.names[code], `no name for ${code}`);
});

test('the page weighs the areas as the training did', () => {
  const a = readAreas(bytes('models/areas.bin'), bytes('models/places.bin'));
  for (const { vector, cells: top, shares } of JSON.parse(readFileSync(new URL('weights.json', import.meta.url)))) {
    const raw = Buffer.from(vector, 'base64');
    const p = cellWeights(halfToFloat(new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length))), a);
    close(p.reduce((s, v) => s + v, 0), 1, 1e-3, 'all weights');
    top.forEach((c, i) => close(p[c], shares[i], 0.002, `area ${c}`));
  }
});
