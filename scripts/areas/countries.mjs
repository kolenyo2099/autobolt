// Writes public/data/world.json, the outlines the page draws, and scripts/areas/countries.pgm, a map of country
// numbers in squares of 0.05 degrees with countries.json as its key, for naming the places of known photos.
//   node scripts/areas/countries.mjs <towns with country codes, [[name, code, lat, lng, ...]]>
// Natural Earth draws borders by who controls an area. Names follow the United Nations instead: Crimea belongs to
// Ukraine, Western Sahara is listed on its own, and the Golan Heights belong to Syria.
import { readFileSync, writeFileSync } from 'node:fs';
import { feature } from 'topojson-client';

const at = (p) => new URL(p, import.meta.url);
const topo = JSON.parse(readFileSync(at('../../node_modules/world-atlas/countries-50m.json')));
const list = topo.objects.countries.geometries;
const named = (n) => list.find((g) => g.properties.name === n);

// Crimea is a piece of its own in the outlines, so it can be moved as a whole
const russia = named('Russia'), ukraine = named('Ukraine');
const crimea = feature(topo, russia).geometry.coordinates.findIndex(([ring]) => ring.every(([x, y]) => x > 32 && x < 37 && y > 44 && y < 46.3));
if (crimea < 0) throw new Error('Crimea not found in the outlines');
const [piece] = russia.arcs.splice(crimea, 1);
if (ukraine.type === 'Polygon') Object.assign(ukraine, { type: 'MultiPolygon', arcs: [ukraine.arcs] });
ukraine.arcs.push(piece);
writeFileSync(at('../../public/data/world.json'), JSON.stringify(topo));

const W = 7200, H = 3600, S = 20;
let map = new Uint8Array(W * H);
const F = feature(topo, topo.objects.countries).features;
F.forEach((f, n) => {
  for (const rings of f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates) {
    const rows = new Map();
    for (const ring of rings) for (let i = 1; i < ring.length; i++) {
      const [x0, y0] = ring[i - 1], [x1, y1] = ring[i], lo = Math.min(y0, y1), hi = Math.max(y0, y1);
      if (y0 === y1) continue;
      for (let r = Math.max(0, Math.ceil((90 - hi) * S - 0.5)); r < H; r++) {
        const y = 90 - (r + 0.5) / S;
        if (y < lo) break;
        if (y >= hi) continue;
        if (!rows.has(r)) rows.set(r, []);
        rows.get(r).push(x0 + ((y - y0) / (y1 - y0)) * (x1 - x0));
      }
    }
    for (const [r, xs] of rows) {
      xs.sort((a, b) => a - b);
      for (let k = 0; k + 1 < xs.length; k += 2)
        for (let c = Math.max(0, Math.ceil((xs[k] + 180) * S - 0.5)); c < W && (c + 0.5) / S - 180 < xs[k + 1]; c++) map[r * W + c] = n + 1;
    }
  }
});
const number = (n) => F.findIndex((f) => f.properties.name === n) + 1;
const box = (from, to, lat0, lat1, lng0, lng1) => {
  for (let r = Math.floor((90 - lat1) * S); r < (90 - lat0) * S; r++)
    for (let c = Math.floor((lng0 + 180) * S); c < (lng1 + 180) * S; c++) if (map[r * W + c] === number(from)) map[r * W + c] = number(to);
};
box('Morocco', 'W. Sahara', 20.7, 27.67, -17.2, -8.6);
box('Israel', 'Syria', 32.7, 33.4, 35.6, 36);
// harbours and small islands count for the nearest country, up to about 60 km out
for (let g = 0; g < 11; g++) {
  const next = map.slice();
  for (let r = 1; r < H - 1; r++) for (let c = 0; c < W; c++) {
    const i = r * W + c;
    if (!map[i]) next[i] = map[r * W + ((c + W - 1) % W)] || map[r * W + ((c + 1) % W)] || map[i - W] || map[i + W];
  }
  map = next;
}

const hand = {
  'W. Sahara': 'EH', Somaliland: 'SO', 'N. Cyprus': 'CY', Kosovo: 'XK', Vatican: 'VA', Singapore: 'SG', Monaco: 'MC', Maldives: 'MV', Macao: 'MO', Barbados: 'BB', Tonga: 'TO', Kiribati: 'KI', Nauru: 'NR', Palau: 'PW',
  'Marshall Is.': 'MH', 'N. Mariana Is.': 'MP', 'American Samoa': 'AS', 'Cook Is.': 'CK', Niue: 'NU', 'Pitcairn Is.': 'PN', 'Wallis and Futuna Is.': 'WF', 'Norfolk Island': 'NF', 'Falkland Is.': 'FK', 'S. Geo. and the Is.': 'GS',
  'Saint Helena': 'SH', 'São Tomé and Principe': 'ST', 'Br. Indian Ocean Ter.': 'IO', Bermuda: 'BM', 'Cayman Is.': 'KY', 'Turks and Caicos Is.': 'TC', 'British Virgin Is.': 'VG', Anguilla: 'AI', Montserrat: 'MS', 'Antigua and Barb.': 'AG',
  'St. Kitts and Nevis': 'KN', 'Saint Lucia': 'LC', 'St. Vin. and Gren.': 'VC', 'St-Martin': 'MF', 'St-Barthélemy': 'BL', 'St. Pierre and Miquelon': 'PM', Jersey: 'JE', 'Isle of Man': 'IM', 'Faeroe Is.': 'FO', Åland: 'AX', Greenland: 'GL',
  'Fr. S. Antarctic Lands': 'TF', 'Heard I. and McDonald Is.': 'HM', 'Ashmore and Cartier Is.': 'AU', 'Indian Ocean Ter.': 'CX', 'Siachen Glacier': 'IN', Antarctica: 'AQ',
};
const votes = F.map(() => new Map());
for (const [, code, lat, lng] of JSON.parse(readFileSync(process.argv[2]))) {
  const v = map[Math.min(H - 1, Math.floor((90 - lat) * S)) * W + (Math.floor((lng + 180) * S) % W)];
  if (v) votes[v - 1].set(code, (votes[v - 1].get(code) ?? 0) + 1);
}
const says = new Intl.DisplayNames('en', { type: 'region' });
const short = { PS: 'Palestine', MM: 'Myanmar', CD: 'DR Congo', CG: 'Congo', CI: 'Ivory Coast', TR: 'Turkey', HK: 'Hong Kong', MO: 'Macao', CV: 'Cabo Verde', TL: 'Timor-Leste', XK: 'Kosovo', EH: 'Western Sahara', BA: 'Bosnia and Herzegovina', TT: 'Trinidad and Tobago' };
const codes = F.map((f, n) => hand[f.properties.name] ?? [...votes[n]].sort((a, b) => b[1] - a[1])[0]?.[0] ?? '');
const missing = F.filter((_, n) => !codes[n]).map((f) => f.properties.name);
if (missing.length) throw new Error(`no code for ${missing.join(', ')}`);
writeFileSync(at('countries.json'), JSON.stringify({ codes, names: Object.fromEntries([...new Set(codes)].sort().map((c) => [c, short[c] ?? says.of(c).replace(' & ', ' and ').replace('St. ', 'Saint ')])) }));
writeFileSync(at('countries.pgm'), Buffer.concat([Buffer.from(`P5 ${W} ${H} 255\n`), map]));
console.log(F.length, 'outlines,', new Set(codes).size, 'countries and territories');
