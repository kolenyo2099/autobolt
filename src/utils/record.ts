import { makePins, mapLayers } from '../components/AreaMap';
import { MODEL, TESTED } from '../engine/models';
import { distanceKm } from '../engine/area';
import type { Town } from '../engine/locate';
import type { AppliedClue, ExifMetadata, Framing, Leads, RoiRect } from '../engine/types';
import { drawMap, fitView, type World } from '../map/draw';

export interface RecordInput {
  leads: Leads;
  name: string;
  size: { w: number; h: number };
  framing: Framing;
  box: RoiRect;
  mirrored: boolean;
  onlyName: string | null;
  clues: AppliedClue[];
  /** Only when the person has revealed it. */
  gps: ExifMetadata['gps'] | null;
}

export const pct = (p: number) => (p < 0.005 ? 'under 1%' : `${(p * 100).toFixed(p < 0.0995 ? 1 : 0)}%`);
/** Two significant figures: the area is not known better than that. */
export function km2(v: number): string {
  const r = Number(v.toPrecision(2));
  return r >= 1e6 ? `${(r / 1e6).toLocaleString('en')} million km²` : `${r.toLocaleString('en')} km²`;
}
/** One decimal is about 11 km, already finer than the model can be trusted. */
export const spot = (lat: number, lng: number) => `${lat.toFixed(1)}, ${lng.toFixed(1)}`;
export const FRAMING: Record<Framing, string> = { middle: 'the square in the middle of the photo', wide: 'three squares across the photo', box: 'a box drawn on the photo' };
const testedLine = ({ leads }: RecordInput) => {
  const t = TESTED[leads.model];
  return `Tested on ${t.photos.toLocaleString('en')} photos with known places. The first country was right for ${t.country}%, and the true place was within 200 km of one of the five places for ${t.five}%.`;
};

const settings = (r: RecordInput): Array<[string, string]> => [
  ['Photo', `${r.name}, ${r.size.w} × ${r.size.h} pixels${r.mirrored ? ', mirrored' : ''}`],
  ['Looked at', FRAMING[r.framing]],
  ...(r.onlyName ? [['Limited to', r.onlyName] as [string, string]] : []),
  ...r.clues.filter((c) => c.active).map((c) => ['Clue used', c.title] as [string, string]),
  ['Model', `${MODEL.name}, ${MODEL[r.leads.model].mb} MB`],
  ['Made', `${new Date().toISOString().slice(0, 16).replace('T', ' ')} UTC`],
];
const placeName = (p: Leads['places'][number]) => [p.region, p.country].filter(Boolean).join(', ') + (p.near ? `, near ${p.near}` : '');
const gpsLine = (r: RecordInput) =>
  r.gps ? `The position in the file (${r.gps.lat.toFixed(4)}, ${r.gps.lng.toFixed(4)}) is ${Math.round(distanceKm(r.gps.lat, r.gps.lng, r.leads.places[0].lat, r.leads.places[0].lng)).toLocaleString('en')} km from place 1.` : null;

export function asText(r: RecordInput): string {
  const { areas, places, countries } = r.leads;
  return [
    'AutoBolt: where to look for the place of a photo',
    '',
    ...settings(r).map(([k, v]) => `${k}: ${v}`),
    '',
    'Search area',
    ...areas.map((a) => `- ${km2(a.km2)}: held the true place for ${a.of10} of 10 test photos`),
    '',
    'Places to check first (share of the weight within 150 km)',
    ...places.map((p, i) => `${i + 1}. ${placeName(p)} (${spot(p.lat, p.lng)}): ${pct(p.share)}`),
    '',
    'Countries',
    ...countries.slice(0, 8).filter((c) => c.share >= 0.005).map((c) => `- ${c.name}: ${pct(c.share)}`),
    '',
    ...(gpsLine(r) ? [gpsLine(r)!, ''] : []),
    `${testedLine(r)} This is where to look, not where the photo was taken.`,
  ].join('\n');
}

function save(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
const stem = (name: string) => name.replace(/\.[a-z0-9]+$/i, '').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '').slice(0, 60) || 'photo';

export function saveNumbers(r: RecordInput): void {
  const round = (v: number, d: number) => Number(v.toFixed(d));
  const data = {
    tool: 'AutoBolt',
    ...Object.fromEntries(settings(r).filter(([k]) => k !== 'Clue used').map(([k, v]) => [k.toLowerCase().replace(' ', '_'), v])),
    clues_used: r.clues.filter((c) => c.active).map((c) => c.title),
    search_area: r.leads.areas.map((a) => ({ held_true_place_of_10_test_photos: a.of10, km2: Number(a.km2.toPrecision(3)) })),
    places: r.leads.places.map((p) => ({ lat: round(p.lat, 1), lng: round(p.lng, 1), region: p.region, country: p.country, near: p.near, share: round(p.share, 4) })),
    countries: r.leads.countries.filter((c) => c.share >= 0.001).map((c) => ({ code: c.code, name: c.name, share: round(c.share, 4) })),
    gps_in_file: r.gps ?? undefined,
    tested: TESTED[r.leads.model],
  };
  save(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }), `autobolt-${stem(r.name)}.json`);
}

/** One picture with the photo, the map and the numbers. */
export async function saveSheet(r: RecordInput, photo: ImageBitmap, world: World, towns: Town[]): Promise<void> {
  const W = 1600;
  const pad = 36;
  const { areas, places, countries, density } = r.leads;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  const css = getComputedStyle(document.documentElement);
  const v = (n: string) => css.getPropertyValue(n).trim();
  await document.fonts?.ready;
  const top = 92;
  const ph = 520;
  canvas.width = W;
  canvas.height = 1130;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, W, canvas.height);
  const text = (s: string, x: number, y: number, size = 17, weight = 400, color = v('--ink'), most = 9999) => {
    ctx.font = `${weight} ${size}px ${v('--sans')}`;
    ctx.fillStyle = color;
    ctx.fillText(s, x, y, most);
  };
  text('AutoBolt: where to look for the place of a photo', pad, 48, 26, 700);
  text(settings(r).map(([k, s]) => `${k}: ${s}`).join('   ·   '), pad, 76, 14, 400, v('--ink-2'), W - 2 * pad);

  const s = Math.min(560 / photo.width, ph / photo.height);
  const pw = photo.width * s;
  ctx.drawImage(photo, pad, top, pw, photo.height * s);
  if (r.framing === 'box') {
    ctx.strokeStyle = v('--lab');
    ctx.lineWidth = 3;
    ctx.strokeRect(pad + r.box.x * pw, top + r.box.y * photo.height * s, r.box.w * pw, r.box.h * photo.height * s);
  }
  const mw = W - 2 * pad - 584;
  const map = document.createElement('canvas');
  map.width = mw * 1.5;
  map.height = ph * 1.5;
  const { base, tints } = mapLayers(world, density, areas, places[0]?.lng ?? 0);
  const t = tints[Math.min(1, tints.length - 1)];
  drawMap(map.getContext('2d')!, mw, ph, 1.5, { world, base, view: fitView(t.box, mw, ph), tints, towns, pins: makePins(places, r.gps ?? null) });
  ctx.drawImage(map, pad + 584, top, mw, ph);
  ctx.strokeStyle = v('--hair');
  ctx.lineWidth = 1;
  ctx.strokeRect(pad + 584, top, mw, ph);

  let y = top + ph + 44;
  const cols = [pad, pad + 430, pad + 1130];
  text('Search area', cols[0], y, 19, 700);
  text('Places to check first', cols[1], y, 19, 700);
  text('Countries', cols[2], y, 19, 700);
  text('The true place was inside for', cols[0], y + 28, 15, 400, v('--ink-2'));
  text('Share of the weight within 150 km', cols[1], y + 28, 15, 400, v('--ink-2'));
  text('Share of the weight', cols[2], y + 28, 15, 400, v('--ink-2'));
  y += 62;
  areas.forEach((a, i) => {
    ctx.fillStyle = v('--land');
    ctx.fillRect(cols[0], y + i * 34 - 16, 22, 20);
    tints.slice(0, tints.length - i).forEach((q) => {
      ctx.fillStyle = q.color;
      ctx.fillRect(cols[0], y + i * 34 - 16, 22, 20);
    });
    text(`${a.of10} of 10 test photos`, cols[0] + 32, y + i * 34);
    text(km2(a.km2), cols[0] + 200, y + i * 34, 17, 600);
  });
  places.forEach((p, i) => {
    text(`${i + 1}`, cols[1], y + i * 34, 17, 700);
    text(placeName(p), cols[1] + 24, y + i * 34, 17, 400, v('--ink'), 440);
    text(spot(p.lat, p.lng), cols[1] + 480, y + i * 34, 15, 400, v('--ink-2'));
    text(pct(p.share), cols[1] + 590, y + i * 34, 17, 600);
  });
  countries.slice(0, 7).filter((c) => c.share >= 0.005).forEach((c, i) => {
    text(c.name, cols[2], y + i * 34, 17, 400, v('--ink'), 260);
    text(pct(c.share), cols[2] + 290, y + i * 34, 17, 600);
  });
  y += 34 * 7 + 12;
  if (gpsLine(r)) text(gpsLine(r)!, pad, (y += 4), 15), (y += 26);
  text(testedLine(r), pad, y, 15, 400, v('--ink-2'), W - 2 * pad);
  text('This is where to look, not where the photo was taken.', pad, y + 24, 15, 400, v('--ink-2'));
  const blob = await new Promise<Blob | null>((ok) => canvas.toBlob(ok, 'image/png'));
  if (blob) save(blob, `autobolt-${stem(r.name)}.png`);
}
