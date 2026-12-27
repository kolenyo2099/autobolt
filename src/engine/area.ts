/**
 * From the model's scores to an area on the map.
 *
 * The model spreads its weight over a few thousand cells of the world. Here that weight becomes a density on land
 * (a quarter-degree grid), and the search area is the smallest piece of land that holds a given share of it. Which
 * share that has to be, so that the area holds the true place for 5, 8 or 9 of 10 photos, was measured on test
 * photos (scripts/areas/calibrate.mjs) and is stored with the cells. No browser features are used, so the same code
 * runs in the app, in the tests and in that measurement.
 */
export const GRID_W = 1440;
export const GRID_H = 720;
export const STEP = 0.25;
const KM = 111.195; // one degree of latitude

export interface Cells {
  n: number;
  /** Latitude and longitude of each cell's middle, in pairs. */
  ll: Float32Array;
  /** Typical distance of a cell's photos from its middle, in km. */
  r: Float32Array;
}

export interface Place {
  lat: number;
  lng: number;
  /** Share of the model's weight within PLACE_KM of here. */
  share: number;
  cells: number[];
}

export const PLACE_KM = 150;

export function distanceKm(lat1: number, lng1: number, lat2: number, lng2: number): number {
  const rad = Math.PI / 180;
  const a =
    Math.sin(((lat2 - lat1) * rad) / 2) ** 2 +
    Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(((lng2 - lng1) * rad) / 2) ** 2;
  return 12742 * Math.asin(Math.min(1, Math.sqrt(a)));
}

export function decodeLand(bytes: Uint8Array): Uint8Array {
  const land = new Uint8Array(GRID_W * GRID_H);
  let at = 0;
  let value = 0;
  for (let i = 0; i < bytes.length; value ^= 1) {
    let run = 0;
    let shift = 0;
    let b: number;
    do {
      b = bytes[i++];
      run |= (b & 127) << shift;
      shift += 7;
    } while (b & 128);
    if (value) land.fill(1, at, at + run);
    at += run;
  }
  return land;
}

export const squareKm2 = (row: number) => (STEP * KM) ** 2 * Math.cos(((90 - (row + 0.5) * STEP) * Math.PI) / 180);
export const squareAt = (lat: number, lng: number) =>
  Math.min(GRID_H - 1, Math.max(0, Math.floor((90 - lat) / STEP))) * GRID_W +
  (((Math.floor((lng + 180) / STEP) % GRID_W) + GRID_W) % GRID_W);

/**
 * Weight per km² for every square of the grid. Each cell spreads its share as a bell curve over the land around its
 * middle; `spreadKm` is the least width of that curve. Squares at sea also get a value, so that outlines run
 * smoothly to the coast, but only land counts towards the shares.
 */
export function density(p: ArrayLike<number>, cells: Cells, land: Uint8Array, spreadKm: number): Float32Array {
  const out = new Float32Array(GRID_W * GRID_H);
  const w: number[] = [];
  const at: number[] = [];
  for (let c = 0; c < cells.n; c++) {
    if (!(p[c] > 1e-5)) continue;
    const lat = cells.ll[2 * c];
    const lng = cells.ll[2 * c + 1];
    const h = Math.hypot(spreadKm, cells.r[c]);
    const reach = 3 * h;
    const r0 = Math.max(0, Math.floor((90 - lat - reach / KM) / STEP));
    const r1 = Math.min(GRID_H - 1, Math.ceil((90 - lat + reach / KM) / STEP));
    w.length = at.length = 0;
    let onLand = 0;
    for (let r = r0; r <= r1; r++) {
      const y = 90 - (r + 0.5) * STEP;
      const dy = (y - lat) * KM;
      const kx = KM * Math.max(0.02, Math.cos((((y + lat) / 2) * Math.PI) / 180));
      const half = Math.min(180, Math.sqrt(Math.max(0, reach * reach - dy * dy)) / kx);
      const area = squareKm2(r);
      for (let i = Math.ceil((lng - half + 180) / STEP - 0.5), end = (lng + half + 180) / STEP - 0.5; i <= end; i++) {
        const dx = ((i + 0.5) * STEP - 180 - lng) * kx;
        const k = Math.exp(-(dx * dx + dy * dy) / (2 * h * h));
        const s = r * GRID_W + (((i % GRID_W) + GRID_W) % GRID_W);
        w.push(k);
        at.push(s);
        if (land[s]) onLand += k * area;
      }
    }
    if (onLand > 0) for (let i = 0; i < w.length; i++) out[at[i]] += (p[c] * w[i]) / onLand;
  }
  return out;
}

export interface Ranked {
  /** Land squares with any weight, the densest first. */
  squares: Uint32Array;
  /** Share of the weight in the squares up to and including this one. */
  cumulative: Float32Array;
}

export function rankSquares(d: Float32Array, land: Uint8Array): Ranked {
  const list: number[] = [];
  for (let s = 0; s < d.length; s++) if (land[s] && d[s] > 0) list.push(s);
  const squares = Uint32Array.from(list).sort((a, b) => d[b] - d[a]);
  const cumulative = new Float32Array(squares.length);
  let sum = 0;
  for (let i = 0; i < squares.length; i++) {
    sum += d[squares[i]] * squareKm2(Math.floor(squares[i] / GRID_W));
    cumulative[i] = sum;
  }
  if (sum > 0) for (let i = 0; i < cumulative.length; i++) cumulative[i] /= sum;
  return { squares, cumulative };
}

export interface SearchArea {
  /** Weight per km² at the edge of the area. */
  edge: number;
  km2: number;
  squares: number;
}

/** The smallest piece of land that holds `mass` of the weight. */
export function searchArea(d: Float32Array, ranked: Ranked, mass: number): SearchArea {
  let km2 = 0;
  let i = 0;
  for (; i < ranked.squares.length; i++) {
    km2 += squareKm2(Math.floor(ranked.squares[i] / GRID_W));
    if (ranked.cumulative[i] >= mass) {
      i++;
      break;
    }
  }
  return { edge: i ? d[ranked.squares[i - 1]] : Infinity, km2, squares: i };
}

/** How much of the weight lies in denser squares than the one that holds this place: 0 is the best spot, 1 is outside. */
export function massBefore(d: Float32Array, ranked: Ranked, land: Uint8Array, lat: number, lng: number): number {
  let s = squareAt(lat, lng);
  if (!land[s]) {
    // a photo on a pier or a small island: take the nearest land square
    const row = Math.floor(s / GRID_W);
    let best = Infinity;
    for (let r = Math.max(0, row - 8); r <= Math.min(GRID_H - 1, row + 8); r++)
      for (let i = -12; i <= 12; i++) {
        const q = r * GRID_W + ((((s % GRID_W) + i) % GRID_W) + GRID_W) % GRID_W;
        const km = land[q] ? distanceKm(lat, lng, 90 - (r + 0.5) * STEP, ((q % GRID_W) + 0.5) * STEP - 180) : Infinity;
        if (km < best) {
          best = km;
          s = q;
        }
      }
  }
  if (!(d[s] > 0)) return 1;
  let lo = 0;
  let hi = ranked.squares.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (d[ranked.squares[mid]] > d[s]) lo = mid + 1;
    else hi = mid;
  }
  return lo ? ranked.cumulative[lo - 1] : 0;
}

/** The places to check first: the spots with the most weight within PLACE_KM, one after the other. */
export function topPlaces(p: ArrayLike<number>, cells: Cells, count = 5): Place[] {
  const left = new Map<number, number>();
  for (let c = 0; c < cells.n; c++) if (p[c] > 1e-4) left.set(c, p[c]);
  const places: Place[] = [];
  while (places.length < count && left.size) {
    const heavy = [...left].sort((a, b) => b[1] - a[1]).slice(0, 160).map(([c]) => c);
    let best: Place | null = null;
    for (const c of heavy) {
      const near: number[] = [];
      let share = 0;
      for (const [q, w] of left)
        if (distanceKm(cells.ll[2 * c], cells.ll[2 * c + 1], cells.ll[2 * q], cells.ll[2 * q + 1]) <= PLACE_KM) {
          near.push(q);
          share += w;
        }
      if (!best || share > best.share) best = { lat: cells.ll[2 * c], lng: cells.ll[2 * c + 1], share, cells: near };
    }
    if (!best || (places.length > 0 && best.share < 0.005)) break;
    let x = 0;
    let y = 0;
    let z = 0;
    for (const q of best.cells) {
      const a = (cells.ll[2 * q] * Math.PI) / 180;
      const o = (cells.ll[2 * q + 1] * Math.PI) / 180;
      const w = left.get(q)!;
      x += w * Math.cos(a) * Math.cos(o);
      y += w * Math.cos(a) * Math.sin(o);
      z += w * Math.sin(a);
      left.delete(q);
    }
    best.lat = (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI;
    best.lng = (Math.atan2(y, x) * 180) / Math.PI;
    places.push(best);
  }
  return places;
}
