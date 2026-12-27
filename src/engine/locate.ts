/**
 * From the image model's vector to weights over the cells, and from those to countries and named places.
 * Everything the page shows (area, places, countries) comes from this one set of weights, so it cannot disagree
 * with itself. No browser features are used; see area.ts.
 */
import { distanceKm, type Cells, type Place } from './area.ts';
import type { ModelSize } from './types.ts';

export interface Level {
  /** The area held the true place for this many of 10 photos. */
  of10: 5 | 8 | 9;
  /** Share of the model's weight the area has to hold for that. */
  mass: number;
}

export interface Areas {
  dim: number;
  cells: Cells;
  spreadKm: number;
  levels: Record<ModelSize, Level[]>;
  /** Per cell: country codes with their share of the cell's photos. */
  countries: Array<Array<[string, number]>>;
  /** Per cell: name of the region most of its photos were taken in. */
  regions: string[];
  names: Record<string, string>;
  hidden: number;
  out: number;
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
  head: Int8Array;
  scale: Float32Array;
  bias: Float32Array;
  /** The older areas, taught by others on more photos. They come after the new ones in `cells`. */
  old: { n: number; reach: number; t: number; g: number; c: number };
  oldHead: Int8Array;
  oldStep: Float32Array;
  trust: Float32Array;
  /** Middle of each cell on a globe of radius 1. */
  xyz: Float32Array;
}

export type Town = [name: string, country: string, lat: number, lng: number, thousands: number, capital: 0 | 1];

export interface NamedPlace {
  lat: number;
  lng: number;
  share: number;
  region: string;
  country: string;
  countryCode: string;
  near: string | null;
  nearKm: number;
}

export interface CountryShare {
  code: string;
  name: string;
  share: number;
}

export function halfToFloat(u16: Uint16Array): Float32Array {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const e = (h >> 10) & 31;
    const f = h & 1023;
    const v = e === 0 ? 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : Infinity) : 2 ** (e - 15) * (1 + f / 1024);
    out[i] = h & 0x8000 ? -v : v;
  }
  return out;
}

/**
 * The areas: the length of a JSON header, the header, then the arrays it lists (each aligned to 4 bytes). The places,
 * latitude and longitude, are a file of their own because they have another licence.
 */
export function readAreas(buf: ArrayBuffer, places: ArrayBuffer): Areas {
  const len = new DataView(buf).getUint32(0, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len)));
  const start = Math.ceil((4 + len) / 4) * 4;
  const part = (name: string) => {
    const [type, offset, length] = h.arrays[name] as [string, number, number];
    const at = start + offset;
    return type === 'f4' ? new Float32Array(buf, at, length) : type === 'i1' ? new Int8Array(buf, at, length) : halfToFloat(new Uint16Array(buf, at, length));
  };
  const ll = new Float32Array(places);
  const xyz = new Float32Array(3 * h.n);
  for (let c = 0; c < h.n; c++) {
    const [lat, lng] = [(ll[2 * c] * Math.PI) / 180, (ll[2 * c + 1] * Math.PI) / 180];
    xyz.set([Math.cos(lat) * Math.cos(lng), Math.cos(lat) * Math.sin(lng), Math.sin(lat)], 3 * c);
  }
  return {
    dim: h.dim,
    hidden: h.hidden,
    out: h.out,
    cells: { n: h.n, ll, r: part('r') as Float32Array },
    spreadKm: h.spreadKm,
    levels: h.levels,
    countries: h.countries,
    regions: h.regions,
    names: h.names,
    w1: part('w1') as Float32Array,
    b1: part('b1') as Float32Array,
    w2: part('w2') as Float32Array,
    b2: part('b2') as Float32Array,
    head: part('head') as Int8Array,
    scale: part('scale') as Float32Array,
    bias: part('bias') as Float32Array,
    old: h.old,
    oldHead: part('oldHead') as Int8Array,
    oldStep: part('oldStep') as Float32Array,
    trust: part('trust') as Float32Array,
    xyz,
  };
}

export function unit(v: ArrayLike<number>): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const k = s > 0 ? 1 / Math.sqrt(s) : 0;
  return Float32Array.from({ length: v.length }, (_, i) => v[i] * k);
}

/** Gauss error function, accurate to about 1e-7 (Abramowitz and Stegun 7.1.26). */
function erf(x: number): number {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x < 0 ? -y : y;
}

/** Turns scores into shares that add up to 1. */
function shares(score: Float32Array): Float32Array {
  const top = score.reduce((m, v) => Math.max(m, v), -Infinity);
  const p = score.map((v) => Math.exp(v - top));
  const sum = p.reduce((s, v) => s + v, 0);
  return p.map((v) => v / sum);
}

/** One layer: every output is a weighted sum of the inputs and a constant. */
function layer(x: Float32Array, w: Float32Array, b: Float32Array): Float32Array {
  return b.map((s, i) => {
    for (let j = 0, k = i * x.length; j < x.length; j++) s += w[k + j] * x[j];
    return s;
  });
}

/** The model's weight on every cell; the weights add up to 1. The same sums as weights() in scripts/areas/teach.py. */
export function cellWeights(embedding: ArrayLike<number>, a: Areas): Float32Array {
  const x = unit(embedding);
  const m = a.old.n;
  const n = a.cells.n - m;

  const steps = x.map((v, j) => 100 * v * a.oldStep[j]);
  const old = new Float32Array(m);
  for (let i = 0; i < m; i++) for (let j = 0, k = i * a.dim; j < a.dim; j++) old[i] += a.oldHead[k + j] * steps[j];

  // a new area starts from the weight the older ones put on its surroundings
  const around = new Float32Array(n);
  const { xyz } = a;
  shares(old).forEach((p, i) => {
    if (p < 1e-9) return;
    const [u, v, w] = xyz.subarray(3 * (n + i));
    for (let c = 0; c < n; c++) {
      const far = 1 - u * xyz[3 * c] - v * xyz[3 * c + 1] - w * xyz[3 * c + 2];
      if (far < 0.01) around[c] += p * Math.exp((-(6371 ** 2) * far) / a.old.reach ** 2);
    }
  });

  const hidden = layer(x, a.w1, a.b1).map((s) => 0.5 * s * (1 + erf(s / Math.SQRT2)));
  const q = unit(layer(hidden, a.w2, a.b2));
  const fresh = around.map((near, c) => {
    let s = 0;
    for (let j = 0, k = c * a.out; j < a.out; j++) s += a.head[k + j] * q[j];
    return s * a.scale[c] + a.bias[c] + a.old.g * Math.log(near + 1e-4);
  });

  // how far the older areas are trusted for this photo
  const odds = Math.exp(q.reduce((s, v, j) => s + v * a.trust[j], a.old.c));
  const p = new Float32Array(n + m);
  p.set(shares(fresh).map((v) => v / (1 + odds)));
  p.set(shares(old.map((v) => v * a.old.t)).map((v) => (v * odds) / (1 + odds)), n);
  return p;
}

/** Multiplies each country's weight by a factor and brings the total back to 1. Null when nothing is left. */
export function reweight(p: Float32Array, a: Areas, factor: (code: string) => number): Float32Array | null {
  const out = new Float32Array(p.length);
  let sum = 0;
  for (let c = 0; c < p.length; c++) {
    let f = 0;
    for (const [code, share] of a.countries[c]) f += share * factor(code);
    sum += out[c] = p[c] * f;
  }
  if (!(sum > 1e-12)) return null;
  for (let c = 0; c < out.length; c++) out[c] /= sum;
  return out;
}

export function countryShares(p: ArrayLike<number>, a: Areas): CountryShare[] {
  const sum = new Map<string, number>();
  for (let c = 0; c < a.cells.n; c++) for (const [code, share] of a.countries[c]) sum.set(code, (sum.get(code) ?? 0) + share * p[c]);
  const total = [...sum.values()].reduce((s, v) => s + v, 0) || 1;
  return [...sum].map(([code, v]) => ({ code, name: a.names[code] ?? code, share: v / total })).sort((x, y) => y.share - x.share);
}

/** Names a place by the country most of its weight lies in, the region in its middle and a larger town close by. */
export function namePlace(place: Place, p: ArrayLike<number>, a: Areas, towns: Town[]): NamedPlace {
  const codes = new Map<string, number>();
  for (const c of place.cells) {
    const [code, share] = a.countries[c][0] ?? ['', 0];
    codes.set(code, (codes.get(code) ?? 0) + p[c] * share);
  }
  const code = [...codes].sort((x, y) => y[1] - x[1])[0]?.[0] ?? '';
  const { ll } = a.cells;
  let region = '';
  let closest = Infinity;
  for (const c of place.cells) {
    const km = distanceKm(place.lat, place.lng, ll[2 * c], ll[2 * c + 1]);
    if (km < closest && a.countries[c][0]?.[0] === code) [closest, region] = [km, a.regions[c]];
  }
  let near: Town | null = null;
  let best = 0;
  for (const t of towns) {
    if (t[1] !== code || Math.abs(t[2] - place.lat) > 1.5) continue;
    const km = distanceKm(place.lat, place.lng, t[2], t[3]);
    if (km > 150) continue;
    const pull = t[4] / (1 + (km / 40) ** 2);
    if (pull > best) {
      best = pull;
      near = t;
    }
  }
  return {
    lat: place.lat,
    lng: place.lng,
    share: place.share,
    region,
    country: a.names[code] ?? code,
    countryCode: code,
    near: near ? near[0] : null,
    nearKm: near ? distanceKm(place.lat, place.lng, near[2], near[3]) : 0,
  };
}
