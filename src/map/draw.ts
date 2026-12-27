/**
 * The world map, drawn from bundled outlines so that no map server learns which area is being looked at.
 * The same function draws the map on the page and on the picture sheet.
 */
import { contours } from 'd3-contour';
import { geoDistance, geoNaturalEarth1, geoPath, type GeoPermissibleObjects, type GeoProjection } from 'd3-geo';
import { feature, mesh } from 'topojson-client';
import { GRID_H, GRID_W, STEP } from '../engine/area';
import type { Town } from '../engine/locate';

const SCALE = 1000; // paths are made once at this size and then moved and scaled

export interface World {
  land: GeoPermissibleObjects;
  coast: GeoPermissibleObjects;
  borders: GeoPermissibleObjects;
  countries: Array<{ name: string; lng: number; lat: number; size: number }>;
}

export interface Base {
  proj: GeoProjection;
  land: Path2D;
  coast: Path2D;
  borders: Path2D;
}

export interface View {
  k: number;
  x: number;
  y: number;
}

export interface Tint {
  path: Path2D;
  box: [number, number, number, number];
  color: string;
}

export interface Pin {
  lat: number;
  lng: number;
  label: string;
  color: string;
  note?: string;
}

/* eslint-disable @typescript-eslint/no-explicit-any */
export function readWorld(topo: any): World {
  const all = (feature(topo, topo.objects.countries) as any).features as any[];
  const countries = all.map((f) => {
    // the label goes in the middle of the country's largest piece
    const pieces = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
    let best = { size: 0, lng: 0, lat: 0 };
    for (const [ring] of pieces) {
      let a = 0;
      let x = 0;
      let y = 0;
      for (let i = 1; i < ring.length; i++) {
        const c = ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1];
        a += c;
        x += (ring[i - 1][0] + ring[i][0]) * c;
        y += (ring[i - 1][1] + ring[i][1]) * c;
      }
      if (Math.abs(a) > best.size) best = { size: Math.abs(a), lng: x / (3 * a), lat: y / (3 * a) };
    }
    return { name: String(f.properties?.name ?? ''), ...best, size: Math.sqrt(best.size / 2) };
  });
  return {
    land: feature(topo, topo.objects.land) as any,
    coast: mesh(topo, topo.objects.countries, (a: any, b: any) => a === b) as any,
    borders: mesh(topo, topo.objects.countries, (a: any, b: any) => a !== b) as any,
    countries: countries.filter((c) => c.name).sort((a, b) => b.size - a.size),
  };
}

export function makeBase(world: World, lng: number): Base {
  const proj = geoNaturalEarth1().rotate([-lng, 0]).scale(SCALE).translate([0, 0]).precision(0.4);
  const trace = (g: GeoPermissibleObjects) => {
    const p = new Path2D();
    geoPath(proj, p as any)(g);
    return p;
  };
  return { proj, land: trace(world.land), coast: trace(world.coast), borders: trace(world.borders) };
}

/** The outline of all squares with at least `edge` weight, as a path on the base map. */
export function areaPath(density: Float32Array, edge: number, base: Base, color: string): Tint {
  const path = new Path2D();
  const box: Tint['box'] = [Infinity, Infinity, -Infinity, -Infinity];
  const shape = contours().size([GRID_W, GRID_H]).smooth(true).contour(density as unknown as number[], edge);
  for (const polygon of shape.coordinates)
    for (const ring of polygon) {
      let last: number | null = null;
      ring.forEach(([gx, gy], i) => {
        const pt = base.proj([gx * STEP - 180, 90 - gy * STEP]);
        if (!pt) return;
        const jump = last !== null && Math.abs(pt[0] - last) > SCALE * 2; // across the map's own edge
        if (i === 0 || jump) path.moveTo(pt[0], pt[1]);
        else path.lineTo(pt[0], pt[1]);
        last = pt[0];
        box[0] = Math.min(box[0], pt[0]);
        box[1] = Math.min(box[1], pt[1]);
        box[2] = Math.max(box[2], pt[0]);
        box[3] = Math.max(box[3], pt[1]);
      });
      path.closePath();
    }
  return { path, box, color };
}

export const worldView = (w: number, h: number): View => {
  const k = Math.min(w / (SCALE * 5.5), h / (SCALE * 2.85));
  return { k, x: w / 2, y: h / 2 };
};

/** Shows a box of the base map in the middle, no closer than about 700 km across. */
export function fitView(box: [number, number, number, number], w: number, h: number): View {
  const least = SCALE * 0.13;
  const bw = Math.max(least, box[2] - box[0]);
  const bh = Math.max(least, box[3] - box[1]);
  const k = Math.max(worldView(w, h).k, Math.min((w * 0.72) / bw, (h * 0.72) / bh));
  return { k, x: w / 2 - (k * (box[0] + box[2])) / 2, y: h / 2 - (k * (box[1] + box[3])) / 2 };
}

export function toScreen(base: Base, view: View, lat: number, lng: number): [number, number] {
  const p = base.proj([lng, lat]) ?? [NaN, NaN];
  return [p[0] * view.k + view.x, p[1] * view.k + view.y];
}

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export interface Scene {
  world: World;
  base: Base;
  view: View;
  tints: Tint[];
  towns: Town[];
  pins?: Pin[];
}

export function drawMap(ctx: CanvasRenderingContext2D, w: number, h: number, dpr: number, s: Scene): void {
  const { base, view } = s;
  const set = () => ctx.setTransform(dpr * view.k, 0, 0, dpr * view.k, dpr * view.x, dpr * view.y);
  const plain = () => ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  plain();
  ctx.fillStyle = css('--water');
  ctx.fillRect(0, 0, w, h);
  set();
  ctx.fillStyle = css('--land');
  ctx.fill(base.land);
  if (s.tints.length) {
    ctx.save();
    ctx.clip(base.land);
    for (const t of s.tints) {
      ctx.fillStyle = t.color;
      ctx.fill(t.path, 'evenodd');
    }
    ctx.restore();
  }
  ctx.strokeStyle = css('--border');
  ctx.lineJoin = 'round';
  ctx.lineWidth = 0.6 / view.k;
  ctx.stroke(base.coast);
  ctx.lineWidth = 1 / view.k;
  ctx.stroke(base.borders);

  plain();
  const taken: Array<[number, number, number, number]> = [];
  const free = (x0: number, y0: number, x1: number, y1: number) => {
    if (x0 < 4 || y0 < 4 || x1 > w - 4 || y1 > h - 4) return false;
    if (taken.some((b) => x0 < b[2] && x1 > b[0] && y0 < b[3] && y1 > b[1])) return false;
    taken.push([x0, y0, x1, y1]);
    return true;
  };
  for (const p of s.pins ?? []) {
    const [x, y] = toScreen(base, view, p.lat, p.lng);
    taken.push([x - 13, y - 13, x + 13, y + 13]);
  }
  const sans = css('--sans');
  const write = (text: string, x: number, y: number, color: string) => {
    ctx.lineWidth = 3;
    ctx.strokeStyle = css('--halo');
    ctx.strokeText(text, x, y);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  };
  const perDegree = view.k * SCALE * 0.0175; // pixels per degree near the equator
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.font = `600 12.5px ${sans}`;
  for (const c of s.world.countries) {
    const text = c.name;
    const tw = ctx.measureText(text).width;
    if (c.size * perDegree < tw * 0.75) continue;
    const [x, y] = toScreen(base, view, c.lat, c.lng);
    if (free(x - tw / 2 - 6, y - 9, x + tw / 2 + 6, y + 9)) write(text, x, y, css('--label'));
  }
  ctx.textAlign = 'left';
  ctx.font = `12px ${sans}`;
  if (perDegree > 9) {
    const most = Math.round((w * h) / 16000);
    let shown = 0;
    for (const t of s.towns) {
      if (shown >= most) break;
      const [x, y] = toScreen(base, view, t[2], t[3]);
      if (!(x > 0 && x < w && y > 0 && y < h)) continue;
      const tw = ctx.measureText(t[0]).width;
      if (!free(x - 5, y - 9, x + tw + 10, y + 9)) continue;
      ctx.beginPath();
      ctx.arc(x, y, 2.2, 0, 7);
      ctx.fillStyle = css('--ink-2');
      ctx.fill();
      write(t[0], x + 6, y, css('--ink-2'));
      shown++;
    }
  }

  // scale bar
  const inv = (x: number) => base.proj.invert?.([(x - view.x) / view.k, (h / 2 - view.y) / view.k]);
  const a = inv(w / 2 - 50);
  const b = inv(w / 2 + 50);
  if (a && b) {
    const km = geoDistance(a, b) * 63.71; // per pixel
    const step = [5000, 2000, 1000, 500, 200, 100, 50, 20, 10].find((v) => v / km < Math.min(130, w * 0.3)) ?? 10;
    const len = step / km;
    if (Number.isFinite(len) && len > 12) {
      const y = h - 14;
      ctx.lineWidth = 4;
      ctx.strokeStyle = css('--halo');
      ctx.beginPath();
      ctx.moveTo(12, y);
      ctx.lineTo(12 + len, y);
      ctx.stroke();
      ctx.lineWidth = 2;
      ctx.strokeStyle = css('--ink');
      ctx.stroke();
      ctx.font = `600 12px ${sans}`;
      write(`${step.toLocaleString('en')} km`, 12, y - 11, css('--ink'));
    }
  }

  // pins, for the picture sheet (on the page they are buttons)
  ctx.textAlign = 'center';
  for (const p of s.pins ?? []) {
    if (!p.color) continue;
    const [x, y] = toScreen(base, view, p.lat, p.lng);
    ctx.beginPath();
    ctx.arc(x, y, 11, 0, 7);
    ctx.fillStyle = p.color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    ctx.font = `700 12.5px ${sans}`;
    ctx.fillStyle = '#fff';
    ctx.fillText(p.label, x, y + 0.5);
  }
}
