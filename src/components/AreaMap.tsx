import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { areaPath, drawMap, fitView, makeBase, toScreen, worldView, type Pin, type Tint, type View, type World } from '../map/draw';
import type { NamedPlace, Town } from '../engine/locate';

export interface MapArea {
  of10: number;
  edge: number;
  km2: number;
}

interface Props {
  world: World;
  towns: Town[];
  density: Float32Array;
  /** From the smallest area to the largest. */
  areas: MapArea[];
  places: NamedPlace[];
  active: number | null;
  onPick: (index: number) => void;
  gps: { lat: number; lng: number } | null;
}

/** Darkest for the smallest area. Also used for the legend and the picture sheet. */
export const TINTS = ['rgba(23,71,166,.62)', 'rgba(23,71,166,.34)', 'rgba(23,71,166,.17)'];

/** The base map turned so that the best place is in its middle, with the areas from large to small. */
export function mapLayers(world: World, density: Float32Array, areas: MapArea[], lng: number): { base: ReturnType<typeof makeBase>; tints: Tint[] } {
  const base = makeBase(world, lng);
  return { base, tints: areas.map((a, i) => areaPath(density, a.edge, base, TINTS[i])).reverse() };
}

export const makePins = (places: NamedPlace[], gps: { lat: number; lng: number } | null): Pin[] => [
  ...places.map((p, i) => ({ lat: p.lat, lng: p.lng, label: String(i + 1), color: '#0f1720' })),
  ...(gps ? [{ lat: gps.lat, lng: gps.lng, label: 'G', color: '#0a7b5e' }] : []),
];

export function AreaMap({ world, towns, density, areas, places, active, onPick, gps }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [view, setView] = useState<View | null>(null);
  const touches = useRef(new Map<number, { x: number; y: number }>());
  const moved = useRef(false);

  const middle = places[0]?.lng ?? 0;
  const { base, tints } = useMemo(() => mapLayers(world, density, areas, middle), [world, density, areas, middle]);

  useLayoutEffect(() => {
    const el = box.current!;
    const read = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const areaView = useCallback(() => {
    if (!size.w) return null;
    // the middle area decides what is shown; the largest one often reaches over several continents
    const t = tints[Math.min(1, tints.length - 1)];
    return t && Number.isFinite(t.box[0]) ? fitView(t.box, size.w, size.h) : worldView(size.w, size.h);
  }, [tints, size]);

  useEffect(() => {
    if (!moved.current || !view) setView(areaView());
  }, [areaView]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    moved.current = false;
    setView(areaView());
  }, [density]); // eslint-disable-line react-hooks/exhaustive-deps

  // Go to a place picked in the list.
  useEffect(() => {
    if (active === null || !places[active] || !size.w) return;
    const p = base.proj([places[active].lng, places[active].lat]);
    if (p) setView(fitView([p[0] - 90, p[1] - 90, p[0] + 90, p[1] + 90], size.w, size.h));
    moved.current = true;
  }, [active]); // eslint-disable-line react-hooks/exhaustive-deps

  const at: View = view ?? worldView(size.w || 1, size.h || 1);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !size.w || !view) return;
    const id = requestAnimationFrame(() => {
      const dpr = Math.min(3, window.devicePixelRatio || 1);
      if (c.width !== Math.round(size.w * dpr) || c.height !== Math.round(size.h * dpr)) {
        c.width = Math.round(size.w * dpr);
        c.height = Math.round(size.h * dpr);
      }
      const ctx = c.getContext('2d');
      const pins = makePins(places, gps).map((p) => ({ ...p, color: '' })); // on the page the pins are buttons
      if (ctx) drawMap(ctx, size.w, size.h, dpr, { world, base, view, tints, towns, pins });
    });
    return () => cancelAnimationFrame(id);
  }, [world, base, tints, towns, view, size, places, gps]);

  const zoom = useCallback(
    (factor: number, x = size.w / 2, y = size.h / 2, dx = 0, dy = 0) => {
      moved.current = true;
      setView((v) => {
        if (!v) return v;
        const least = worldView(size.w, size.h).k;
        const k = Math.min(least * 60, Math.max(least, v.k * factor));
        return { k, x: x + dx - ((x - v.x) * k) / v.k, y: y + dy - ((y - v.y) * k) / v.k };
      });
    },
    [size],
  );

  useEffect(() => {
    const el = canvas.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoom(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * (e.ctrlKey ? 0.012 : 0.005)), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [zoom]);

  const spot = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const middleOf = () => {
    const p = [...touches.current.values()];
    const x = p.reduce((s, q) => s + q.x, 0) / p.length;
    const y = p.reduce((s, q) => s + q.y, 0) / p.length;
    return { x, y, spread: p.length > 1 ? Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) : 0 };
  };
  const lift = (e: React.PointerEvent) => touches.current.delete(e.pointerId);

  const pin = (lat: number, lng: number) => {
    const [x, y] = toScreen(base, at, lat, lng);
    return { left: x, top: y, display: x > -20 && y > -20 && x < size.w + 20 && y < size.h + 20 ? undefined : 'none' };
  };

  return (
    <div className="amap" ref={box}>
      <canvas
        ref={canvas}
        tabIndex={0}
        role="img"
        aria-label={`Map of the search area around ${places[0]?.region ?? ''}, ${places[0]?.country ?? ''}. The lists below give the same places and countries. Arrow keys move the map, plus and minus zoom.`}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          touches.current.set(e.pointerId, spot(e));
        }}
        onPointerMove={(e) => {
          if (!touches.current.has(e.pointerId)) return;
          const from = middleOf();
          touches.current.set(e.pointerId, spot(e));
          const to = middleOf();
          zoom(from.spread && to.spread ? to.spread / from.spread : 1, from.x, from.y, to.x - from.x, to.y - from.y);
        }}
        onPointerUp={lift}
        onPointerCancel={lift}
        onDoubleClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          zoom(2, e.clientX - r.left, e.clientY - r.top);
        }}
        onKeyDown={(e) => {
          const step: Record<string, [number, number]> = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] };
          if (step[e.key]) zoom(1, 0, 0, ...step[e.key]);
          else if (e.key === '+' || e.key === '=') zoom(1.5);
          else if (e.key === '-') zoom(1 / 1.5);
          else return;
          e.preventDefault();
        }}
      />
      {view &&
        places.map((p, i) => (
          <button
            key={`${p.lat},${p.lng}`}
            type="button"
            className={`pin${active === i ? ' on' : ''}`}
            style={pin(p.lat, p.lng)}
            title={`${p.region}, ${p.country}`}
            aria-label={`Place ${i + 1}: ${p.region}, ${p.country}`}
            onClick={() => onPick(i)}
          >
            {i + 1}
          </button>
        ))}
      {view && gps && (
        <span className="pin gps" style={pin(gps.lat, gps.lng)}>
          GPS
        </span>
      )}
      <div className="map-zoom">
        <button type="button" className="btn sm" aria-label="Zoom in" onClick={() => zoom(1.7)}>+</button>
        <button type="button" className="btn sm" aria-label="Zoom out" onClick={() => zoom(1 / 1.7)}>−</button>
        <button type="button" className="btn sm" onClick={() => { moved.current = false; setView(areaView()); }}>Area</button>
        <button type="button" className="btn sm" onClick={() => { moved.current = true; setView(worldView(size.w, size.h)); }}>World</button>
      </div>
    </div>
  );
}
