import { useEffect, useMemo, useState, type RefObject } from 'react';
import { geoCircle, geoNaturalEarth1, geoPath, geoGraticule10 } from 'd3-geo';
import { feature } from 'topojson-client';
import worldAtlas from 'world-atlas/countries-110m.json';
import type { GeocellPrediction, ScoredCountry } from '../engine/types';

interface WorldFeature {
  type: 'Feature';
  id?: string | number;
  properties?: { name?: string };
  geometry: unknown;
}

interface WorldMapProps {
  countries: ScoredCountry[];
  geocell?: GeocellPrediction | null;
  /** Measured median error of the active model, drawn as a ring around the estimate. */
  ringKm: number;
  svgRef?: RefObject<SVGSVGElement | null>;
  selectedCountryCode: string | null;
  activeLead: number | null;
  focusTarget?: { points: Array<{ lat: number; lng: number }>; seq: number } | null;
  exifGps: { lat: number; lng: number } | null;
  onSelectCountry: (code: string) => void;
  onSelectLead: (index: number) => void;
}

const WIDTH = 960;
const HEIGHT = 500;

export function WorldMap({
  countries,
  geocell,
  ringKm,
  svgRef,
  selectedCountryCode,
  activeLead,
  focusTarget,
  exifGps,
  onSelectCountry,
  onSelectLead,
}: WorldMapProps) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState<{ x: number; y: number; startPanX: number; startPanY: number } | null>(null);
  const [hoverText, setHoverText] = useState<string | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);

  const worldFeatures = useMemo(() => {
    const topo = worldAtlas as unknown as Parameters<typeof feature>[0] & {
      objects: { countries: Parameters<typeof feature>[1] };
    };
    const collection = feature(topo, topo.objects.countries) as unknown as {
      features: WorldFeature[];
    };
    return collection.features;
  }, []);

  const projection = useMemo(
    () => geoNaturalEarth1().scale(175).translate([WIDTH / 2, HEIGHT / 2 + 12]),
    [],
  );

  const pathGen = useMemo(() => geoPath(projection), [projection]);
  const graticulePath = useMemo(() => pathGen(geoGraticule10()) ?? '', [pathGen]);

  const countryByIsoNum = useMemo(() => {
    const map = new Map<string, ScoredCountry>();
    for (const c of countries) {
      map.set(c.isoNum, c);
    }
    return map;
  }, [countries]);

  const topProb = countries[0]?.prob || 1e-6;
  const maxHeatProb = geocell?.heatmap[0]?.prob || 1e-6;

  // Focus map automatically on lead point(s) when focusTarget updates
  useEffect(() => {
    if (!focusTarget || focusTarget.points.length === 0) return;
    const projected: Array<[number, number]> = [];
    for (const p of focusTarget.points) {
      const pt = projection([p.lng, p.lat]);
      if (pt) projected.push(pt);
    }
    if (projected.length === 0) return;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [x, y] of projected) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }

    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const dx = maxX - minX;
    const dy = maxY - minY;

    const targetZoom =
      dx < 4 && dy < 4
        ? 3.6
        : Math.max(
            1.8,
            Math.min(
              4.2,
              Math.min((WIDTH * 0.58) / Math.max(dx, 1), (HEIGHT * 0.58) / Math.max(dy, 1)),
            ),
          );

    setZoom(targetZoom);
    setPan({
      x: WIDTH / 2 - cx * targetZoom,
      y: HEIGHT / 2 - cy * targetZoom,
    });
  }, [focusTarget, projection]);

  const ringPath = useMemo(() => {
    if (!geocell || ringKm <= 0) return null;
    return pathGen(geoCircle().center([geocell.lng, geocell.lat]).radius(ringKm / 111.195)());
  }, [geocell, ringKm, pathGen]);

  const geodesicPath = useMemo(() => {
    const anchor = geocell ? { lat: geocell.lat, lng: geocell.lng } : null;
    if (!exifGps || !anchor) return null;
    const line = {
      type: 'LineString' as const,
      coordinates: [
        [anchor.lng, anchor.lat],
        [exifGps.lng, exifGps.lat],
      ],
    };
    return pathGen(line);
  }, [exifGps, geocell, pathGen]);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleWheel = (e: React.WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.25 : 0.8;
    const nextZoom = Math.max(1, Math.min(8, zoom * factor));
    if (nextZoom === 1) {
      resetView();
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * WIDTH;
    const svgY = ((e.clientY - rect.top) / rect.height) * HEIGHT;
    const scaleRatio = nextZoom / zoom;
    setZoom(nextZoom);
    setPan({
      x: svgX - (svgX - pan.x) * scaleRatio,
      y: svgY - (svgY - pan.y) * scaleRatio,
    });
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if ((e.target as Element).closest('[data-pin]')) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging({ x: e.clientX, y: e.clientY, startPanX: pan.x, startPanY: pan.y });
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragging) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const dx = ((e.clientX - dragging.x) / rect.width) * WIDTH;
    const dy = ((e.clientY - dragging.y) / rect.height) * HEIGHT;
    setPan({ x: dragging.startPanX + dx, y: dragging.startPanY + dy });
  };

  const handlePointerUp = () => setDragging(null);

  const hotspots = geocell?.hotspots ?? [];

  return (
    <div className="mapwrap amap">
      <svg
        ref={svgRef}
        className="map-svg"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        role="img"
        aria-label="World map of the leads. The ranked list below has the same information."
      >
        <defs>
          <radialGradient id="geocell-heat-grad">
            <stop offset="0%" stopColor="var(--h3)" stopOpacity="0.85" />
            <stop offset="55%" stopColor="var(--h3)" stopOpacity="0.32" />
            <stop offset="100%" stopColor="var(--h3)" stopOpacity="0" />
          </radialGradient>
        </defs>
        <rect width={WIDTH} height={HEIGHT} fill="var(--water)" />
        <g
          className={dragging ? undefined : 'map-viewport-layer'}
          transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}
        >
          <path d={graticulePath} fill="none" stroke="var(--border)" strokeWidth={0.35 / zoom} opacity={0.4} />

          {worldFeatures.map((feat, i) => {
            const isoNum = feat.id != null ? String(feat.id).padStart(3, '0') : '';
            const scored = isoNum ? countryByIsoNum.get(isoNum) : undefined;
            const ratio = scored ? Math.min(1, Math.pow(scored.prob / topProb, 0.55)) : 0;
            const isSelected = scored && selectedCountryCode === scored.code;
            const d = pathGen(feat as Parameters<typeof pathGen>[0]);
            if (!d) return null;
            return (
              <g key={isoNum || `feat-${i}`}>
                <path d={d} fill="var(--land)" stroke="none" />
                <path
                  d={d}
                  fill="var(--pri)"
                  fillOpacity={scored && scored.prob > 0.005 ? 0.06 + ratio * 0.36 : 0}
                  stroke={isSelected ? 'var(--ink)' : 'var(--border)'}
                  strokeWidth={(isSelected ? 1.6 : 0.5) / zoom}
                  style={{ cursor: scored ? 'pointer' : 'default' }}
                  onMouseEnter={() =>
                    setHoverText(
                      scored
                        ? `${scored.name}: ${(scored.prob * 100).toFixed(1)}% of the country signal`
                        : feat.properties?.name ?? '',
                    )
                  }
                  onMouseLeave={() => setHoverText(null)}
                  onClick={() => {
                    if (scored) onSelectCountry(scored.code);
                  }}
                />
              </g>
            );
          })}

          {showHeatmap && geocell && (
            <g style={{ pointerEvents: 'none' }}>
              {geocell.heatmap.map((cell) => {
                const pt = projection([cell.lng, cell.lat]);
                if (!pt) return null;
                const rel = Math.pow(cell.prob / maxHeatProb, 0.42);
                return (
                  <circle
                    key={`heat-${cell.cellId}`}
                    cx={pt[0]}
                    cy={pt[1]}
                    r={(6 + rel * 18) / Math.pow(zoom, 0.55)}
                    fill="url(#geocell-heat-grad)"
                    opacity={0.22 + rel * 0.6}
                  />
                );
              })}
            </g>
          )}

          {ringPath && (
            <path
              d={ringPath}
              fill="var(--accent)"
              fillOpacity={0.05}
              stroke="var(--accent)"
              strokeWidth={1.4 / zoom}
              strokeDasharray={`${5 / zoom} ${4 / zoom}`}
              style={{ pointerEvents: 'none' }}
            />
          )}

          {geodesicPath && (
            <path
              d={geodesicPath}
              fill="none"
              stroke="var(--good)"
              strokeWidth={2 / zoom}
              strokeDasharray={`${5 / zoom} ${4 / zoom}`}
            />
          )}

          {geocell && (() => {
            const pt = projection([geocell.lng, geocell.lat]);
            if (!pt) return null;
            const r = 7 / zoom;
            return (
              <g transform={`translate(${pt[0]}, ${pt[1]})`} style={{ pointerEvents: 'none' }}>
                <circle r={r} fill="none" stroke="var(--accent)" strokeWidth={2 / zoom} />
                <line x1={-r * 1.7} y1={0} x2={r * 1.7} y2={0} stroke="var(--accent)" strokeWidth={1.4 / zoom} />
                <line x1={0} y1={-r * 1.7} x2={0} y2={r * 1.7} stroke="var(--accent)" strokeWidth={1.4 / zoom} />
              </g>
            );
          })()}

          {hotspots.map((h, idx) => {
            const pt = projection([h.lng, h.lat]);
            if (!pt) return null;
            const on = activeLead === idx;
            const r = (on ? 9 : 7.5) / zoom;
            return (
              <g
                key={`lead-${h.cellId}`}
                data-pin="true"
                transform={`translate(${pt[0]}, ${pt[1]})`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() =>
                  setHoverText(
                    `Lead ${idx + 1}: ${h.lat.toFixed(2)}, ${h.lng.toFixed(2)}${h.nearestCity ? `, nearest listed city ${h.nearestCity}` : ''}`,
                  )
                }
                onMouseLeave={() => setHoverText(null)}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectLead(idx);
                }}
              >
                <circle r={r} fill={on ? 'var(--accent)' : 'var(--ink)'} stroke="var(--surface)" strokeWidth={1.5 / zoom} />
                <text
                  y={3.6 / zoom}
                  textAnchor="middle"
                  fontSize={10 / zoom}
                  fontWeight={700}
                  fill="var(--surface)"
                  fontFamily="var(--sans)"
                >
                  {idx + 1}
                </text>
              </g>
            );
          })}

          {exifGps && (() => {
            const pt = projection([exifGps.lng, exifGps.lat]);
            if (!pt) return null;
            return (
              <g transform={`translate(${pt[0]}, ${pt[1]})`}>
                <circle r={6.5 / zoom} fill="var(--good)" stroke="var(--surface)" strokeWidth={2 / zoom} />
                <text
                  y={17 / zoom}
                  textAnchor="middle"
                  fontSize={11 / zoom}
                  fontWeight={700}
                  fill="var(--good)"
                  paintOrder="stroke"
                  stroke="var(--surface)"
                  strokeWidth={3 / zoom}
                >
                  GPS in the file
                </text>
              </g>
            );
          })()}
        </g>
      </svg>

      {hoverText && <div className="map-tip">{hoverText}</div>}

      <div className="map-zoom">
        <button type="button" className="btn sm" aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(8, z * 1.4))}>+</button>
        <button
          type="button"
          className="btn sm"
          aria-label="Zoom out"
          onClick={() => {
            const next = Math.max(1, zoom / 1.4);
            if (next === 1) resetView();
            else setZoom(next);
          }}
        >
          −
        </button>
        <button type="button" className="btn sm" onClick={resetView}>World</button>
      </div>

      <div className="legend">
        <div className="lg-items">
          <span className="lg-row"><span className="mk-x" aria-hidden="true" /> Model estimate</span>
          <span className="lg-row"><span className="mk-ring" aria-hidden="true" /> Half of test guesses were off by more than this ring ({Math.round(ringKm)} km)</span>
          <span className="lg-row"><span className="dot" style={{ background: 'var(--ink)' }} /> Ranked leads</span>
          {exifGps && <span className="lg-row"><span className="dot" style={{ background: 'var(--good)' }} /> GPS position in the file</span>}
        </div>
        {geocell && (
          <label className="chk">
            <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
            Show where the model's weight sits
          </label>
        )}
      </div>
    </div>
  );
}
