import type { AnalysisResult, EvidenceEntry, ExifMetadata } from '../engine/types';
import { haversineDistanceKm } from '../engine/exif';

const fmt = (lat: number, lng: number) => `${lat.toFixed(4)}, ${lng.toFixed(4)}`;

export function buildMarkdownBrief(
  result: AnalysisResult,
  imageName: string,
  exif: ExifMetadata | null,
  gpsRevealed: boolean,
  evidenceEntries: EvidenceEntry[],
  modelLabel: string,
  measured: string,
): string {
  const g = result.geocell;
  const active = evidenceEntries.filter((e) => e.active);
  const lines: string[] = [
    `# AutoBolt leads for ${imageName}`,
    ``,
    `These are leads from an image model, not a location. ${measured}`,
    ``,
    `- Model: StreetCLIP with the 5,000-cell geocell head (${modelLabel}), run in the browser on ${result.backend.toUpperCase()}`,
    `- Framing: ${result.mode === 'center' ? 'centre square' : result.mode === 'multicrop' ? 'three crops across the width' : 'a box drawn on the photo'}`,
    ...(result.regionFilter?.countryCode ? [`- Leads limited to: ${result.regionFilter.regionName}`] : []),
    `- Generated: ${new Date().toISOString()}`,
  ];
  if (g) {
    lines.push(``, `## Model estimate`, `${fmt(g.lat, g.lng)}${g.nearestCity ? `, nearest listed city ${g.nearestCity}, ${g.nearestCountry}` : ''}`);
    lines.push(``, `## Ranked leads`);
    g.hotspots.forEach((h, i) =>
      lines.push(`${i + 1}. ${fmt(h.lat, h.lng)}${h.nearestCity ? ` (nearest listed city ${h.nearestCity}, ${h.nearestCountry})` : ''}, ${(h.prob * 100).toFixed(1)}% of the model's weight`),
    );
  }
  lines.push(``, `## Countries`);
  result.countries.slice(0, 5).forEach((c) => lines.push(`${c.rank}. ${c.name}, ${(c.prob * 100).toFixed(1)}%`));
  if (active.length) {
    lines.push(``, `## Clues applied to the country list`);
    active.forEach((e) => lines.push(`- ${e.label}`));
  }
  lines.push(``, `## What the model sees`);
  result.visualAxes.forEach((a) => lines.push(`- ${a.title}: ${a.topItem.label}`));
  if (gpsRevealed && exif?.gps && g) {
    const km = haversineDistanceKm(exif.gps.lat, exif.gps.lng, g.lat, g.lng);
    lines.push(``, `## GPS in the file`, `${fmt(exif.gps.lat, exif.gps.lng)}, ${Math.round(km)} km from the model estimate`);
  }
  return lines.join('\n');
}

export function downloadJsonBrief(result: AnalysisResult, imageName: string, evidenceEntries: EvidenceEntry[]): void {
  const payload = {
    image: imageName,
    generatedAt: new Date().toISOString(),
    runtime: { backend: result.backend, latencyMs: result.latencyMs, mode: result.mode, cropCount: result.cropCount },
    regionFilter: result.regionFilter,
    geocell: result.geocell
      ? { lat: result.geocell.lat, lng: result.geocell.lng, spreadKm: result.geocell.spreadKm, hotspots: result.geocell.hotspots }
      : undefined,
    countries: result.countries.slice(0, 10).map(({ code, name, prob }) => ({ code, name, prob })),
    appliedClues: evidenceEntries.filter((e) => e.active),
    visualClues: result.visualAxes.map((a) => ({ id: a.id, title: a.title, top: a.items.slice(0, 4) })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `autobolt-leads-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}
