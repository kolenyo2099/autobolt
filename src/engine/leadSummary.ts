import type { AnalysisResult, RegionalPackResult } from './types';

/** Top-3 A/B/C retrieval candidates + priors handed to the VLM (shared by the app and the eval harness). */
export function buildContextLeadSummary(
  effectiveResult: AnalysisResult,
  regionalPackResult?: RegionalPackResult | null,
): string {
  const candidateLines: string[] = [];
  const topRegionLead =
    effectiveResult.regionsHierarchical[0] ?? effectiveResult.regionsGlobal[0];
  const topHierCity = effectiveResult.citiesHierarchical[0];
  if (topRegionLead) {
    const cityPart =
      topHierCity && topHierCity.countryCode === topRegionLead.countryCode
        ? `${topHierCity.name}, `
        : '';
    candidateLines.push(
      `(A) [StreetCLIP Regional Lead] ${cityPart}${topRegionLead.name}, ${topRegionLead.countryName} (${(topRegionLead.hierarchicalProb * 100).toFixed(0)}%, ~${topRegionLead.lat.toFixed(2)}, ${topRegionLead.lng.toFixed(2)})`,
    );
  }

  const localCity =
    regionalPackResult?.cities[0] ??
    effectiveResult.citiesHierarchical[1] ??
    effectiveResult.citiesHierarchical[0];
  if (localCity) {
    if ('admin1' in localCity) {
      candidateLines.push(
        `(B) [GeoNames Local City Prior] ${localCity.name}, ${localCity.admin1}, ${localCity.countryCode} (${(localCity.prob * 100).toFixed(0)}%, ~${localCity.lat.toFixed(2)}, ${localCity.lng.toFixed(2)})`,
      );
    } else {
      candidateLines.push(
        `(B) [GeoNames Local City Prior] ${localCity.name}, ${localCity.region}, ${localCity.countryName} (${(localCity.hierarchicalProb * 100).toFixed(0)}%, ~${localCity.lat.toFixed(2)}, ${localCity.lng.toFixed(2)})`,
      );
    }
  }

  const geo = effectiveResult.geocell;
  if (geo) {
    const gridLabel =
      geo.source === 'geoclip-grid' ? 'GeoCLIP 1.6k Grid' : 'OSV-5M Geocell';
    const placePart = [geo.nearestCity, geo.nearestCountry].filter(Boolean).join(', ');
    candidateLines.push(
      `(C) [${gridLabel}] ${placePart ? `${placePart} ` : ''}(${geo.lat.toFixed(2)}, ${geo.lng.toFixed(2)}, ±${Math.round(geo.spreadKm)} km)`,
    );
  } else {
    const secRegion =
      effectiveResult.regionsHierarchical[1] ?? effectiveResult.regionsGlobal[1];
    if (secRegion) {
      candidateLines.push(
        `(C) [Secondary Lead] ${secRegion.name}, ${secRegion.countryName} (${(secRegion.hierarchicalProb * 100).toFixed(0)}%, ~${secRegion.lat.toFixed(2)}, ${secRegion.lng.toFixed(2)})`,
      );
    }
  }

  const topCountries = effectiveResult.countries
    .slice(0, 3)
    .map((c) => `${c.name} (${(c.prob * 100).toFixed(0)}%)`)
    .join(', ');
  const coordLine = effectiveResult.geocell
    ? `Geocell estimate: ${effectiveResult.geocell.lat.toFixed(2)}, ${effectiveResult.geocell.lng.toFixed(2)} (±${Math.round(effectiveResult.geocell.spreadKm)} km)`
    : '';
  return [
    ...candidateLines,
    topCountries ? `Country priors: ${topCountries}` : '',
    coordLine,
  ]
    .filter(Boolean)
    .join('\n');
}
