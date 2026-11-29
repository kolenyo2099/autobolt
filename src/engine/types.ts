export type BackendMode = 'auto' | 'webgpu' | 'wasm';
/** StreetCLIP vision encoder precision the user picks before anything downloads (EXPERIMENT_LOG.md §8). */
export type VisionPrecision = 'q4' | 'q8';
export type ActiveBackend = 'webgpu' | 'wasm' | 'unknown';
export type AnalysisMode = 'center' | 'multicrop' | 'roi';

export interface RegionFilter {
  countryCode?: string;
  regionName?: string;
  bounds?: [number, number, number, number]; // [minLat, minLng, maxLat, maxLng]
}

export interface RoiRect {
  x: number; // normalized [0, 1]
  y: number;
  w: number;
  h: number;
}

export interface CountryEntry {
  code: string;
  isoNum: string;
  name: string;
  continent: string;
  lat: number;
  lng: number;
  driving: 'left' | 'right';
  scripts: string[];
}

export interface RegionEntry {
  name: string;
  countryCode: string;
  lat: number;
  lng: number;
}

export interface CityEntry {
  name: string;
  region: string;
  countryCode: string;
  lat: number;
  lng: number;
}

export interface VisualProbeItem {
  id: string;
  label: string;
}

export interface VisualAxisSpec {
  id: string;
  title: string;
  items: VisualProbeItem[];
}

export interface LeadsCatalog {
  version: number;
  dim: number;
  logitScale: number;
  countries: CountryEntry[];
  regions: RegionEntry[];
  cities: CityEntry[];
  visualAxes: VisualAxisSpec[];
  offsets: {
    countries: [number, number];
    regions: [number, number];
    cities: [number, number];
    visualAxes: Record<string, [number, number]>;
  };
}

export interface ScoredCountry extends CountryEntry {
  prob: number;
  score: number;
  rank: number;
}

export interface ScoredRegion extends RegionEntry {
  countryName: string;
  prob: number;
  hierarchicalProb: number;
  score: number;
  rank: number;
}

export interface ScoredCity extends CityEntry {
  countryName: string;
  prob: number;
  hierarchicalProb: number;
  score: number;
  rank: number;
}

export interface ScoredVisualItem extends VisualProbeItem {
  prob: number;
  score: number;
}

export interface ScoredVisualAxis {
  id: string;
  title: string;
  items: ScoredVisualItem[];
  topItem: ScoredVisualItem;
}

export type ConfidenceLevel = 'High' | 'Medium' | 'Low';

export interface ConfidenceSummary {
  tier: 'High Signal' | 'Moderate Lead' | 'Ambiguous';
  levels: {
    country: ConfidenceLevel;
    region: ConfidenceLevel;
    city: ConfidenceLevel;
  };
  bimodalWarning?: {
    hotspotA: string;
    hotspotB: string;
    separationKm: number;
  };
  entropyNormalized: number; // 0 = completely certain, 1 = uniform
  top1Margin: number; // top1 - top2 probability
  top1Prob: number;
  brief: string;
}

export interface GeocellPoint {
  cellId: number;
  lat: number;
  lng: number;
  prob: number;
}

export interface GeocellHotspot extends GeocellPoint {
  nearestCity?: string;
  nearestCountry?: string;
  distanceToCityKm?: number;
}

export interface GeocellPrediction {
  source: 'streetclip-5k';
  numCells: number;
  lat: number;
  lng: number;
  topCellLat: number;
  topCellLng: number;
  topCellProb: number;
  spreadKm: number;
  hotspots: GeocellHotspot[];
  heatmap: GeocellPoint[];
  nearestCity?: string;
  nearestCountry?: string;
  distanceToCityKm?: number;
}

export interface AnalysisResult {
  imageEmbed: Float32Array;
  hasVisualClues: boolean;
  countries: ScoredCountry[];
  regionsGlobal: ScoredRegion[];
  regionsHierarchical: ScoredRegion[];
  citiesGlobal: ScoredCity[];
  citiesHierarchical: ScoredCity[];
  visualAxes: ScoredVisualAxis[];
  confidence: ConfidenceSummary;
  geocell?: GeocellPrediction;
  regionFilter?: RegionFilter;
  latencyMs: number;
  cropCount: number;
  mode: AnalysisMode;
  backend: ActiveBackend;
}

export interface CustomProbeResultItem {
  label: string;
  prompt: string;
  prob: number;
  score: number;
  rank: number;
}

export interface CustomProbeResult {
  items: CustomProbeResultItem[];
  latencyMs: number;
  backend: ActiveBackend;
}

export interface ExifMetadata {
  make?: string;
  model?: string;
  lensModel?: string;
  dateTimeOriginal?: string;
  focalLengthMm?: number;
  focalLength35mm?: number;
  hfovDeg?: number;
  orientation?: number;
  gps?: {
    lat: number;
    lng: number;
  };
  width?: number;
  height?: number;
}

export interface SamplePhoto {
  id: string;
  title: string;
  subtitle: string;
  url: string;
  hint?: string;
  expectedCountry?: string;
  expectedCity?: string;
}

export interface LoadProgress {
  stage: 'vision' | 'catalog' | 'geocells' | 'text' | 'ready';
  message: string;
  loadedBytes: number;
  totalBytes: number;
  cached?: boolean;
}

export type EvidenceStatus = 'observed' | 'read' | 'inferred' | 'computed';

export interface EvidenceEntry {
  id: string;
  kind: 'calling-code' | 'driving-side' | 'script' | 'plate' | 'area-code' | 'territory' | 'custom';
  label: string;
  detail: string;
  status: EvidenceStatus;
  countryCodes: string[];
  likelihoodRatio: number;
  active: boolean;
  source: 'lookup' | 'manual';
}

export interface ClueMatch {
  id: string;
  kind: EvidenceEntry['kind'];
  title: string;
  subtitle: string;
  countryCodes: string[];
  likelihoodRatio: number;
  status: EvidenceStatus;
}
