import type { MapArea } from '../components/AreaMap';
import type { CountryShare, NamedPlace } from './locate';

export type ActiveBackend = 'webgpu' | 'wasm' | 'unknown';
/** The same model, compressed more or less. */
export type ModelSize = 'small' | 'large';
/** Which part of the photo the model looks at. */
export type Framing = 'middle' | 'wide' | 'box';

export interface RoiRect {
  x: number; // 0 to 1
  y: number;
  w: number;
  h: number;
}

export interface Leads {
  /** The one that read the photo. */
  model: ModelSize;
  /** Weight per km² on the quarter-degree grid of area.ts. */
  density: Float32Array;
  areas: MapArea[];
  places: NamedPlace[];
  countries: CountryShare[];
}

export interface Analysis extends Leads {
  backend: ActiveBackend;
  ms: number;
  parts: number;
  /** Only in the example, to record it. */
  key?: string;
  picture?: Float32Array;
}

export interface LabelResult {
  items: Array<{ label: string; share: number }>;
}

export interface ExifMetadata {
  make?: string;
  model?: string;
  /** As written in the file, in the camera's own clock. */
  taken?: string;
  /** Offset from UTC, when the file names one. */
  offset?: string;
  focalLength35mm?: number;
  hfovDeg?: number;
  gps?: { lat: number; lng: number };
}

export interface SamplePhoto {
  id: string;
  title: string;
  subtitle: string;
  url: string;
}

export interface LoadProgress {
  stage: 'model' | 'data' | 'labels' | 'ready';
  message: string;
  loadedBytes: number;
  totalBytes: number;
  cached?: boolean;
}

export interface Clue {
  id: string;
  title: string;
  detail: string;
  /** Countries the clue fits. */
  codes: string[];
}

export interface AppliedClue extends Clue {
  active: boolean;
}
