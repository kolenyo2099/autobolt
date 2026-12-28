import type { Framing, LabelResult, RoiRect } from './types';

/**
 * "Learn it step by step" (../learn/?autobolt) opens this page with ?learn. Its example needs no download: what the model
 * made of the photo is in samples/known.json, recorded with scripts/record_example.cjs. That is used only with ?learn, and
 * only for exactly the same photo, part and words. Everything else goes to the model as usual.
 */
export const LEARN = new URLSearchParams(globalThis.location?.search).has('learn');

export interface Known {
  /** The numbers the model turned each part of the photo into, as base64 of 32-bit floats. */
  parts: Record<string, string>;
  words: Record<string, LabelResult>;
}

/** Start of the photo's SHA-256. */
export async function printOf(file: Blob): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer()));
  return [...h.subarray(0, 8)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export const partKey = (photo: string, framing: Framing, box: RoiRect, mirrored: boolean): string =>
  [photo, framing === 'box' ? `box ${[box.x, box.y, box.w, box.h].map((v) => v.toFixed(2)).join(' ')}` : framing, mirrored && 'mirrored'].filter(Boolean).join(', ');
export const wordKey = (part: string, lines: string[], asPlaces: boolean): string => [part, asPlaces ? 'places' : 'words', ...lines].join(' | ');

export function numbers(base64: string): Float32Array {
  return new Float32Array(Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)).buffer);
}
