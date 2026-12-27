import { MODEL } from './models';
import type { Framing, RoiRect } from './types';

/** What a model expects: a square of `size` pixels, its colours scaled by `mean` and `std`. */
interface Input {
  size: number;
  mean: readonly number[];
  std: readonly number[];
}
const MAIN: Input = { size: MODEL.size, mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5] };
const WORDS: Input = { size: 336, mean: [0.48145466, 0.4578275, 0.40821073], std: [0.26862954, 0.26130258, 0.27577711] };

function canvasOf(width: number, height: number) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('The browser gave no canvas to read the photo with');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return { canvas, ctx };
}

// The models were trained on pictures scaled down by Pillow. A canvas scales differently enough to cost accuracy
// (EXPERIMENT_LOG.md §8), so Pillow's two filters are done here.
const cubic = (x: number) => (x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? -0.5 * (((x - 5) * x + 8) * x - 4) : 0);
const linear = (x: number) => Math.max(0, 1 - x);

/** Scales every line of an RGB picture from `from` to `to` pixels and turns the picture on its side. */
function scaleLines(src: Float32Array, from: number, to: number, lines: number, filter: (x: number) => number, reach: number): Float32Array {
  const scale = from / to;
  const wide = Math.max(scale, 1);
  const out = new Float32Array(lines * to * 3);
  for (let o = 0; o < to; o++) {
    const middle = (o + 0.5) * scale;
    const lo = Math.max(0, Math.floor(middle - reach * wide + 0.5));
    const hi = Math.min(from, Math.floor(middle + reach * wide + 0.5));
    const w: number[] = [];
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += w[i - lo] = filter(Math.abs((i - middle + 0.5) / wide));
    for (let l = 0; l < lines; l++)
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let i = lo; i < hi; i++) v += w[i - lo] * src[(l * from + i) * 3 + c];
        out[(o * lines + l) * 3 + c] = Math.min(255, Math.max(0, Math.round(v / sum))); // Pillow rounds after each pass
      }
  }
  return out;
}

/** One piece of the photo, scaled to `w` × `h` pixels and turned into the numbers the model reads. */
function piece(bitmap: ImageBitmap, box: RoiRect, w: number, h: number, crop: { x: number; y: number }, to: Input): Float32Array {
  const sx = Math.min(bitmap.width - 1, Math.max(0, Math.round(box.x * bitmap.width)));
  const sy = Math.min(bitmap.height - 1, Math.max(0, Math.round(box.y * bitmap.height)));
  const sw = Math.min(bitmap.width - sx, Math.max(8, Math.round(box.w * bitmap.width)));
  const sh = Math.min(bitmap.height - sy, Math.max(8, Math.round(box.h * bitmap.height)));
  // a large photo is first brought to about four times the final size, which is much faster
  const pre = Math.min(1, (4 * Math.max(w, h)) / Math.max(sw, sh));
  const iw = Math.max(1, Math.round(sw * pre));
  const ih = Math.max(1, Math.round(sh * pre));
  const { ctx } = canvasOf(iw, ih);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, iw, ih);
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, iw, ih);
  const rgba = ctx.getImageData(0, 0, iw, ih).data;
  const rgb = new Float32Array(iw * ih * 3);
  for (let i = 0; i < iw * ih; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = rgba[i * 4 + c];
  const [filter, reach] = to === WORDS ? [cubic, 2] : [linear, 1];
  const small = scaleLines(scaleLines(rgb, iw, w, ih, filter, reach), ih, h, w, filter, reach);
  const n = to.size * to.size;
  const out = new Float32Array(3 * n);
  for (let y = 0; y < to.size; y++)
    for (let x = 0; x < to.size; x++)
      for (let c = 0; c < 3; c++) out[c * n + y * to.size + x] = (small[((y + crop.y) * w + x + crop.x) * 3 + c] / 255 - to.mean[c]) / to.std[c];
  return out;
}

const NO_CROP = { x: 0, y: 0 };
const WHOLE: RoiRect = { x: 0, y: 0, w: 1, h: 1 };

/** The pieces of the photo the model looks at. The whole photo is squeezed into a square, so nothing is cut off. */
export function partsOf(bitmap: ImageBitmap, framing: Framing, box: RoiRect): Float32Array[] {
  const { width: w, height: h } = bitmap;
  const s = MAIN.size;
  if (framing === 'box') return [piece(bitmap, box, s, s, NO_CROP, MAIN)];
  if (framing === 'whole') return [piece(bitmap, WHOLE, s, s, NO_CROP, MAIN)];
  const side = Math.min(w, h);
  return [0, 0.5, 1].map((t) => piece(bitmap, { x: ((w - side) * t) / w, y: ((h - side) * t) / h, w: side / w, h: side / h }, s, s, NO_CROP, MAIN));
}

/** For the word model: the largest square in the middle of the photo. */
export function wordPart(bitmap: ImageBitmap): Float32Array {
  const { width: w, height: h } = bitmap;
  const s = WORDS.size;
  const sw = w <= h ? s : Math.floor((s * w) / h);
  const sh = h < w ? s : Math.floor((s * h) / w);
  return piece(bitmap, WHOLE, sw, sh, { x: Math.floor((sw - s) / 2), y: Math.floor((sh - s) / 2) }, WORDS);
}

/** The photo mirrored, for reposts in which writing reads backwards. */
export async function mirror(bitmap: ImageBitmap): Promise<ImageBitmap> {
  const { canvas, ctx } = canvasOf(bitmap.width, bitmap.height);
  ctx.translate(bitmap.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(bitmap, 0, 0);
  return createImageBitmap(canvas);
}

export interface Edge {
  label: string;
  box: RoiRect;
  picture: string;
}

/** Enlarged corners and edges, where small signs and number plates often are. */
export function edgesOf(bitmap: ImageBitmap): Edge[] {
  const third = [0, 0.33, 0.66];
  const names = [['Top left', 'Top', 'Top right'], ['Left', '', 'Right'], ['Bottom left', 'Bottom', 'Bottom right']];
  const { canvas, ctx } = canvasOf(180, 180);
  return names.flatMap((row, r) =>
    row.flatMap((label, c) => {
      if (!label) return [];
      const box = { x: third[c], y: third[r], w: 0.34, h: 0.34 };
      ctx.drawImage(bitmap, box.x * bitmap.width, box.y * bitmap.height, box.w * bitmap.width, box.h * bitmap.height, 0, 0, 180, 180);
      return [{ label, box, picture: canvas.toDataURL('image/jpeg', 0.88) }];
    }),
  );
}
