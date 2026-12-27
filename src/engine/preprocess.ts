import { MODEL } from './models';
import type { Framing, RoiRect } from './types';

// what StreetCLIP expects: a square of this many pixels, its colours scaled like this
const SIZE = MODEL.side;
const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];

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

// The model was trained on pictures scaled down by Pillow. A canvas scales differently enough to cost accuracy
// (EXPERIMENT_LOG.md §8), so Pillow's filter is done here.
const cubic = (x: number) => (x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? -0.5 * (((x - 5) * x + 8) * x - 4) : 0);

/** Scales every line of an RGB picture from `from` to `to` pixels and turns the picture on its side. */
function scaleLines(src: Float32Array, from: number, to: number, lines: number): Float32Array {
  const scale = from / to;
  const wide = Math.max(scale, 1);
  const out = new Float32Array(lines * to * 3);
  for (let o = 0; o < to; o++) {
    const middle = (o + 0.5) * scale;
    const lo = Math.max(0, Math.floor(middle - 2 * wide + 0.5));
    const hi = Math.min(from, Math.floor(middle + 2 * wide + 0.5));
    const w: number[] = [];
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += w[i - lo] = cubic(Math.abs((i - middle + 0.5) / wide));
    for (let l = 0; l < lines; l++)
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let i = lo; i < hi; i++) v += w[i - lo] * src[(l * from + i) * 3 + c];
        out[(o * lines + l) * 3 + c] = Math.min(255, Math.max(0, Math.round(v / sum))); // Pillow rounds after each pass
      }
  }
  return out;
}

/** One piece of the photo, scaled to `w` × `h` pixels, its middle square turned into the numbers the model reads. */
function piece(bitmap: ImageBitmap, box: RoiRect, w = SIZE, h = SIZE): Float32Array {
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
  const small = scaleLines(scaleLines(rgb, iw, w, ih), ih, h, w);
  const left = Math.floor((w - SIZE) / 2);
  const top = Math.floor((h - SIZE) / 2);
  const n = SIZE * SIZE;
  const out = new Float32Array(3 * n);
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++)
      for (let c = 0; c < 3; c++) out[c * n + y * SIZE + x] = (small[((y + top) * w + x + left) * 3 + c] / 255 - MEAN[c]) / STD[c];
  return out;
}

const WHOLE: RoiRect = { x: 0, y: 0, w: 1, h: 1 };

/** The pieces of the photo the model looks at. A drawn box is squeezed into a square, so nothing of it is cut off. */
export function partsOf(bitmap: ImageBitmap, framing: Framing, box: RoiRect): Float32Array[] {
  const { width: w, height: h } = bitmap;
  if (framing === 'box') return [piece(bitmap, box)];
  // the same steps as for the photos it learned from (shape_up in scripts/areas/teach.py)
  if (framing === 'middle') return [piece(bitmap, WHOLE, w <= h ? SIZE : Math.floor((SIZE * w) / h), h < w ? SIZE : Math.floor((SIZE * h) / w))];
  const side = Math.min(w, h);
  return [0, 0.5, 1].map((t) => piece(bitmap, { x: ((w - side) * t) / w, y: ((h - side) * t) / h, w: side / w, h: side / h }));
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
