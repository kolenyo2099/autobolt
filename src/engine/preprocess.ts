import type { RoiRect } from './types';

export const CLIP_SIZE = 336;
// Official CLIP / OSV-5M normalization constants
const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073] as const;
const CLIP_STD = [0.26862954, 0.26130258, 0.27577711] as const;

function createWorkCanvas(width: number, height: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Failed to acquire 2D canvas context for CLIP preprocessing');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return { canvas, ctx };
}


// Pillow-style antialiased bicubic resample (what StreetCLIP/CLIPProcessor saw in training). Canvas drawImage
// downscaling differs enough to cost ~80 km median geocell error on the held-out test (EXPERIMENT_LOG.md §8).
function bicubic(x: number): number {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

/** 1-D resample of `lines` RGB lines; `step`/`lineStep` are element offsets between pixels / lines. */
function resampleAxis(
  src: Float32Array, inLen: number, outLen: number, lines: number,
  step: number, lineStep: number, outStep: number, outLineStep: number,
): Float32Array {
  const scale = inLen / outLen;
  const fs = Math.max(scale, 1);
  const support = 2 * fs;
  const out = new Float32Array(lines * outLen * 3);
  for (let o = 0; o < outLen; o++) {
    const center = (o + 0.5) * scale;
    const lo = Math.max(0, Math.floor(center - support + 0.5));
    const hi = Math.min(inLen, Math.floor(center + support + 0.5));
    const w = new Float32Array(hi - lo);
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += w[i - lo] = bicubic((i - center + 0.5) / fs);
    for (let l = 0; l < lines; l++) {
      for (let c = 0; c < 3; c++) {
        let acc = 0;
        for (let i = lo; i < hi; i++) acc += w[i - lo] * src[l * lineStep + i * step + c];
        // Pillow rounds and clips to uint8 after each pass
        out[l * outLineStep + o * outStep + c] = Math.min(255, Math.max(0, Math.round(acc / sum)));
      }
    }
  }
  return out;
}

/** Source rect of `bitmap` resized to outW x outH, as interleaved RGB floats (0-255). */
function resampleRegion(
  bitmap: ImageBitmap, sx: number, sy: number, sw: number, sh: number, outW: number, outH: number,
): Float32Array {
  // ponytail: big photos are first pre-reduced by canvas to 4x the target (like Pillow's reducing_gap),
  // so a 12 MP phone photo costs ~1/10 the time; the exact bicubic pass still does the final resample.
  const pre = Math.min(1, (4 * Math.max(outW, outH)) / Math.max(sw, sh));
  const iw = Math.max(outW, Math.round(sw * pre));
  const ih = Math.max(outH, Math.round(sh * pre));
  const { ctx } = createWorkCanvas(iw, ih);
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, iw, ih);
  const rgba = ctx.getImageData(0, 0, iw, ih).data;
  [sw, sh] = [iw, ih];
  const rgb = new Float32Array(sw * sh * 3);
  for (let i = 0, p = 0; i < sw * sh; i++, p += 4) {
    rgb[i * 3] = rgba[p];
    rgb[i * 3 + 1] = rgba[p + 1];
    rgb[i * 3 + 2] = rgba[p + 2];
  }
  // horizontal: sh lines of sw px -> sh lines of outW px; vertical: outW columns of sh px -> outH px
  const h = resampleAxis(rgb, sw, outW, sh, 3, sw * 3, 3, outW * 3);
  return resampleAxis(h, sh, outH, outW, outW * 3, 3, outW * 3, 3);
}

/** size x size window at (offsetX, offsetY) of an interleaved RGB image of width `w`, normalized NCHW. */
function cropToClipTensor(rgb: Float32Array, w: number, offsetX: number, offsetY: number, size: number): Float32Array {
  const hw = size * size;
  const out = new Float32Array(3 * hw);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = ((y + offsetY) * w + (x + offsetX)) * 3;
      const i = y * size + x;
      for (let c = 0; c < 3; c++) out[c * hw + i] = (rgb[p + c] / 255 - CLIP_MEAN[c]) / CLIP_STD[c];
    }
  }
  return out;
}

/**
 * Standard CLIP preprocessing:
 * 1. Resize shortest edge to `size` (336 for StreetCLIP, 224 for OSV-5M Baseline)
 * 2. Center crop size x size
 * 3. Rescale [0,1] and normalize with CLIP mean/std into NCHW Float32Array
 */
export function preprocessCenterCrop(bitmap: ImageBitmap, size = CLIP_SIZE): Float32Array {
  const { width, height } = bitmap;
  const short = Math.min(width, height);
  // HF get_resize_output_image_size: short side = size, long side truncated
  const scaledW = width <= height ? size : Math.floor((size * width) / short);
  const scaledH = height < width ? size : Math.floor((size * height) / short);
  const rgb = resampleRegion(bitmap, 0, 0, width, height, scaledW, scaledH);
  return cropToClipTensor(rgb, scaledW, Math.floor((scaledW - size) / 2), Math.floor((scaledH - size) / 2), size);
}

/**
 * Multi-crop preprocessing (3 spatial crops along the long axis when aspect ratio > 1.15).
 */
export function preprocessMultiCrop(bitmap: ImageBitmap, size = CLIP_SIZE): Float32Array[] {
  const { width, height } = bitmap;
  const aspect = Math.max(width, height) / Math.min(width, height);
  if (aspect <= 1.15) {
    return [preprocessCenterCrop(bitmap, size)];
  }

  const short = Math.min(width, height);
  const scaledW = width <= height ? size : Math.floor((size * width) / short);
  const scaledH = height < width ? size : Math.floor((size * height) / short);
  const rgb = resampleRegion(bitmap, 0, 0, width, height, scaledW, scaledH);

  const crops: Float32Array[] = [];
  for (const t of [0, 0.5, 1]) {
    const offsetX = scaledW > size ? Math.round((scaledW - size) * t) : 0;
    const offsetY = scaledH > size ? Math.round((scaledH - size) * t) : 0;
    crops.push(cropToClipTensor(rgb, scaledW, offsetX, offsetY, size));
  }

  return crops;
}

/**
 * Region-of-Interest preprocessing: extracts the normalized rectangle [x, y, w, h]
 * from the source image and fits/center-crops it to size x size.
 */
export function preprocessRoiCrop(
  bitmap: ImageBitmap,
  roi: RoiRect,
  size = CLIP_SIZE,
): Float32Array {
  const sx = Math.max(0, Math.min(bitmap.width - 1, Math.round(roi.x * bitmap.width)));
  const sy = Math.max(0, Math.min(bitmap.height - 1, Math.round(roi.y * bitmap.height)));
  const sw = Math.max(8, Math.min(bitmap.width - sx, Math.round(roi.w * bitmap.width)));
  const sh = Math.max(8, Math.min(bitmap.height - sy, Math.round(roi.h * bitmap.height)));

  const short = Math.min(sw, sh);
  const scaledW = Math.max(size, sw <= sh ? size : Math.floor((size * sw) / short));
  const scaledH = Math.max(size, sh < sw ? size : Math.floor((size * sh) / short));
  const rgb = resampleRegion(bitmap, sx, sy, sw, sh, scaledW, scaledH);
  return cropToClipTensor(rgb, scaledW, Math.floor((scaledW - size) / 2), Math.floor((scaledH - size) / 2), size);
}

/**
 * Extracts a tightly packed RGB image scaled to at most `maxDim` on the longest side,
 * with dimensions rounded to multiples of 32 for bounded Qwen-VL visual token counts.
 * When an ROI box is supplied, small regions are upscaled up to 2.5x (capped at maxDim)
 * so street signs and text remain sharp for OCR.
 */
export function extractVlmImageRgb(
  bitmap: ImageBitmap,
  roi?: RoiRect | null,
  maxDim = 448,
): {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  previewUrl: string;
  isCropped: boolean;
} {
  const isCropped = Boolean(roi);
  const sx = roi ? Math.max(0, Math.min(bitmap.width - 1, Math.round(roi.x * bitmap.width))) : 0;
  const sy = roi ? Math.max(0, Math.min(bitmap.height - 1, Math.round(roi.y * bitmap.height))) : 0;
  const sw = roi
    ? Math.max(16, Math.min(bitmap.width - sx, Math.round(roi.w * bitmap.width)))
    : bitmap.width;
  const sh = roi
    ? Math.max(16, Math.min(bitmap.height - sy, Math.round(roi.h * bitmap.height)))
    : bitmap.height;

  const maxUpscale = roi ? 2.5 : 1;
  const scale = Math.min(maxUpscale, maxDim / Math.max(sw, sh));
  const round32 = (v: number) => Math.max(64, Math.min(maxDim, Math.round((v * scale) / 32) * 32));
  const width = round32(sw);
  const height = round32(sh);

  const { canvas, ctx } = createWorkCanvas(width, height);
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const previewUrl = canvas.toDataURL('image/jpeg', 0.85);

  const pixelCount = width * height;
  const data = new Uint8ClampedArray(pixelCount * 3);
  for (let i = 0, p = 0, q = 0; i < pixelCount; i++, p += 4, q += 3) {
    data[q] = rgba[p];
    data[q + 1] = rgba[p + 1];
    data[q + 2] = rgba[p + 2];
  }
  return { data, width, height, previewUrl, isCropped };
}

export interface EdgeCornerCrop {
  id: string;
  label: string;
  roi: RoiRect;
  dataUrl: string;
}

/**
 * Produces a horizontally mirrored ImageBitmap (useful for flipped street/dashcam reposts).
 */
export async function flipBitmapHorizontal(bitmap: ImageBitmap): Promise<ImageBitmap> {
  const { canvas, ctx } = createWorkCanvas(bitmap.width, bitmap.height);
  ctx.translate(bitmap.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(bitmap, 0, 0);
  return createImageBitmap(canvas);
}

/**
 * Generates 8 zoomed edge & corner crops matching geo-sleuth's edge-scan habit
 * so analysts can inspect overlooked signs, plates, poles, and corners.
 */
export function generateEdgeCornerCrops(bitmap: ImageBitmap): EdgeCornerCrop[] {
  const defs: Array<{ id: string; label: string; roi: RoiRect }> = [
    { id: 'tl', label: 'Top-Left Corner', roi: { x: 0, y: 0, w: 0.34, h: 0.34 } },
    { id: 't', label: 'Top Edge', roi: { x: 0.33, y: 0, w: 0.34, h: 0.32 } },
    { id: 'tr', label: 'Top-Right Corner', roi: { x: 0.66, y: 0, w: 0.34, h: 0.34 } },
    { id: 'l', label: 'Left Edge', roi: { x: 0, y: 0.33, w: 0.34, h: 0.34 } },
    { id: 'r', label: 'Right Edge', roi: { x: 0.66, y: 0.33, w: 0.34, h: 0.34 } },
    { id: 'bl', label: 'Bottom-Left Corner', roi: { x: 0, y: 0.66, w: 0.34, h: 0.34 } },
    { id: 'b', label: 'Bottom Edge', roi: { x: 0.33, y: 0.68, w: 0.34, h: 0.32 } },
    { id: 'br', label: 'Bottom-Right Corner', roi: { x: 0.66, y: 0.66, w: 0.34, h: 0.34 } },
  ];

  const thumbSize = 180;
  const { canvas, ctx } = createWorkCanvas(thumbSize, thumbSize);

  return defs.map((def) => {
    const sx = Math.round(def.roi.x * bitmap.width);
    const sy = Math.round(def.roi.y * bitmap.height);
    const sw = Math.max(8, Math.round(def.roi.w * bitmap.width));
    const sh = Math.max(8, Math.round(def.roi.h * bitmap.height));
    ctx.clearRect(0, 0, thumbSize, thumbSize);
    ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, thumbSize, thumbSize);
    return {
      ...def,
      dataUrl: canvas.toDataURL('image/jpeg', 0.88),
    };
  });
}
