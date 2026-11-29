import type { AnalysisMode, AnalysisResult, RoiRect } from '../engine/types';

function wrapText(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, maxWidth: number, lh: number): number {
  let line = '';
  for (const word of text.split(/\s+/)) {
    const test = line ? `${line} ${word}` : word;
    if (ctx.measureText(test).width > maxWidth && line) {
      ctx.fillText(line, x, y);
      line = word;
      y += lh;
    } else line = test;
  }
  if (line) ctx.fillText(line, x, y);
  return y + lh;
}

/** Renders the map SVG to an image, resolving the CSS custom properties it uses. */
async function svgToImage(svgEl: SVGSVGElement): Promise<HTMLImageElement | null> {
  const css = getComputedStyle(document.documentElement);
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', '960');
  clone.setAttribute('height', '500');
  const raw = new XMLSerializer()
    .serializeToString(clone)
    .replace(/var\((--[\w-]+)\)/g, (_, name: string) => css.getPropertyValue(name).trim() || '#888');
  const url = URL.createObjectURL(new Blob([raw], { type: 'image/svg+xml;charset=utf-8' }));
  const img = await new Promise<HTMLImageElement | null>((resolve) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => resolve(null);
    el.src = url;
  });
  URL.revokeObjectURL(url);
  return img;
}

export async function downloadEvidenceSheetPng(params: {
  imageBitmap: ImageBitmap;
  imageName: string;
  mode: AnalysisMode;
  roi: RoiRect;
  mapSvgEl: SVGSVGElement | null;
  result: AnalysisResult;
  measured: string;
}): Promise<void> {
  const W = 1600;
  const H = 1000;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const sans = '"Public Sans", system-ui, sans-serif';
  const mono = '"Red Hat Mono", ui-monospace, monospace';

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#0f1720';
  ctx.font = `700 24px ${sans}`;
  ctx.fillText(`AutoBolt leads: ${params.imageName}`, 32, 46);
  ctx.fillStyle = '#4b5563';
  ctx.font = `14px ${sans}`;
  ctx.fillText(`Generated ${new Date().toISOString().slice(0, 16).replace('T', ' ')} UTC in the browser. These are leads, not a location.`, 32, 72);

  // Photo, left
  const bmp = params.imageBitmap;
  const scale = Math.min(720 / bmp.width, 500 / bmp.height);
  const pw = bmp.width * scale;
  const ph = bmp.height * scale;
  ctx.drawImage(bmp, 32, 96, pw, ph);
  if (params.mode === 'roi') {
    ctx.strokeStyle = '#c8102e';
    ctx.lineWidth = 3;
    const r = params.roi;
    ctx.strokeRect(32 + r.x * pw, 96 + r.y * ph, r.w * pw, r.h * ph);
  }

  // Map, right
  if (params.mapSvgEl) {
    const img = await svgToImage(params.mapSvgEl);
    if (img) ctx.drawImage(img, 784, 96, 784, 408);
  }

  // Text, bottom
  let y = 640;
  const g = params.result.geocell;
  ctx.fillStyle = '#0f1720';
  ctx.font = `700 20px ${sans}`;
  if (g) {
    ctx.fillText(`Model estimate: ${g.lat.toFixed(4)}, ${g.lng.toFixed(4)}${g.nearestCity ? `, nearest listed city ${g.nearestCity}, ${g.nearestCountry}` : ''}`, 32, y);
    y += 30;
  }
  ctx.fillStyle = '#4b5563';
  ctx.font = `15px ${sans}`;
  y = wrapText(ctx, params.measured, 32, y, 1530, 22) + 10;

  ctx.fillStyle = '#0f1720';
  ctx.font = `700 15px ${sans}`;
  ctx.fillText('Ranked leads', 32, y);
  ctx.fillText('Countries', 900, y);
  ctx.font = `14px ${mono}`;
  ctx.fillStyle = '#4b5563';
  g?.hotspots.forEach((h, i) =>
    ctx.fillText(`${i + 1}. ${h.lat.toFixed(3)}, ${h.lng.toFixed(3)}  ${h.nearestCity ? `near ${h.nearestCity}, ${h.nearestCountry}` : ''}`, 32, y + 26 + i * 24),
  );
  params.result.countries.slice(0, 5).forEach((c, i) =>
    ctx.fillText(`${i + 1}. ${c.name}  ${(c.prob * 100).toFixed(1)}%`, 900, y + 26 + i * 24),
  );

  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) return;
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `autobolt-sheet-${Date.now()}.png`;
  a.click();
  URL.revokeObjectURL(url);
}
