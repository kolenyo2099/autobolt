/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web/webgpu';
import { CLIPTokenizer, type PreTrainedTokenizer } from '@huggingface/transformers';
import { decodeLand, density, rankSquares, searchArea, topPlaces } from '../engine/area';
import { cellWeights, countryShares, namePlace, readAreas, reweight, unit, type Areas, type Town } from '../engine/locate';
import type { ActiveBackend, Analysis, LabelResult, Leads, LoadProgress, ModelSize } from '../engine/types';
import type { Weights } from '../engine/client';
import { numbers, wordKey, type Known } from '../engine/example';
import { CLUE_FACTOR, MODEL, WORD_MODEL } from '../engine/models';

const CACHE = 'autobolt-v3';

// The ONNX Runtime WebAssembly file comes from jsDelivr, pinned to the installed onnxruntime-web version (keep it
// in step with package.json). One thread means no SharedArrayBuffer, so the page needs no COOP/COEP headers.
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;

let base = '';
let areas: Areas | null = null;
let land: Uint8Array | null = null;
let towns: Town[] = [];
let vision: ort.InferenceSession | null = null;
let size: ModelSize | null = null; // of the model in use
let chosen: ModelSize = 'small';
let wordModel: { text: ort.InferenceSession; words: PreTrainedTokenizer } | null = null;
let backend: ActiveBackend = 'unknown';
let lastPicture: Float32Array | null = null;
let lastWeights: Float32Array | null = null;
let lastSize: ModelSize = 'small'; // of the model that read the photo
let lastKey = '';
let known: Known | null = null; // only in the example

const tell = (progress: LoadProgress) => self.postMessage({ type: 'progress', progress });

/** Downloads a file once and keeps it in this browser. */
async function keep(url: string, stage: LoadProgress['stage'], message: string, quiet = false): Promise<ArrayBuffer> {
  // Files of this site stay out of the copy: the areas and the model change together, and an old copy would not fit.
  const own = url.startsWith(base);
  const cache = !own && 'caches' in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = await cache?.match(url);
  if (hit) {
    const buf = await hit.arrayBuffer();
    if (!quiet) tell({ stage, message, loadedBytes: buf.byteLength, totalBytes: buf.byteLength, cached: true });
    return buf;
  }
  const r = await fetch(url, own ? { cache: 'no-cache' } : undefined);
  if (!r.ok || !r.body) throw new Error(`The file ${url.split('/').pop()} could not be downloaded (HTTP ${r.status})`);
  const total = Number(r.headers.get('content-length') || 0);
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let last = 0;
  for (const reader = r.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (!quiet && performance.now() - last > 120) {
      last = performance.now();
      tell({ stage, message, loadedBytes: loaded, totalBytes: Math.max(total, loaded) });
    }
  }
  const buf = await new Blob(chunks as BlobPart[]).arrayBuffer();
  // a full disk or private window only means the file is fetched again next time
  await cache?.put(url, new Response(buf.slice(0))).catch(() => {});
  return buf;
}

const file = (name: string) => new URL(name, base).href;

async function session(bytes: ArrayBuffer): Promise<ort.InferenceSession> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
  if (gpu && (await gpu.requestAdapter().catch(() => null))) {
    try {
      const s = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], logSeverityLevel: 3 });
      backend = 'webgpu';
      return s;
    } catch (e) {
      console.warn('AutoBolt: the graphics card could not run the model, using the processor instead.', e);
    }
  }
  backend = 'wasm';
  return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], logSeverityLevel: 3 });
}

async function load(url: string, wanted: ModelSize, learn: boolean) {
  base = url;
  if (!areas) {
    const [a, p, l, t] = await Promise.all([
      keep(file('models/areas.bin'), 'data', 'Loading the areas', true),
      keep(file('models/places.bin'), 'data', 'Loading the areas', true),
      keep(file('data/land.bin'), 'data', 'Loading the map', true),
      keep(file('data/towns.json'), 'data', 'Loading the towns', true),
    ]);
    areas = readAreas(a, p);
    land = decodeLand(new Uint8Array(l));
    towns = JSON.parse(new TextDecoder().decode(t));
  }
  if (learn) known ??= JSON.parse(new TextDecoder().decode(await keep(file('samples/known.json'), 'data', 'Loading the example', true))) as Known;
  chosen = wanted;
  if (!known) await loadModel();
  tell({ stage: 'ready', message: 'Ready', loadedBytes: 1, totalBytes: 1 });
  return { backend, names: areas.names };
}

async function loadModel() {
  if (size === chosen) return;
  const wanted = chosen;
  const bytes = await keep(MODEL[wanted].url, 'model', 'Downloading the model');
  tell({ stage: 'model', message: 'Preparing the model', loadedBytes: 0, totalBytes: 0 });
  size = null;
  await vision?.release();
  vision = await session(bytes);
  size = wanted;
  tell({ stage: 'ready', message: 'Ready', loadedBytes: 1, totalBytes: 1 });
}

async function embed(s: ort.InferenceSession, parts: Float32Array[]): Promise<Float32Array> {
  let sum: Float32Array | null = null;
  for (const part of parts) {
    const x = new ort.Tensor('float32', part, [1, 3, MODEL.side, MODEL.side]);
    const out = await s.run({ [s.inputNames[0]]: x });
    const v = unit((await (out.image_embeds ?? out[s.outputNames[0]]).getData()) as Float32Array);
    sum = sum ? sum.map((y, i) => y + v[i]) : v;
    x.dispose?.();
    for (const t of Object.values(out)) t.dispose?.();
  }
  return unit(sum!);
}

function leads(weights: Weights): Leads {
  if (!lastWeights || !areas || !land) throw new Error('No photo has been read yet');
  const sets = weights.clues.map((c) => new Set(c));
  const p = reweight(lastWeights, areas, (code) =>
    weights.only && code !== weights.only ? 0 : sets.reduce((f, s) => (s.has(code) ? f : f * CLUE_FACTOR), 1),
  );
  if (!p) throw new Error('nothing-left');
  const d = density(p, areas.cells, land, areas.spreadKm);
  const ranked = rankSquares(d, land);
  return {
    model: lastSize,
    density: d,
    areas: areas.levels[lastSize].map(({ of10, mass }) => ({ of10, ...searchArea(d, ranked, mass) })),
    places: topPlaces(p, areas.cells).map((q) => namePlace(q, p, areas!, towns)),
    countries: countryShares(p, areas),
  };
}

async function analyze(parts: Float32Array[], weights: Weights, key: string): Promise<Analysis> {
  const wanted = chosen;
  const kept = wanted === 'small' && known?.parts[key];
  if (!kept) await loadModel();
  if (!areas || (!kept && !vision)) throw new Error('The model is not loaded yet');
  const t = performance.now();
  lastPicture = kept ? numbers(kept) : await embed(vision!, parts);
  lastWeights = cellWeights(lastPicture, areas);
  lastSize = wanted;
  lastKey = key;
  return { ...leads(weights), backend, ms: performance.now() - t, parts: parts.length, ...(known && { key, picture: lastPicture }) };
}

/** "Compare the photo with your own words": the other half of the model reads each line. Loaded only when used. */
async function labels(lines: string[], asPlaces: boolean): Promise<LabelResult> {
  const picture = lastPicture;
  if (!picture) throw new Error('No photo has been read yet');
  const kept = lastSize === 'small' && known?.words[wordKey(lastKey, lines, asPlaces)];
  if (kept) return kept;
  if (!wordModel) {
    const [text, words, setup] = [
      await keep(WORD_MODEL.url, 'labels', 'Downloading the word model'),
      await keep(file('models/tokenizer/tokenizer.json'), 'labels', 'Loading the word list', true),
      await keep(file('models/tokenizer/tokenizer_config.json'), 'labels', 'Loading the word list', true),
    ];
    const json = (b: ArrayBuffer) => JSON.parse(new TextDecoder().decode(b));
    const was = backend;
    wordModel = { text: await session(text), words: new CLIPTokenizer(json(words), json(setup)) };
    backend = was;
  }
  tell({ stage: 'labels', message: 'Comparing', loadedBytes: 0, totalBytes: 0 });
  const { input_ids, attention_mask } = wordModel.words(
    lines.map((l) => (asPlaces ? `A Street View photo in ${l}.` : l)),
    { padding: true, truncation: true, max_length: 77, return_tensor: false },
  ) as { input_ids: number[][]; attention_mask: number[][] };
  const n = lines.length;
  const ids = new BigInt64Array(n * 77).fill(49407n);
  const mask = new BigInt64Array(n * 77);
  input_ids.forEach((row, i) => row.forEach((v, j) => { ids[i * 77 + j] = BigInt(v); mask[i * 77 + j] = BigInt(attention_mask[i][j] ?? 1); }));
  const out = await wordModel.text.run({ input_ids: new ort.Tensor('int64', ids, [n, 77]), attention_mask: new ort.Tensor('int64', mask, [n, 77]) });
  const vectors = (await (out.text_embeds ?? out[wordModel.text.outputNames[0]]).getData()) as Float32Array;
  const dim = vectors.length / n;
  const score = lines.map((_, i) => 100 * unit(vectors.subarray(i * dim, (i + 1) * dim)).reduce((s, v, j) => s + v * picture[j], 0));
  const top = Math.max(...score);
  const e = score.map((s) => Math.exp(s - top));
  const sum = e.reduce((s, v) => s + v, 0);
  return { items: lines.map((label, i) => ({ label, share: e[i] / sum })).sort((a, b) => b.share - a.share) };
}

self.onmessage = async ({ data }: MessageEvent) => {
  try {
    const result =
      data.type === 'load' ? await load(data.base, data.size, data.learn)
      : data.type === 'analyze' ? await analyze(data.parts, data.weights, data.key)
      : data.type === 'again' ? leads(data.weights)
      : data.type === 'labels' ? await labels(data.labels, data.asPlaces)
      : data.type === 'forget' && 'caches' in self ? void (await Promise.all((await caches.keys()).filter((k) => k.startsWith('autobolt-')).map((k) => caches.delete(k))))
      : undefined;
    self.postMessage({ id: data.id, ok: true, result });
  } catch (e) {
    self.postMessage({ id: data.id, ok: false, error: e instanceof Error ? e.message : String(e) });
  }
};
