/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web/webgpu';
import { CLIPTokenizer, type PreTrainedTokenizer } from '@huggingface/transformers';
import {
  decodeFloat16Array,
  l2Normalize,
  scoreImageEmbedding,
  scoreWithTemperature,
} from '../engine/scoring';
import type {
  ActiveBackend,
  AnalysisMode,
  AnalysisResult,
  BackendMode,
  CustomProbeResult,
  VisionPrecision,
  LeadsCatalog,
  LoadProgress,
  RegionFilter,
} from '../engine/types';

const CACHE_NAME = 'autobolt-v2';

// Configure ONNX Runtime Web assets dynamically relative to the app root URL
let assetBaseUrl = new URL('../', self.location.href).href;

function resolveAsset(relPath: string): string {
  return new URL(relPath.replace(/^\//, ''), assetBaseUrl).href;
}

// The ONNX Runtime WebAssembly file is 27 MiB, over the site's 25 MiB file limit, so it and its loader come
// from jsDelivr, pinned to the installed onnxruntime-web version (keep it in step with package.json).
// One thread means no SharedArrayBuffer, so the page needs no COOP/COEP headers. WebGPU does the work where
// available; the single-threaded WASM path is the slow fallback.
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;

interface InitRequest {
  type: 'init';
  id: number;
  backendMode: BackendMode;
  visionPrecision?: VisionPrecision;
  baseUrl?: string;
}

interface AnalyzeRequest {
  type: 'analyze';
  id: number;
  crops336: Float32Array[];
  mode: AnalysisMode;
  regionFilter?: RegionFilter;
}

interface RescoreRequest {
  type: 'rescore';
  id: number;
  regionFilter?: RegionFilter;
}

interface CustomProbeRequest {
  type: 'customProbe';
  id: number;
  imageEmbed: Float32Array;
  labels: string[];
  useStreetTemplate: boolean;
}

interface ClearCacheRequest {
  type: 'clearCache';
  id: number;
}

type WorkerRequest =
  | InitRequest
  | AnalyzeRequest
  | RescoreRequest
  | CustomProbeRequest
  | ClearCacheRequest;

let visionSession: ort.InferenceSession | null = null;
let textSession: ort.InferenceSession | null = null;
let tokenizer: PreTrainedTokenizer | null = null;
let catalog: LeadsCatalog | null = null;
let embeddingsF32: Float32Array | null = null;
let geocellHeadF32: Float32Array | null = null;
let geocellCoordsF32: Float32Array | null = null;
let activeBackendMode: BackendMode = 'auto';
let activeBackend: ActiveBackend = 'unknown';

let lastRawAnalysis: {
  mode: AnalysisMode;
  cropCount: number;
  imageEmbed: Float32Array;
} | null = null;

function postProgress(progress: LoadProgress) {
  self.postMessage({ type: 'progress', progress });
}

async function fetchCachedArrayBuffer(
  url: string,
  stage: LoadProgress['stage'],
  label: string,
): Promise<ArrayBuffer> {
  const cache = 'caches' in self ? await caches.open(CACHE_NAME) : null;
  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const buf = await cached.arrayBuffer();
      postProgress({
        stage,
        message: `${label} (from browser cache)`,
        loadedBytes: buf.byteLength,
        totalBytes: buf.byteLength,
        cached: true,
      });
      return buf;
    }
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} fetching ${url}`);
  }

  const totalBytes = Number(response.headers.get('content-length') || 0);
  const reader = response.body?.getReader();

  if (!reader) {
    const buf = await response.arrayBuffer();
    if (cache) {
      await cache.put(
        url,
        new Response(buf.slice(0), {
          headers: { 'content-type': response.headers.get('content-type') || 'application/octet-stream' },
        }),
      );
    }
    return buf;
  }

  const chunks: Uint8Array[] = [];
  let loadedBytes = 0;
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loadedBytes += value.byteLength;
      const now = performance.now();
      if (now - lastEmit > 110) {
        lastEmit = now;
        postProgress({
          stage,
          message: label,
          loadedBytes,
          totalBytes: totalBytes || loadedBytes,
          cached: false,
        });
      }
    }
  }

  const merged = new Uint8Array(loadedBytes);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  postProgress({
    stage,
    message: label,
    loadedBytes,
    totalBytes: totalBytes || loadedBytes,
    cached: false,
  });

  if (cache) {
    await cache.put(
      url,
      new Response(merged.buffer.slice(0), {
        headers: { 'content-type': response.headers.get('content-type') || 'application/octet-stream' },
      }),
    );
  }

  return merged.buffer;
}

// The .onnx files are over the site's 25 MiB file limit, so they load from Hugging Face, pinned to one commit
// so the weights cannot change under the measured accuracy figures. Change the hash only after re-measuring.
const MODEL_CDN =
  'https://huggingface.co/kolenyo/autobolt-models/resolve/5db26d38877b1db399c73efcf2deb8158ae2700a/';

function fetchCachedModelBuffer(
  file: string,
  stage: LoadProgress['stage'],
  label: string,
): Promise<ArrayBuffer> {
  return fetchCachedArrayBuffer(MODEL_CDN + file, stage, label);
}

async function hasWebGpuAdapter(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown | null> } }).gpu;
    if (!gpu) return false;
    const adapter = await gpu.requestAdapter();
    return adapter != null;
  } catch {
    return false;
  }
}

async function createOrtSession(
  modelBytes: ArrayBuffer,
  mode: BackendMode,
): Promise<{ session: ort.InferenceSession; backend: ActiveBackend }> {
  const canWebGpu = mode !== 'wasm' && (await hasWebGpuAdapter());

  if (canWebGpu) {
    try {
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['webgpu'],
        logSeverityLevel: 3, // hide ONNX Runtime's routine node-placement warnings
      });
      return { session, backend: 'webgpu' };
    } catch (err) {
      if (mode === 'webgpu') {
        throw err;
      }
      console.warn('[streetclip.worker] WebGPU session failed, falling back to WASM:', err);
    }
  }

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    logSeverityLevel: 3,
  });
  return { session, backend: 'wasm' };
}

async function ensureCatalogOnly(): Promise<void> {
  if (catalog) return;
  const catResp = await fetch(resolveAsset('models/leads_catalog.json'));
  if (!catResp.ok) {
    throw new Error(`Failed to fetch leads_catalog.json: HTTP ${catResp.status}`);
  }
  catalog = (await catResp.json()) as LeadsCatalog;
}

async function ensureLeadsPack(): Promise<void> {
  await ensureCatalogOnly();
  if (!embeddingsF32) {
    postProgress({
      stage: 'catalog',
      message: 'Loading place and clue labels',
      loadedBytes: 0,
      totalBytes: 0,
    });
    const binBuf = await fetchCachedArrayBuffer(
      resolveAsset('models/leads_embeddings.f16.bin'),
      'catalog',
      'Loading place and clue labels',
    );
    embeddingsF32 = decodeFloat16Array(binBuf);
  }

  if (!geocellHeadF32 || !geocellCoordsF32) {
    try {
      const [headBuf, coordsBuf] = await Promise.all([
        fetchCachedArrayBuffer(
          resolveAsset('models/geocells_head.f16.bin'),
          'geocells',
          'Loading the geocell head',
        ),
        fetchCachedArrayBuffer(
          resolveAsset('models/geocells_coords.f32.bin'),
          'geocells',
          'Loading the geocell centres',
        ),
      ]);
      geocellHeadF32 = decodeFloat16Array(headBuf);
      geocellCoordsF32 = new Float32Array(coordsBuf);
    } catch (err) {
      console.warn('[streetclip.worker] Optional geocell head unavailable:', err);
    }
  }
}

async function releaseSessions(): Promise<void> {
  if (visionSession) {
    await visionSession.release();
    visionSession = null;
  }
  if (textSession) {
    await textSession.release();
    textSession = null;
  }
}

async function initEngine(
  backendMode: BackendMode,
  baseUrl?: string,
  visionPrecision: VisionPrecision = 'q4',
): Promise<{ backend: ActiveBackend }> {
  if (baseUrl) assetBaseUrl = baseUrl;
  await releaseSessions();
  activeBackendMode = backendMode;

  await ensureLeadsPack();
  const q8 = visionPrecision === 'q8';
  const modelBytes = await fetchCachedModelBuffer(
    q8 ? 'vision_q8.onnx' : 'vision_q4.onnx',
    'vision',
    `Downloading the ${q8 ? 'more accurate' : 'compact'} StreetCLIP model`,
  );
  postProgress({
    stage: 'vision',
    message: 'Preparing the model',
    loadedBytes: modelBytes.byteLength,
    totalBytes: modelBytes.byteLength,
  });
  const created = await createOrtSession(modelBytes, backendMode);
  visionSession = created.session;
  activeBackend = created.backend;

  postProgress({ stage: 'ready', message: 'Ready', loadedBytes: 1, totalBytes: 1 });
  return { backend: activeBackend };
}

async function ensureTokenizer(): Promise<PreTrainedTokenizer> {
  if (tokenizer) return tokenizer;
  const [tokJsonBuf, tokCfgBuf] = await Promise.all([
    fetchCachedArrayBuffer(
      resolveAsset('models/tokenizer/tokenizer.json'),
      'text',
      'Loading the tokenizer',
    ),
    fetchCachedArrayBuffer(
      resolveAsset('models/tokenizer/tokenizer_config.json'),
      'text',
      'Loading the tokenizer',
    ),
  ]);
  const decoder = new TextDecoder();
  const tokenizerJSON = JSON.parse(decoder.decode(tokJsonBuf));
  const tokenizerConfig = JSON.parse(decoder.decode(tokCfgBuf));
  tokenizer = new CLIPTokenizer(tokenizerJSON, tokenizerConfig);
  return tokenizer;
}

async function ensureTextSession(): Promise<ort.InferenceSession> {
  if (textSession) return textSession;
  const textBytes = await fetchCachedModelBuffer(
    'text_q4.onnx',
    'text',
    'Downloading the StreetCLIP text model',
  );
  postProgress({
    stage: 'text',
    message: 'Preparing the text model',
    loadedBytes: textBytes.byteLength,
    totalBytes: textBytes.byteLength,
  });
  const created = await createOrtSession(textBytes, activeBackendMode);
  textSession = created.session;
  return textSession;
}

async function runVisionCrops(crops: Float32Array[]): Promise<Float32Array> {
  if (!visionSession) throw new Error('The model is not loaded yet.');
  const dim = catalog!.dim;
  const accum = new Float32Array(dim);
  for (const crop of crops) {
    const tensor = new ort.Tensor('float32', crop, [1, 3, 336, 336]);
    const outputs = await visionSession.run({ pixel_values: tensor });
    const embedTensor = outputs.image_embeds ?? outputs[Object.keys(outputs)[0]];
    const normCrop = l2Normalize(embedTensor.data as Float32Array);
    for (let i = 0; i < dim; i++) accum[i] += normCrop[i];
    tensor.dispose?.();
    embedTensor.dispose?.();
  }
  return l2Normalize(accum);
}

function buildScoreResult(
  raw: NonNullable<typeof lastRawAnalysis>,
  latencyMs: number,
  regionFilter?: RegionFilter,
): AnalysisResult {
  if (!catalog || !embeddingsF32) throw new Error('Place labels not loaded');
  return scoreImageEmbedding(raw.imageEmbed, catalog, embeddingsF32, {
    latencyMs,
    cropCount: raw.cropCount,
    mode: raw.mode,
    backend: activeBackend,
    geocellHead: geocellHeadF32,
    geocellCoords: geocellCoordsF32,
    regionFilter,
  });
}

async function handleAnalyze(req: AnalyzeRequest): Promise<AnalysisResult> {
  const t0 = performance.now();
  const imageEmbed = await runVisionCrops(req.crops336);
  lastRawAnalysis = { mode: req.mode, cropCount: req.crops336.length, imageEmbed };
  return buildScoreResult(lastRawAnalysis, performance.now() - t0, req.regionFilter);
}

function handleRescore(req: RescoreRequest): AnalysisResult {
  if (!lastRawAnalysis) throw new Error('No photo has been analysed yet');
  return buildScoreResult(lastRawAnalysis, 0, req.regionFilter);
}

async function handleCustomProbe(req: CustomProbeRequest): Promise<CustomProbeResult> {
  if (!catalog) throw new Error('Catalog not initialized');
  if (req.imageEmbed.length === 0) {
    throw new Error('Analyse a photo before testing labels.');
  }
  const t0 = performance.now();

  const tok = await ensureTokenizer();
  const sess = await ensureTextSession();

  const prompts = req.labels.map((label) =>
    req.useStreetTemplate ? `A Street View photo in ${label}.` : label,
  );

  const encoded = tok(prompts, {
    padding: true,
    truncation: true,
    max_length: 77,
    return_tensor: false,
  }) as { input_ids: number[][]; attention_mask: number[][] };

  const batch = prompts.length;
  const seqLen = 77;
  const eosId = BigInt(49407);
  const inputIdsArr = new BigInt64Array(batch * seqLen);
  const attnMaskArr = new BigInt64Array(batch * seqLen);

  for (let b = 0; b < batch; b++) {
    const idsRow = encoded.input_ids[b] ?? [];
    const maskRow = encoded.attention_mask[b] ?? [];
    for (let s = 0; s < seqLen; s++) {
      const idx = b * seqLen + s;
      if (s < idsRow.length) {
        inputIdsArr[idx] = BigInt(idsRow[s]);
        attnMaskArr[idx] = BigInt(maskRow[s] ?? 1);
      } else {
        inputIdsArr[idx] = eosId;
        attnMaskArr[idx] = 0n;
      }
    }
  }

  const inputIdsTensor = new ort.Tensor('int64', inputIdsArr, [batch, seqLen]);
  const attnMaskTensor = new ort.Tensor('int64', attnMaskArr, [batch, seqLen]);
  const outputs = await sess.run({
    input_ids: inputIdsTensor,
    attention_mask: attnMaskTensor,
  });
  const textEmbedsTensor = outputs.text_embeds ?? outputs[Object.keys(outputs)[0]];
  const textEmbeds = textEmbedsTensor.data as Float32Array;

  const dim = catalog.dim;
  const img = l2Normalize(req.imageEmbed);
  const rawScores = new Float32Array(batch);

  for (let b = 0; b < batch; b++) {
    const slice = l2Normalize(textEmbeds.subarray(b * dim, (b + 1) * dim));
    let dot = 0;
    for (let d = 0; d < dim; d++) {
      dot += img[d] * slice[d];
    }
    rawScores[b] = dot;
  }

  const probs = scoreWithTemperature(rawScores, catalog.logitScale);
  const items = req.labels
    .map((label, idx) => ({
      label,
      prompt: prompts[idx],
      score: rawScores[idx],
      prob: probs[idx],
      rank: 0,
    }))
    .sort((a, b) => b.prob - a.prob)
    .map((item, idx) => ({ ...item, rank: idx + 1 }));

  inputIdsTensor.dispose?.();
  attnMaskTensor.dispose?.();
  textEmbedsTensor.dispose?.();

  return {
    items,
    latencyMs: performance.now() - t0,
    backend: activeBackend,
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      const result = await initEngine(msg.backendMode, msg.baseUrl, msg.visionPrecision);
      self.postMessage({ type: 'response', id: msg.id, ok: true, result });
    } else if (msg.type === 'analyze') {
      const result = await handleAnalyze(msg);
      // Clone imageEmbed before transferring so worker keeps lastRawAnalysis intact for instant rescore()
      const transferCopy =
        result.imageEmbed.buffer.byteLength > 0 ? new Float32Array(result.imageEmbed) : result.imageEmbed;
      const outResult = { ...result, imageEmbed: transferCopy };
      const transfer = transferCopy.buffer.byteLength > 0 ? [transferCopy.buffer] : [];
      self.postMessage({ type: 'response', id: msg.id, ok: true, result: outResult }, transfer);
    } else if (msg.type === 'rescore') {
      const result = handleRescore(msg);
      const transferCopy =
        result.imageEmbed.buffer.byteLength > 0 ? new Float32Array(result.imageEmbed) : result.imageEmbed;
      const outResult = { ...result, imageEmbed: transferCopy };
      const transfer = transferCopy.buffer.byteLength > 0 ? [transferCopy.buffer] : [];
      self.postMessage({ type: 'response', id: msg.id, ok: true, result: outResult }, transfer);
    } else if (msg.type === 'customProbe') {
      const result = await handleCustomProbe(msg);
      self.postMessage({ type: 'response', id: msg.id, ok: true, result });
    } else if (msg.type === 'clearCache') {
      if ('caches' in self) {
        await caches.delete(CACHE_NAME);
      }
      self.postMessage({ type: 'response', id: msg.id, ok: true, result: true });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ type: 'response', id: msg.id, ok: false, error: message });
  }
};
