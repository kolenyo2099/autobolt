/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web/webgpu';
import {
  CLIPModel,
  CLIPTokenizer,
  Tensor,
  env as hfEnv,
  type PreTrainedTokenizer,
} from '@huggingface/transformers';
import {
  decodeFloat16Array,
  l2Normalize,
  scoreGeoClipGrid,
  scoreImageEmbedding,
  scoreOsv5mOutputs,
  scoreRegionalGazetteer,
  scoreWithTemperature,
} from '../engine/scoring';
import type {
  ActiveBackend,
  AnalysisMode,
  AnalysisResult,
  BackendMode,
  CustomProbeResult,
  EngineSource,
  VisionPrecision,
  GeoClipScanResult,
  LeadsCatalog,
  LoadProgress,
  RegionFilter,
  RegionalGazetteerPackMeta,
  RegionalPackResult,
} from '../engine/types';

const CACHE_NAME = 'streetclip-lens-v1';

// Configure ONNX Runtime Web assets dynamically relative to the app root URL
let assetBaseUrl = new URL('../', self.location.href).href;

function resolveAsset(relPath: string): string {
  return new URL(relPath.replace(/^\//, ''), assetBaseUrl).href;
}

ort.env.wasm.wasmPaths = {
  wasm: resolveAsset('ort/ort-wasm-simd-threaded.asyncify.wasm'),
};
ort.env.wasm.numThreads = 1;

interface InitRequest {
  type: 'init';
  id: number;
  engineSource: EngineSource;
  backendMode: BackendMode;
  visionPrecision?: VisionPrecision;
  baseUrl?: string;
}

interface AnalyzeRequest {
  type: 'analyze';
  id: number;
  crops336?: Float32Array[];
  crops224?: Float32Array[];
  mode: AnalysisMode;
  regionFilter?: RegionFilter;
}

interface RescoreRequest {
  type: 'rescore';
  id: number;
  regionFilter?: RegionFilter;
}

interface ScoreRegionalPackRequest {
  type: 'scoreRegionalPack';
  id: number;
  imageEmbed: Float32Array;
  packId: string;
  countryCode?: string;
}

interface ScanGeoClipGridRequest {
  type: 'scanGeoClipGrid';
  id: number;
  crops224: Float32Array[];
  bounds: [number, number, number, number];
  gridSide?: number;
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
  | ScoreRegionalPackRequest
  | ScanGeoClipGridRequest
  | CustomProbeRequest
  | ClearCacheRequest;

let visionSession: ort.InferenceSession | null = null;
let osv5mSession: ort.InferenceSession | null = null;
let textSession: ort.InferenceSession | null = null;
let geoclipVisionSession: ort.InferenceSession | null = null;
let geoclipLocationSession: ort.InferenceSession | null = null;
let tokenizer: PreTrainedTokenizer | null = null;
let catalog: LeadsCatalog | null = null;
let embeddingsF32: Float32Array | null = null;
let geocellHeadF32: Float32Array | null = null;
let geocellCoordsF32: Float32Array | null = null;
let osv5mQuadtreeF32: Float32Array | null = null;
let hfModel: any = null;
let activeEngineSource: EngineSource = 'local-q4';
let activeBackendMode: BackendMode = 'auto';
let activeBackend: ActiveBackend = 'unknown';

const regionalPackCache = new Map<
  string,
  { meta: RegionalGazetteerPackMeta; embeddingsF32: Float32Array }
>();

let lastRawAnalysis: {
  engineSource: EngineSource;
  mode: AnalysisMode;
  cropCount: number;
  imageEmbed: Float32Array | null;
  osv5mLogits: Float32Array | null;
  osv5mReg: Float32Array | null;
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

// ONNX model files are served from Hugging Face in production (GitHub Pages has ~1 GB site and 100 GB/month
// bandwidth limits); the dev server uses the local copies in public/models.
const MODEL_CDN = 'https://huggingface.co/kolenyo/autobolt-models/resolve/main/';

function fetchCachedModelBuffer(
  modelRelPath: string,
  stage: LoadProgress['stage'],
  label: string,
): Promise<ArrayBuffer> {
  const url = import.meta.env.PROD
    ? MODEL_CDN + modelRelPath.replace(/^models\//, '')
    : resolveAsset(modelRelPath);
  return fetchCachedArrayBuffer(url, stage, label);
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
      message: 'Loading precomputed geographic & visual leads pack…',
      loadedBytes: 0,
      totalBytes: 0,
    });
    const binBuf = await fetchCachedArrayBuffer(
      resolveAsset('models/leads_embeddings.f16.bin'),
      'catalog',
      'Loading leads embedding vectors',
    );
    embeddingsF32 = decodeFloat16Array(binBuf);
  }

  if (!geocellHeadF32 || !geocellCoordsF32) {
    try {
      const [headBuf, coordsBuf] = await Promise.all([
        fetchCachedArrayBuffer(
          resolveAsset('models/geocells_head.f16.bin'),
          'geocells',
          'Loading OSV-5M 5,000-cell coordinate head',
        ),
        fetchCachedArrayBuffer(
          resolveAsset('models/geocells_coords.f32.bin'),
          'geocells',
          'Loading OSV-5M cell centroids',
        ),
      ]);
      geocellHeadF32 = decodeFloat16Array(headBuf);
      geocellCoordsF32 = new Float32Array(coordsBuf);
    } catch (err) {
      console.warn('[streetclip.worker] Optional geocell head unavailable:', err);
    }
  }
}

async function ensureOsv5mQuadtree(): Promise<void> {
  await ensureCatalogOnly();
  if (!osv5mQuadtreeF32) {
    const qtBuf = await fetchCachedArrayBuffer(
      resolveAsset('models/osv5m_quadtree.f32.bin'),
      'osv5m',
      'Loading OSV-5M 11,399-cell quadtree coordinates',
    );
    osv5mQuadtreeF32 = new Float32Array(qtBuf);
  }
}

async function releaseSessions(): Promise<void> {
  if (visionSession) {
    await visionSession.release();
    visionSession = null;
  }
  if (osv5mSession) {
    await osv5mSession.release();
    osv5mSession = null;
  }
  if (textSession) {
    await textSession.release();
    textSession = null;
  }
  if (hfModel) {
    if (typeof hfModel.dispose === 'function') {
      await hfModel.dispose();
    }
    hfModel = null;
  }
}

async function initEngine(
  engineSource: EngineSource,
  backendMode: BackendMode,
  baseUrl?: string,
  visionPrecision: VisionPrecision = 'q4',
): Promise<{ backend: ActiveBackend }> {
  if (baseUrl) {
    assetBaseUrl = baseUrl;
    ort.env.wasm.wasmPaths = {
      wasm: resolveAsset('ort/ort-wasm-simd-threaded.asyncify.wasm'),
    };
  }
  await releaseSessions();
  activeEngineSource = engineSource;
  activeBackendMode = backendMode;

  if (engineSource === 'local-q4' || engineSource === 'dual-q4') {
    await ensureLeadsPack();
    const q8 = visionPrecision === 'q8';
    const modelBytes = await fetchCachedModelBuffer(
      q8 ? 'models/vision_q8.onnx' : 'models/vision_q4.onnx',
      'vision',
      `Loading StreetCLIP Vision ${q8 ? '8-bit (high accuracy)' : '4-bit (compact)'} encoder`,
    );
    postProgress({
      stage: 'vision',
      message: `Compiling StreetCLIP Vision ${q8 ? '8-bit' : '4-bit'} graph…`,
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
    });
    const created = await createOrtSession(modelBytes, backendMode);
    visionSession = created.session;
    activeBackend = created.backend;
  }

  if (engineSource === 'osv5m-q4' || engineSource === 'dual-q4') {
    await ensureOsv5mQuadtree();
    const osvBytes = await fetchCachedModelBuffer(
      'models/osv5m_q4.onnx',
      'osv5m',
      'Loading quantized OSV-5M Baseline Q4 model',
    );
    postProgress({
      stage: 'osv5m',
      message: 'Compiling OSV-5M Baseline Q4 graph…',
      loadedBytes: osvBytes.byteLength,
      totalBytes: osvBytes.byteLength,
    });
    const createdOsv = await createOrtSession(osvBytes, backendMode);
    osv5mSession = createdOsv.session;
    activeBackend = createdOsv.backend;
  }

  if (engineSource === 'hf-q4f16' || engineSource === 'hf-q4') {
    await ensureLeadsPack();
    hfEnv.allowRemoteModels = true;
    hfEnv.allowLocalModels = false;
    const dtype = engineSource === 'hf-q4f16' ? 'q4f16' : 'q4';
    const canWebGpu = backendMode !== 'wasm' && (await hasWebGpuAdapter());
    const device = canWebGpu ? 'webgpu' : 'wasm';

    postProgress({
      stage: 'hf',
      message: `Downloading onnx-community/StreetCLIP-ONNX (${dtype}) from Hugging Face…`,
      loadedBytes: 0,
      totalBytes: 0,
    });

    hfModel = await CLIPModel.from_pretrained('onnx-community/StreetCLIP-ONNX', {
      dtype,
      device,
      progress_callback: (info: any) => {
        if (info?.status === 'progress' && typeof info.loaded === 'number') {
          postProgress({
            stage: 'hf',
            message: `Downloading ${info.file ?? 'model'}…`,
            loadedBytes: info.loaded,
            totalBytes: info.total ?? info.loaded,
          });
        }
      },
    });
    activeBackend = device;
  }

  postProgress({
    stage: 'ready',
    message: `Ready (${activeBackend.toUpperCase()})`,
    loadedBytes: 1,
    totalBytes: 1,
  });

  return { backend: activeBackend };
}

async function ensureTokenizer(): Promise<PreTrainedTokenizer> {
  if (tokenizer) return tokenizer;
  const [tokJsonBuf, tokCfgBuf] = await Promise.all([
    fetchCachedArrayBuffer(
      resolveAsset('models/tokenizer/tokenizer.json'),
      'text',
      'Loading StreetCLIP tokenizer vocabulary',
    ),
    fetchCachedArrayBuffer(
      resolveAsset('models/tokenizer/tokenizer_config.json'),
      'text',
      'Loading StreetCLIP tokenizer config',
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
    'models/text_q4.onnx',
    'text',
    'Loading on-demand Text Q4 encoder for custom probes',
  );
  postProgress({
    stage: 'text',
    message: 'Compiling Text Q4 inference graph…',
    loadedBytes: textBytes.byteLength,
    totalBytes: textBytes.byteLength,
  });
  const created = await createOrtSession(textBytes, activeBackendMode);
  textSession = created.session;
  return textSession;
}

async function runVisionCrops(crops: Float32Array[]): Promise<Float32Array> {
  const dim = catalog!.dim;
  const accum = new Float32Array(dim);

  if (activeEngineSource === 'local-q4' || activeEngineSource === 'dual-q4') {
    if (!visionSession) throw new Error('Vision session not initialized');
    for (const crop of crops) {
      const tensor = new ort.Tensor('float32', crop, [1, 3, 336, 336]);
      const outputs = await visionSession.run({ pixel_values: tensor });
      const embedTensor = outputs.image_embeds ?? outputs[Object.keys(outputs)[0]];
      const data = embedTensor.data as Float32Array;
      const normCrop = l2Normalize(data);
      for (let i = 0; i < dim; i++) {
        accum[i] += normCrop[i];
      }
      tensor.dispose?.();
      embedTensor.dispose?.();
    }
  } else {
    if (!hfModel) throw new Error('HF model not initialized');
    const tok = await ensureTokenizer();
    const dummyTokens = tok(['a photo'], { padding: true, truncation: true });

    for (const crop of crops) {
      const pv = new Tensor('float32', crop, [1, 3, 336, 336]);
      const outputs = await hfModel({
        pixel_values: pv,
        input_ids: dummyTokens.input_ids,
        attention_mask: dummyTokens.attention_mask,
      });
      const data = outputs.image_embeds.data as Float32Array;
      const normCrop = l2Normalize(data);
      for (let i = 0; i < dim; i++) {
        accum[i] += normCrop[i];
      }
    }
  }

  return l2Normalize(accum);
}

async function runOsv5mCrops(
  crops224: Float32Array[],
): Promise<{ classLogits: Float32Array; regOffsets: Float32Array }> {
  if (!osv5mSession || !osv5mQuadtreeF32) {
    throw new Error('OSV-5M session not initialized');
  }
  const nCells = Math.floor(osv5mQuadtreeF32.length / 6);
  const logitsAccum = new Float32Array(nCells);
  const regAccum = new Float32Array(nCells * 2);

  for (const crop of crops224) {
    const tensor = new ort.Tensor('float32', crop, [1, 3, 224, 224]);
    const outputs = await osv5mSession.run({ pixel_values: tensor });
    const logitsT = outputs.class_logits ?? outputs[Object.keys(outputs)[0]];
    const regT = outputs.reg_offsets ?? outputs[Object.keys(outputs)[1]];
    const lData = logitsT.data as Float32Array;
    const rData = regT.data as Float32Array;

    for (let i = 0; i < nCells; i++) logitsAccum[i] += lData[i];
    for (let i = 0; i < nCells * 2; i++) regAccum[i] += rData[i];

    tensor.dispose?.();
    logitsT.dispose?.();
    regT.dispose?.();
  }

  const inv = 1 / Math.max(1, crops224.length);
  for (let i = 0; i < nCells; i++) logitsAccum[i] *= inv;
  for (let i = 0; i < nCells * 2; i++) regAccum[i] *= inv;

  return { classLogits: logitsAccum, regOffsets: regAccum };
}

function buildScoreResult(
  raw: NonNullable<typeof lastRawAnalysis>,
  latencyMs: number,
  regionFilter?: RegionFilter,
): AnalysisResult {
  if (!catalog) throw new Error('Catalog not loaded');

  if (raw.engineSource === 'osv5m-q4') {
    if (!raw.osv5mLogits || !raw.osv5mReg || !osv5mQuadtreeF32) {
      throw new Error('Missing OSV-5M raw outputs');
    }
    return scoreOsv5mOutputs(raw.osv5mLogits, raw.osv5mReg, osv5mQuadtreeF32, catalog, {
      latencyMs,
      cropCount: raw.cropCount,
      mode: raw.mode,
      backend: activeBackend,
      regionFilter,
    });
  }

  if (!embeddingsF32 || !raw.imageEmbed) {
    throw new Error('StreetCLIP embeddings missing');
  }

  if (raw.engineSource === 'dual-q4') {
    if (!raw.osv5mLogits || !raw.osv5mReg || !osv5mQuadtreeF32) {
      throw new Error('Missing OSV-5M raw outputs for Dual mode');
    }
    const osvRes = scoreOsv5mOutputs(raw.osv5mLogits, raw.osv5mReg, osv5mQuadtreeF32, catalog, {
      latencyMs,
      cropCount: raw.cropCount,
      mode: raw.mode,
      backend: activeBackend,
      regionFilter,
    });
    return scoreImageEmbedding(raw.imageEmbed, catalog, embeddingsF32, {
      engineSource: raw.engineSource,
      latencyMs,
      cropCount: raw.cropCount,
      mode: raw.mode,
      backend: activeBackend,
      geocellHead: geocellHeadF32,
      geocellCoords: geocellCoordsF32,
      osv5mOverride: osvRes.geocell,
      regionFilter,
    });
  }

  return scoreImageEmbedding(raw.imageEmbed, catalog, embeddingsF32, {
    engineSource: raw.engineSource,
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
  if (!catalog) {
    throw new Error('Catalog not loaded');
  }
  const t0 = performance.now();

  if (activeEngineSource === 'osv5m-q4') {
    if (!req.crops224 || !osv5mQuadtreeF32) {
      throw new Error('Missing 224x224 crops or OSV-5M quadtree');
    }
    const { classLogits, regOffsets } = await runOsv5mCrops(req.crops224);
    lastRawAnalysis = {
      engineSource: activeEngineSource,
      mode: req.mode,
      cropCount: req.crops224.length,
      imageEmbed: null,
      osv5mLogits: classLogits,
      osv5mReg: regOffsets,
    };
    return buildScoreResult(lastRawAnalysis, performance.now() - t0, req.regionFilter);
  }

  if (!embeddingsF32 || !req.crops336) {
    throw new Error('StreetCLIP embeddings or 336x336 crops missing');
  }

  if (activeEngineSource === 'dual-q4') {
    if (!req.crops224 || !osv5mQuadtreeF32) {
      throw new Error('Missing 224x224 crops for Dual mode');
    }
    const imageEmbed = await runVisionCrops(req.crops336);
    const { classLogits, regOffsets } = await runOsv5mCrops(req.crops224);
    lastRawAnalysis = {
      engineSource: activeEngineSource,
      mode: req.mode,
      cropCount: req.crops336.length,
      imageEmbed,
      osv5mLogits: classLogits,
      osv5mReg: regOffsets,
    };
    return buildScoreResult(lastRawAnalysis, performance.now() - t0, req.regionFilter);
  }

  const imageEmbed = await runVisionCrops(req.crops336);
  lastRawAnalysis = {
    engineSource: activeEngineSource,
    mode: req.mode,
    cropCount: req.crops336.length,
    imageEmbed,
    osv5mLogits: null,
    osv5mReg: null,
  };
  return buildScoreResult(lastRawAnalysis, performance.now() - t0, req.regionFilter);
}

function handleRescore(req: RescoreRequest): AnalysisResult {
  if (!lastRawAnalysis) {
    throw new Error('No prior analysis available to rescore');
  }
  const t0 = performance.now();
  return buildScoreResult(lastRawAnalysis, performance.now() - t0, req.regionFilter);
}

async function handleScoreRegionalPack(req: ScoreRegionalPackRequest): Promise<RegionalPackResult> {
  if (!catalog) throw new Error('Catalog not loaded');
  if (req.imageEmbed.length === 0) {
    throw new Error('Regional gazetteer scoring requires StreetCLIP or Dual Mode embeddings.');
  }
  const t0 = performance.now();
  let pack = regionalPackCache.get(req.packId);
  if (!pack) {
    const [metaResp, binBuf] = await Promise.all([
      fetch(resolveAsset(`models/packs/${req.packId}_gazetteer.json`)),
      fetchCachedArrayBuffer(
        resolveAsset(`models/packs/${req.packId}_gazetteer.f16.bin`),
        'catalog',
        `Loading ${req.packId} sub-national GeoNames pack`,
      ),
    ]);
    if (!metaResp.ok) {
      throw new Error(`Failed to fetch ${req.packId}_gazetteer.json: HTTP ${metaResp.status}`);
    }
    const meta = (await metaResp.json()) as RegionalGazetteerPackMeta;
    const embeddingsF32 = decodeFloat16Array(binBuf);
    pack = { meta, embeddingsF32 };
    regionalPackCache.set(req.packId, pack);
  }
  return scoreRegionalGazetteer(
    req.imageEmbed,
    pack.meta,
    pack.embeddingsF32,
    req.countryCode,
    performance.now() - t0,
  );
}

async function ensureGeoClipSessions(): Promise<{
  vis: ort.InferenceSession;
  loc: ort.InferenceSession;
  backend: ActiveBackend;
}> {
  await ensureCatalogOnly();
  let backend: ActiveBackend = activeBackend;
  if (!geoclipVisionSession) {
    const visBuf = await fetchCachedArrayBuffer(
      'https://huggingface.co/Xenova/geoclip-large-patch14/resolve/main/onnx/vision_model_q4.onnx',
      'vision',
      'Loading GeoCLIP Vision Q4 (~189 MB)',
    );
    const created = await createOrtSession(visBuf, activeBackendMode);
    geoclipVisionSession = created.session;
    backend = created.backend;
  }
  if (!geoclipLocationSession) {
    const locBuf = await fetchCachedArrayBuffer(
      'https://huggingface.co/Xenova/geoclip-large-patch14/resolve/main/onnx/location_model_int8.onnx',
      'geocells',
      'Loading GeoCLIP Location Encoder (~9 MB)',
    );
    const created = await createOrtSession(locBuf, activeBackendMode);
    geoclipLocationSession = created.session;
  }
  return { vis: geoclipVisionSession, loc: geoclipLocationSession, backend };
}

async function handleScanGeoClipGrid(req: ScanGeoClipGridRequest): Promise<GeoClipScanResult> {
  if (!catalog) throw new Error('Catalog not loaded');
  const t0 = performance.now();
  const { vis, loc, backend } = await ensureGeoClipSessions();

  // 1. Run GeoCLIP vision encoder on 224x224 crops
  const imgAccum = new Float32Array(512);
  for (const crop of req.crops224) {
    const pv = new ort.Tensor('float32', crop, [1, 3, 224, 224]);
    const out = await vis.run({ pixel_values: pv });
    const embT = out.image_embeds ?? out[Object.keys(out)[0]];
    const norm = l2Normalize(embT.data as Float32Array);
    for (let d = 0; d < 512; d++) imgAccum[d] += norm[d];
    pv.dispose?.();
    embT.dispose?.();
  }
  const imgEmbed = l2Normalize(imgAccum);

  // 2. Build dense grid [gridSide x gridSide] over bounds [minLat, minLng, maxLat, maxLng]
  const side = Math.max(12, Math.min(50, req.gridSide ?? 40));
  const nPoints = side * side;
  const [minLat, minLng, maxLat, maxLng] = req.bounds;
  const coords = new Float32Array(nPoints * 2);
  let k = 0;
  for (let r = 0; r < side; r++) {
    const lat = minLat + ((r + 0.5) / side) * (maxLat - minLat);
    for (let c = 0; c < side; c++) {
      const lng = minLng + ((c + 0.5) / side) * (maxLng - minLng);
      coords[k++] = lat;
      coords[k++] = lng;
    }
  }

  // 3. Batch location encoder inference
  const locEmbeds = new Float32Array(nPoints * 512);
  const batch = 400;
  for (let start = 0; start < nPoints; start += batch) {
    const count = Math.min(batch, nPoints - start);
    const slice = coords.subarray(start * 2, (start + count) * 2);
    const locT = new ort.Tensor('float32', new Float32Array(slice), [count, 2]);
    const out = await loc.run({ location: locT });
    const outT = out.location_embeds ?? out[Object.keys(out)[0]];
    const outData = outT.data as Float32Array;
    for (let i = 0; i < count; i++) {
      const normed = l2Normalize(outData.subarray(i * 512, (i + 1) * 512));
      locEmbeds.set(normed, (start + i) * 512);
    }
    locT.dispose?.();
    outT.dispose?.();
  }

  const geocell = scoreGeoClipGrid(imgEmbed, coords, locEmbeds, catalog, 100.0);
  return {
    geocell,
    gridCount: nPoints,
    bounds: req.bounds,
    latencyMs: performance.now() - t0,
    backend,
  };
}

async function handleCustomProbe(req: CustomProbeRequest): Promise<CustomProbeResult> {
  if (!catalog) throw new Error('Catalog not initialized');
  if (req.imageEmbed.length === 0) {
    throw new Error('Custom Probe requires StreetCLIP or Dual Mode image embeddings.');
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
      const result = await initEngine(msg.engineSource, msg.backendMode, msg.baseUrl, msg.visionPrecision);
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
    } else if (msg.type === 'scoreRegionalPack') {
      const result = await handleScoreRegionalPack(msg);
      self.postMessage({ type: 'response', id: msg.id, ok: true, result });
    } else if (msg.type === 'scanGeoClipGrid') {
      const result = await handleScanGeoClipGrid(msg);
      self.postMessage({ type: 'response', id: msg.id, ok: true, result });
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
