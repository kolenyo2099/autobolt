import {
  AutoModelForImageTextToText,
  AutoProcessor,
  RawImage,
  Tensor as HfTensor,
  TextStreamer,
  env,
} from '@huggingface/transformers';
import { getMacroRegionForCountry, MACRO_REGIONS, type MacroRegionPackId } from '../engine/macroRegions';
import type {
  ActiveBackend,
  LoraPackSelection,
  VlmModelId,
  VlmModelSpec,
  VlmProgress,
} from '../engine/types';

export const VLM_MODELS: Record<VlmModelId, VlmModelSpec> = {
  'geoagent-v4': {
    id: 'geoagent-v4',
    label: 'GeoAgent v4 2B Q4F16 (Compact + Micro-LoRA)',
    repoId: 'kolenyo/GeoAgent-Qwen3-VL-2B-ONNX',
    approxSizeLabel: '~1.17 GB',
    enableThinkingFlag: false,
    fixedDtype: 'q4f16',
    supportsLoraPacks: true,
    loraRepoBase: 'https://huggingface.co/kolenyo/GeoAgent-Qwen3-VL-2B-ONNX/resolve/main',
    loraPackSizeLabel: '~15 MB',
    // `slim` branch: decoder_model_merged_q4f16.onnx is the per-slot LoRA graph (scripts/export/rewrite_lora_graph_inputs.py)
    // and embed_tokens is a stub; embeddings come from the tied int4 lm_head (-180 MB download).
    revision: 'slim',
    tiedLmHead: {
      dataFile: 'onnx/decoder_model_merged_q4f16.onnx_data',
      weightOffset: 793190400,
      scalesOffset: 948772864,
      rows: 151936,
      hidden: 2048,
    },
    notes: 'AutoBolt v4 distilled 2B Q4F16 base with A/B-verified ~15 MB regional Micro-LoRA heads (WebGPU)',
  },
  'qwen35-0.8b': {
    id: 'qwen35-0.8b',
    label: 'Qwen3.5 0.8B Q4F16',
    repoId: 'onnx-community/Qwen3.5-0.8B-ONNX-OPT',
    approxSizeLabel: '~615 MB',
    enableThinkingFlag: true,
    notes: 'Fastest browser VLM for sign OCR & visual clue checks',
  },
  'qwen3-vl-2b': {
    id: 'qwen3-vl-2b',
    label: 'Qwen3-VL 2B Q4F16',
    repoId: 'onnx-community/Qwen3-VL-2B-Instruct-ONNX',
    approxSizeLabel: '~1.31 GB',
    enableThinkingFlag: false,
    notes: 'Balanced instruction-tuned 2B VLM for regional clues',
  },
  'qwen35-2b': {
    id: 'qwen35-2b',
    label: 'Qwen3.5 2B Q4F16',
    repoId: 'onnx-community/Qwen3.5-2B-ONNX-OPT',
    approxSizeLabel: '~1.51 GB',
    enableThinkingFlag: true,
    notes: 'Highest visual & OCR accuracy within browser memory limits',
  },
  'geoagent-3b': {
    id: 'geoagent-3b',
    label: 'GeoAgent 3B Q4F16 (Distilled)',
    repoId: 'kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX',
    approxSizeLabel: '~2.34 GB',
    enableThinkingFlag: false,
    fixedDtype: 'q4f16',
    supportsLoraPacks: true,
    loraRepoBase: 'https://huggingface.co/kolenyo/GeoAgent-Qwen2.5-VL-3B-ONNX/resolve/main',
    loraPackSizeLabel: '~20 MB',
    notes: 'Distilled from GeoAgent 7B + GeoSeek for sub-national geolocation reasoning (WebGPU)',
  },
};

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

let loadedModelId: VlmModelId | null = null;
let loadedProcessor: any = null;
let loadedModel: any = null;
let baseDecoderSession: any = null;
let loraDecoderSession: any = null;
let activeBackend: ActiveBackend = 'unknown';
let activeDtype: 'q4f16' | 'q4' = 'q4f16';

const LORA_PACK_CACHE = 'geoagent-lora-packs-v1';
const loraAdapterCache = new Map<string, Uint16Array>();
// Extra decoder feeds for the active pack: legacy {lora_flat, lora_scale} or per-slot {lora_A_i, lora_B_i}.
let activeLoraFeeds: Record<string, any> = {};

function resolveEffectiveLoraPack(selection: LoraPackSelection, lockedRegion?: string): MacroRegionPackId | null {
  if (selection === 'none') return null;
  if (selection !== 'auto') return selection;
  const q = lockedRegion?.trim();
  if (!q) return null;
  const direct = getMacroRegionForCountry(q);
  if (direct) return direct;
  const low = q.toLowerCase();
  // Match common country/region names cleanly
  const nameMap: Record<string, MacroRegionPackId> = {
    japan: 'east-asia',
    korea: 'east-asia',
    'south korea': 'east-asia',
    taiwan: 'east-asia',
    china: 'east-asia',
    'united states': 'north-america',
    usa: 'north-america',
    canada: 'north-america',
    california: 'north-america',
    france: 'west-central-eu',
    germany: 'west-central-eu',
    spain: 'west-central-eu',
    italy: 'west-central-eu',
    'united kingdom': 'west-central-eu',
    uk: 'west-central-eu',
    poland: 'east-eu-cis',
    russia: 'east-eu-cis',
    greece: 'east-eu-cis',
    ukraine: 'east-eu-cis',
    brazil: 'latam',
    mexico: 'latam',
    argentina: 'latam',
    chile: 'latam',
    thailand: 'sea-oceania',
    vietnam: 'sea-oceania',
    indonesia: 'sea-oceania',
    australia: 'sea-oceania',
    'new zealand': 'sea-oceania',
    india: 'south-asia',
    turkey: 'mena-africa',
    'south africa': 'mena-africa',
    morocco: 'mena-africa',
    egypt: 'mena-africa',
  };
  for (const [k, v] of Object.entries(nameMap)) {
    if (low === k || low.includes(k)) return v;
  }
  for (const mr of MACRO_REGIONS) {
    if (low === mr.id || low.includes(mr.label.toLowerCase())) return mr.id;
  }
  return null;
}

async function fetchCachedBinary(url: string, label: string): Promise<ArrayBuffer> {
  const cache = typeof caches !== 'undefined' ? await caches.open(LORA_PACK_CACHE) : null;
  if (cache) {
    const hit = await cache.match(url);
    if (hit) return await hit.arrayBuffer();
  }
  emitProgress({ stage: 'downloading', message: `Fetching ${label}…`, loadedBytes: 0, totalBytes: 0 });
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const buf = await resp.arrayBuffer();
  if (cache) {
    await cache.put(url, new Response(buf.slice(0), { headers: { 'content-type': 'application/octet-stream' } }));
  }
  return buf;
}

function wrapLoraDecoderSession(rawSession: any): any {
  const exposedInputNames = (rawSession.inputNames as string[]).filter((n) => !n.startsWith('lora_'));
  return new Proxy(rawSession, {
    get(target, prop, receiver) {
      if (prop === 'inputNames') return exposedInputNames;
      if (prop === 'run') {
        return async (ortFeed: Record<string, any>, ...rest: any[]) => {
          return target.run({ ...ortFeed, ...activeLoraFeeds }, ...rest);
        };
      }
      const val = Reflect.get(target, prop, receiver);
      return typeof val === 'function' ? val.bind(target) : val;
    },
  });
}

interface LoraLayoutManifest {
  rank: number;
  entries: { inFeatures: number; outFeatures: number; offsetA: number; lenA: number; offsetB: number; lenB: number }[];
}
const loraLayoutCache = new Map<string, LoraLayoutManifest>();
async function getLoraLayoutManifest(repoBase: string): Promise<LoraLayoutManifest> {
  let lm = loraLayoutCache.get(repoBase);
  if (!lm) {
    lm = JSON.parse(new TextDecoder().decode(await fetchCachedBinary(`${repoBase}/lora_manifest.json`, 'LoRA slot layout'))) as LoraLayoutManifest;
    loraLayoutCache.set(repoBase, lm);
  }
  return lm;
}

let activeLoraKey = '';

function setLoraFeeds(key: string, feeds: Record<string, any>): void {
  for (const t of Object.values(activeLoraFeeds)) {
    if (t?.location === 'gpu-buffer') t.dispose();
  }
  activeLoraFeeds = feeds;
  activeLoraKey = key;
}

// Per-slot adapter feeds for the lora_At_i / lora_B_i graph. On WebGPU they are uploaded once and stay
// GPU-resident: re-uploading 280 CPU tensors (15 MB) every decode step cost ~11 ms/token.
async function buildSlotFeeds(lm: LoraLayoutManifest, adapterU16: Uint16Array | null): Promise<Record<string, any>> {
  const device = activeBackend === 'webgpu' ? await (env.backends as any).onnx?.webgpu?.device : null;
  const OrtTensor = new HfTensor('float16', new Uint16Array(1) as unknown as Float32Array, [1]).ort_tensor.constructor as any;
  const usage = device ? (self as any).GPUBufferUsage : null;
  const mk = (data: Uint16Array, dims: number[]) => {
    if (!device || typeof OrtTensor.fromGpuBuffer !== 'function') return new OrtTensor('float16', data, dims);
    const buf = device.createBuffer({
      size: Math.ceil(data.byteLength / 16) * 16, // zero-initialised by WebGPU
      usage: usage.STORAGE | usage.COPY_SRC | usage.COPY_DST,
    });
    if (adapterU16) device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return OrtTensor.fromGpuBuffer(buf, { dataType: 'float16', dims, dispose: () => buf.destroy() });
  };
  const r = lm.rank;
  const feeds: Record<string, any> = {};
  lm.entries.forEach((e, i) => {
    const at = new Uint16Array(e.lenA);
    if (adapterU16) {
      // Pack stores A_T [in, r]; the graph wants A [r, in] for its Mul+ReduceSum A-projection.
      const aT = adapterU16.subarray(e.offsetA, e.offsetA + e.lenA);
      for (let k = 0; k < e.inFeatures; k++) for (let j = 0; j < r; j++) at[j * e.inFeatures + k] = aT[k * r + j];
    }
    feeds[`lora_At_${i}`] = mk(at, [r, e.inFeatures]);
    const b = adapterU16 ? adapterU16.subarray(e.offsetB, e.offsetB + e.lenB) : new Uint16Array(e.lenB);
    feeds[`lora_B_${i}`] = mk(b, [r, e.outFeatures]);
  });
  return feeds;
}

// Once the per-slot LoRA session exists the base decoder is released (one copy of the weights in VRAM),
// so "no pack" runs the same session with zero adapters.
async function useZeroAdapters(spec: VlmModelSpec): Promise<void> {
  if (activeLoraKey !== 'zero') setLoraFeeds('zero', await buildSlotFeeds(await getLoraLayoutManifest(spec.loraRepoBase!), null));
  loadedModel.sessions.decoder_model_merged = loraDecoderSession;
}

// Read [start, end) of a large cached file by streaming (no 968 MB ArrayBuffer); Range request if uncached.
async function readByteRange(url: string, start: number, end: number): Promise<Uint8Array> {
  const cached = typeof caches !== 'undefined' ? await (await caches.open('transformers-cache')).match(url) : undefined;
  if (!cached?.body) {
    const resp = await fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` } });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    return new Uint8Array(await resp.arrayBuffer());
  }
  const out = new Uint8Array(end - start);
  const reader = cached.body.getReader();
  let pos = 0;
  while (pos < end) {
    const { done, value } = await reader.read();
    if (done) break;
    const s = Math.max(pos, start);
    const e = Math.min(pos + value.length, end);
    if (s < e) out.set(value.subarray(s - pos, e - pos), s - start);
    pos += value.length;
  }
  await reader.cancel();
  return out;
}

// Stand-in for the embed_tokens session: dequantizes rows of the tied int4 lm_head
// (MatMulNBits layout: [rows, hidden/32 blocks, 16 bytes], low nibble first, zero point 8, fp16 scales).
async function createTiedEmbedSession(spec: VlmModelSpec, stubSession: any): Promise<any> {
  const t = spec.tiedLmHead!;
  const blocks = t.hidden / 32;
  const url = `https://huggingface.co/${spec.repoId}/resolve/${spec.revision ?? 'main'}/${t.dataFile}`;
  const bytes = await readByteRange(url, t.weightOffset, t.scalesOffset + t.rows * blocks * 2);
  const weights = bytes.subarray(0, t.rows * blocks * 16);
  const scales = new Uint16Array(bytes.buffer, bytes.byteOffset + (t.scalesOffset - t.weightOffset), t.rows * blocks);
  const f16 = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    const v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15);
    f16[h] = h & 0x8000 ? -v : v;
  }
  // transformers.js only accepts outputs that are instances of onnxruntime-web's Tensor class (not the
  // onnxruntime-common one HfTensor builds), so take the class from one tiny run of the stub session.
  const probe = new HfTensor('int64', new BigInt64Array(1) as unknown as Float32Array, [1, 1]).ort_tensor;
  const OrtTensor = (await stubSession.run({ input_ids: probe })).inputs_embeds.constructor as any;
  await stubSession.release?.();
  return {
    inputNames: ['input_ids'],
    outputNames: ['inputs_embeds'],
    async run(feeds: Record<string, any>) {
      const ids = feeds.input_ids;
      const data = ids.data as BigInt64Array;
      const out = new Float32Array(data.length * t.hidden);
      for (let i = 0; i < data.length; i++) {
        const row = Number(data[i]);
        const o = i * t.hidden;
        for (let b = 0; b < blocks; b++) {
          const sc = f16[scales[row * blocks + b]];
          const w = (row * blocks + b) * 16;
          for (let k = 0; k < 16; k++) {
            const byte = weights[w + k];
            out[o + b * 32 + 2 * k] = ((byte & 15) - 8) * sc;
            out[o + b * 32 + 2 * k + 1] = ((byte >> 4) - 8) * sc;
          }
        }
      }
      return { inputs_embeds: new OrtTensor('float32', out, [...ids.dims, t.hidden]) };
    },
    async release() {},
  };
}

const shippedPackCache = new Map<string, Set<string>>();
async function getShippedPackIds(repoBase: string): Promise<Set<string>> {
  let ids = shippedPackCache.get(repoBase);
  if (!ids) {
    try {
      const resp = await fetch(`${repoBase}/packs/manifest.json`, { cache: 'no-cache' });
      ids = new Set(Object.keys(resp.ok ? ((await resp.json()).packs ?? {}) : {}));
    } catch {
      ids = new Set();
    }
    shippedPackCache.set(repoBase, ids);
  }
  return ids;
}

async function maybeAttachLoraPack(
  modelId: VlmModelId,
  selection: LoraPackSelection,
  lockedRegion?: string,
): Promise<string | undefined> {
  const spec = VLM_MODELS[modelId];
  if (!loadedModel?.sessions || !spec?.supportsLoraPacks || !spec.loraRepoBase) return undefined;
  let packId = resolveEffectiveLoraPack(selection, lockedRegion);
  // 'auto' may only pick packs that passed the A/B ship gate (listed in packs/manifest.json); a pack file can
  // stay on the Hub after being unshipped.
  if (packId && selection === 'auto' && !(await getShippedPackIds(spec.loraRepoBase)).has(packId)) packId = null;
  if (!packId) {
    if (baseDecoderSession) {
      loadedModel.sessions.decoder_model_merged = baseDecoderSession;
    } else if (loraDecoderSession) {
      await useZeroAdapters(spec);
    }
    return undefined;
  }

  try {
    const cacheKey = `${modelId}:${packId}`;
    let adapterU16 = loraAdapterCache.get(cacheKey);
    if (!adapterU16) {
      const binBuf = await fetchCachedBinary(
        `${spec.loraRepoBase}/packs/${packId}.lora.f16.bin`,
        `${packId} Micro-LoRA (${spec.loraPackSizeLabel ?? '~15 MB'})`,
      );
      adapterU16 = new Uint16Array(binBuf);
      loraAdapterCache.set(cacheKey, adapterU16);
    }

    if (!loraDecoderSession && !baseDecoderSession?.constructor?.create) {
      throw new Error('Base decoder InferenceSession constructor unavailable for hot-swap LoRA');
    }

    const graphFile = 'decoder_model_merged_lora_q4f16.onnx';
    const dataFile = 'decoder_model_merged_lora_q4f16.onnx_data';
    if (!loraDecoderSession) {
      const [onnxBuf, dataBuf] = await Promise.all([
        fetchCachedBinary(`${spec.loraRepoBase}/onnx/${graphFile}`, 'LoRA-enabled decoder graph'),
        fetchCachedBinary(`${spec.loraRepoBase}/onnx/${dataFile}`, 'LoRA-enabled decoder weights'),
      ]);
      const ep = activeBackend === 'webgpu' ? 'webgpu' : 'wasm';
      // Create with @huggingface/transformers' own InferenceSession so outputs pass isONNXTensor() in replaceTensors()
      // Keep the KV cache on the GPU like transformers.js does for its own sessions; without this every
      // decode step read back and re-uploaded all present.* tensors (most of the old 4x LoRA slowdown).
      const preferredOutputLocation: Record<string, string> = {};
      if (ep === 'webgpu') {
        for (const n of baseDecoderSession.outputNames as string[]) {
          if (n.startsWith('present')) preferredOutputLocation[n] = 'gpu-buffer';
        }
      }
      const rawSess = await (baseDecoderSession.constructor as any).create(onnxBuf, {
        executionProviders: [ep],
        preferredOutputLocation,
        externalData: [
          {
            path: dataFile,
            data: new Uint8Array(dataBuf),
          },
        ],
      });
      if (baseDecoderSession.config) {
        rawSess.config = baseDecoderSession.config;
      }
      loraDecoderSession = wrapLoraDecoderSession(rawSess);
      if (!rawSess.inputNames.includes('lora_flat')) {
        await baseDecoderSession.release?.();
        baseDecoderSession = null;
      }
    }

    const f16 = (data: Uint16Array, dims: number[]) => new HfTensor('float16', data as unknown as Float32Array, dims).ort_tensor;
    if ((loraDecoderSession.inputNames as string[]).includes('lora_flat')) {
      setLoraFeeds(cacheKey, {
        lora_flat: f16(adapterU16, [adapterU16.length]),
        lora_scale: f16(new Uint16Array([0x3c00]), [1]), // 1.0 in IEEE-754 FP16
      });
    } else if (activeLoraKey !== cacheKey) {
      setLoraFeeds(cacheKey, await buildSlotFeeds(await getLoraLayoutManifest(spec.loraRepoBase), adapterU16));
    }
    loadedModel.sessions.decoder_model_merged = loraDecoderSession;
    console.info(`[vlm.worker] Attached regional Micro-LoRA pack: ${modelId}/${packId} (${adapterU16.length} fp16 params)`);
    return packId;
  } catch (err) {
    console.warn(`[vlm.worker] Regional Micro-LoRA (${modelId}/${packId}) unavailable, using base decoder:`, err);
    if (baseDecoderSession) {
      loadedModel.sessions.decoder_model_merged = baseDecoderSession;
    } else if (loraDecoderSession) {
      await useZeroAdapters(spec);
    }
    return undefined;
  }
}

function emitProgress(progress: VlmProgress) {
  self.postMessage({ type: 'progress', progress });
}

async function detectDeviceAndDtype(): Promise<{
  device: 'webgpu' | 'wasm';
  dtype: 'q4f16' | 'q4';
}> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter?: () => Promise<any> } }).gpu;
  if (gpu && typeof gpu.requestAdapter === 'function') {
    try {
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        const hasF16 = adapter.features?.has?.('shader-f16') ?? false;
        return {
          device: 'webgpu',
          dtype: hasF16 ? 'q4f16' : 'q4',
        };
      }
    } catch {
      // Fall through to WASM
    }
  }
  return { device: 'wasm', dtype: 'q4' };
}

async function ensureModelLoaded(modelId: VlmModelId): Promise<void> {
  if (loadedModelId === modelId && loadedProcessor && loadedModel) {
    return;
  }

  if (loraDecoderSession) {
    try {
      await (loraDecoderSession.release?.() ?? loraDecoderSession.dispose?.()); // ORT sessions expose release()
    } catch {
      // Ignore cleanup failures
    }
    loraDecoderSession = null;
  }
  setLoraFeeds('', {});
  baseDecoderSession = null;

  if (loadedModel) {
    try {
      await loadedModel.dispose?.();
    } catch {
      // Ignore cleanup failures before switching models
    }
    loadedModel = null;
    loadedProcessor = null;
    loadedModelId = null;
  }

  const spec = VLM_MODELS[modelId];
  const detected = await detectDeviceAndDtype();
  const device = detected.device;
  const dtype = spec.fixedDtype ?? detected.dtype;
  activeBackend = device;
  activeDtype = dtype;

  emitProgress({
    stage: 'loading',
    message: `Loading ${spec.label} processor (${device.toUpperCase()} · ${dtype.toUpperCase()})…`,
    loadedBytes: 0,
    totalBytes: 0,
  });

  const fileProgress = new Map<string, { loaded: number; total: number }>();

  const progressCallback = (info: any) => {
    if (!info) return;
    if (info.status === 'progress' || info.status === 'done' || info.status === 'initiate') {
      const key = String(info.file ?? info.name ?? 'weights');
      const prev = fileProgress.get(key) ?? { loaded: 0, total: 0 };
      const total = typeof info.total === 'number' && info.total > 0 ? info.total : prev.total;
      const loaded =
        info.status === 'done'
          ? total || prev.loaded
          : typeof info.loaded === 'number'
            ? info.loaded
            : prev.loaded;
      fileProgress.set(key, { loaded, total });

      let sumLoaded = 0;
      let sumTotal = 0;
      for (const entry of fileProgress.values()) {
        sumLoaded += entry.loaded;
        sumTotal += entry.total > 0 ? entry.total : entry.loaded;
      }
      const percent =
        sumTotal > 0 ? Math.min(100, Math.round((sumLoaded / sumTotal) * 100)) : undefined;

      emitProgress({
        stage: 'downloading',
        message: `Fetching ${spec.label} (${key.split('/').pop() ?? key})…`,
        file: key,
        loadedBytes: sumLoaded,
        totalBytes: sumTotal,
        percent,
      });
    }
  };

  loadedProcessor = await AutoProcessor.from_pretrained(spec.repoId, {
    revision: spec.revision,
    progress_callback: progressCallback,
  });

  emitProgress({
    stage: 'loading',
    message: `Compiling ${spec.label} ONNX sessions on ${device.toUpperCase()}…`,
    loadedBytes: 1,
    totalBytes: 1,
    percent: 100,
  });

  loadedModel = await AutoModelForImageTextToText.from_pretrained(spec.repoId, {
    revision: spec.revision,
    device,
    dtype: {
      embed_tokens: dtype,
      vision_encoder: dtype,
      decoder_model_merged: dtype,
    },
    progress_callback: progressCallback,
  });

  baseDecoderSession = loadedModel?.sessions?.decoder_model_merged ?? null;
  if (baseDecoderSession?.inputNames?.includes('lora_At_0')) {
    // The repo's default decoder already is the per-slot LoRA graph: one session for base and every pack.
    loraDecoderSession = wrapLoraDecoderSession(baseDecoderSession);
    baseDecoderSession = null;
    await useZeroAdapters(spec);
  }
  if (spec.tiedLmHead) {
    loadedModel.sessions.embed_tokens = await createTiedEmbedSession(spec, loadedModel.sessions.embed_tokens);
  }
  loadedModelId = modelId;
}

// Exact prompt formats geoagent-v4 and its Micro-LoRA packs were trained and A/B-gated on
// (scripts/common/geo_utils.py: UNCONSTRAINED_PROMPT / make_locked_prompt / make_adversarial_prompt).
function buildV4TrainedPrompt(contextLeadSummary?: string, locked?: string): string {
  const cands = (contextLeadSummary ?? '').split('\n').filter((l) => /^\([ABC]\)/.test(l.trim()));
  if (cands.length > 0) {
    return (
      `AutoBolt Top-3 Visual Candidates (Closed-Loop Verification Challenge):\n${cands.join('\n')}\n` +
      (locked ? `Confirmed country: ${locked}. Focus on sub-national verification inside ${locked}.\n` : '') +
      'Note: Candidate (A) may be an incorrect prior — never confirm a candidate without matching visual proof.\n' +
      'Task: Inspect the image strictly for visible signs, scripts, license plates, utility poles, road markings, architecture, and climate. ' +
      'Confirm the best-supported candidate above OR explicitly reject wrong/all candidates if visual evidence points elsewhere, and conclude with Country, Region/State, City/Area, and Coordinates: lat, lng.'
    );
  }
  if (locked) {
    return (
      `Confirmed country: ${locked}. Ignore country-level identification and dig down sub-nationally:\n` +
      '1. Sub-National Visual Clues (regional signage, local scripts, poles, road markings, architecture, terrain, vegetation)\n' +
      '2. Regional & Local Assessment (Region/State, City/Area, and Coordinates: lat, lng).'
    );
  }
  return (
    'Analyze this street-level photo for geolocation clues in 3 clear, detailed sections (mark unclear text as "illegible"):\n' +
    '1. Visible Text, Scripts & Codes\n' +
    '2. Distinctive Road, Architecture & Scene Clues\n' +
    '3. Location Assessment (Country, Region/State, City/Area, and Coordinates: lat, lng).'
  );
}

function buildGeoPrompt(
  contextLeadSummary?: string,
  isRoiCrop = false,
  lockedRegion?: string,
  modelId?: VlmModelId,
): string {
  const locked = lockedRegion?.trim();
  if (modelId === 'geoagent-v4' && !isRoiCrop) return buildV4TrainedPrompt(contextLeadSummary, locked);
  if (isRoiCrop) {
    const bgParts = [
      locked ? `Confirmed location constraint: ${locked}. Dig down sub-nationally inside ${locked}.` : '',
      contextLeadSummary ? `Background context from full photo (optional):\n${contextLeadSummary}` : '',
    ].filter(Boolean);
    const bgBlock = bgParts.length > 0 ? `${bgParts.join('\n')}\n\n` : '';
    return (
      `${bgBlock}` +
      `This image is a ZOOMED-IN CROP (ROI) from a larger street photo. Analyze what is visible in 3 clear, detailed sections (mark unclear text as "illegible"):\n` +
      `1. **Crop Subject & Verbatim Text**: Describe the object or sign shown and transcribe any legible words, scripts, numbers, license plate characters, or area codes (or state "None clearly legible").\n` +
      `2. **Distinctive Visual Clues**: Note plate colors/shape, typography, signage style, road markings, poles, or architectural details.\n` +
      `3. **Location Assessment**: State what ${locked ? `sub-national region/city inside ${locked}` : 'country/region/city'} this crop points to and how it supports or challenges the candidate leads.`
    );
  }

  const leadBlock = contextLeadSummary
    ? `AutoBolt Top-3 Retrieval Hypotheses (Noisy Prior — Verify Against the Image):\n${contextLeadSummary}\n` +
      `IMPORTANT: Candidate (A) and the other leads above come from fast visual embeddings and may be wrong or from a mismatched city. Do NOT rubber-stamp (A) or any candidate blindly. First inspect visible signs, scripts, license plates, utility poles, road markings, architecture, terrain, and climate in the image; then confirm ONLY the best-supported candidate OR explicitly reject all three and give your own sub-national city/region and GPS estimate.\n\n`
    : '';

  if (locked) {
    return (
      `${leadBlock}` +
      `Confirmed country: ${locked}. Ignore country-level identification and dig down sub-nationally:\n` +
      `1. **Sub-National Visual Clues**: Describe regional signage, local scripts/dialects, area/postal codes, license plate sub-codes, architecture, utility poles, road markings, terrain, and vegetation.\n` +
      `2. **Candidate Verification & Local Assessment**: Explicitly confirm or reject each relevant candidate hypothesis above based on visual evidence, then narrow down to your best specific Region/State/Prefecture, City/Area, and approximate GPS coordinates inside ${locked}.`
    );
  }

  return (
    `${leadBlock}` +
    `Analyze this street-level photo for geolocation clues in 3 clear, detailed sections (mark unclear text as "illegible"):\n` +
    `1. **Visible Text, Scripts & Codes**: Quote readable street signs, shopfronts, language/script, area or phone codes, and license plate style/colors (or state "None clearly legible").\n` +
    `2. **Distinctive Road & Scene Clues**: Describe architecture, utility poles/bollards, streetlights, road markings, vehicles, driving side, vegetation, and climate.\n` +
    `3. **Location Assessment**: Explicitly confirm the supported A/B/C candidate OR reject all three if inconsistent with the visual clues, and state your best City, Region/Prefecture/State, Country, and approximate GPS coordinates.`
  );
}

self.onmessage = async (event: MessageEvent) => {
  const { id, type } = event.data ?? {};
  try {
    if (type === 'clearCache') {
      if (typeof caches !== 'undefined') {
        await Promise.all([caches.delete('transformers-cache'), caches.delete(LORA_PACK_CACHE)]);
      }
      loraAdapterCache.clear();
      self.postMessage({ type: 'response', id, ok: true, result: { cleared: true } });
      return;
    }

    if (type === 'analyze') {
      const modelId = event.data.modelId as VlmModelId;
      const imageData = event.data.imageData as Uint8ClampedArray;
      const width = event.data.width as number;
      const height = event.data.height as number;
      const contextLeadSummary = event.data.contextLeadSummary as string | undefined;
      const isRoiCrop = Boolean(event.data.isRoiCrop);
      const lockedRegion = event.data.lockedRegion as string | undefined;
      const loraPack = (event.data.loraPack as LoraPackSelection | undefined) ?? 'auto';

      await ensureModelLoaded(modelId);
      const packCountryHint = event.data.packCountryHint as string | undefined;
      const activeLoraPackId = await maybeAttachLoraPack(modelId, loraPack, lockedRegion?.trim() || packCountryHint);

      const spec = VLM_MODELS[modelId];
      emitProgress({
        stage: 'generating',
        message: `Running ${spec.label}${activeLoraPackId ? ` + ${activeLoraPackId} LoRA` : ''} on ${activeBackend.toUpperCase()}…`,
        loadedBytes: 1,
        totalBytes: 1,
        percent: 100,
      });

      let rawImage = new RawImage(imageData, width, height, 3);
      const imgCfg = loadedProcessor?.image_processor?.config;
      const patchSize = Number(imgCfg?.patch_size) || 14;
      const mergeSize = Number(imgCfg?.merge_size ?? imgCfg?.spatial_merge_size) || 2;
      const alignFactor = Math.max(14, patchSize * mergeSize);
      const alignedW = Math.max(alignFactor * 2, Math.round(width / alignFactor) * alignFactor);
      const alignedH = Math.max(alignFactor * 2, Math.round(height / alignFactor) * alignFactor);
      if (alignedW !== width || alignedH !== height) {
        rawImage = await rawImage.resize(alignedW, alignedH);
      }
      const promptText = buildGeoPrompt(contextLeadSummary, isRoiCrop, lockedRegion, modelId);
      const messages = [
        {
          role: 'user',
          content: [
            { type: 'image' },
            { type: 'text', text: promptText },
          ],
        },
      ];

      const formattedText = loadedProcessor.apply_chat_template(messages, {
        add_generation_prompt: true,
        ...(spec.enableThinkingFlag ? { enable_thinking: false } : {}),
      });

      // Qwen2VLProcessor / Qwen3VLProcessor signature expects (text, images)
      const inputs = await loadedProcessor(formattedText, rawImage);

      const t0 = performance.now();
      let streamedText = '';
      let tokenCount = 0;

      const streamer = new TextStreamer(loadedProcessor.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk: string) => {
          streamedText += chunk;
          tokenCount += 1;
          self.postMessage({
            type: 'token',
            id,
            chunk,
            text: streamedText,
            tokenCount,
          });
        },
      });

      const outputs = await loadedModel.generate({
        ...inputs,
        max_new_tokens: 960,
        do_sample: false,
        repetition_penalty: 1.12,
        no_repeat_ngram_size: 6,
        streamer,
      });

      const latencyMs = performance.now() - t0;

      let finalText = streamedText.trim();
      if (!finalText && outputs) {
        const promptLen = inputs.input_ids?.dims?.[1] ?? 0;
        const sliced = promptLen > 0 ? outputs.slice(null, [promptLen, null]) : outputs;
        const decoded = loadedProcessor.batch_decode(sliced, { skip_special_tokens: true });
        finalText = String(decoded?.[0] ?? '').trim();
      }

      const elapsedSec = Math.max(0.05, latencyMs / 1000);
      emitProgress({
        stage: 'ready',
        message: `Completed ${spec.label}`,
        loadedBytes: 1,
        totalBytes: 1,
        percent: 100,
      });

      self.postMessage({
        type: 'response',
        id,
        ok: true,
        result: {
          modelId,
          modelLabel: spec.label,
          backend: activeBackend,
          dtype: activeDtype,
          text: finalText,
          latencyMs,
          tokenCount,
          tokensPerSec: tokenCount / elapsedSec,
          groundedWithLeads: Boolean(contextLeadSummary),
          isRoiCrop,
          cropWidth: width,
          cropHeight: height,
          loraPackId: activeLoraPackId,
        },
      });
      return;
    }

    throw new Error(`Unknown VLM worker message type: ${String(type)}`);
  } catch (err) {
    self.postMessage({
      type: 'response',
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
