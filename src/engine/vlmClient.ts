import type { LoraPackSelection, VlmModelId, VlmModelSpec, VlmProgress, VlmResult } from './types';

export const VLM_MODEL_SPECS: ReadonlyArray<VlmModelSpec> = [
  {
    id: 'geoagent-v4',
    label: 'GeoAgent v4 2B Q4F16 (Compact + Micro-LoRA)',
    repoId: 'kolenyo/GeoAgent-Qwen3-VL-2B-ONNX',
    approxSizeLabel: '~1.17 GB',
    enableThinkingFlag: false,
    fixedDtype: 'q4f16',
    supportsLoraPacks: true,
    loraRepoBase: 'https://huggingface.co/kolenyo/GeoAgent-Qwen3-VL-2B-ONNX/resolve/main',
    loraPackSizeLabel: '~15 MB',
    notes: 'AutoBolt v4 distilled 2B Q4F16 base with A/B-verified ~15 MB regional Micro-LoRA heads (WebGPU)',
  },
  {
    id: 'qwen35-0.8b',
    label: 'Qwen3.5 0.8B Q4F16',
    repoId: 'onnx-community/Qwen3.5-0.8B-ONNX-OPT',
    approxSizeLabel: '~615 MB',
    enableThinkingFlag: true,
    notes: 'Fastest browser VLM for sign OCR & visual clue checks',
  },
  {
    id: 'qwen3-vl-2b',
    label: 'Qwen3-VL 2B Q4F16',
    repoId: 'onnx-community/Qwen3-VL-2B-Instruct-ONNX',
    approxSizeLabel: '~1.31 GB',
    enableThinkingFlag: false,
    notes: 'Balanced instruction-tuned 2B VLM for regional clues',
  },
  {
    id: 'qwen35-2b',
    label: 'Qwen3.5 2B Q4F16',
    repoId: 'onnx-community/Qwen3.5-2B-ONNX-OPT',
    approxSizeLabel: '~1.51 GB',
    enableThinkingFlag: true,
    notes: 'Highest visual & OCR accuracy within browser memory limits',
  },
  {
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
];

type ProgressListener = (progress: VlmProgress) => void;
type TokenListener = (payload: { text: string; tokenCount: number }) => void;

export class VlmClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<
    number,
    { resolve: (val: any) => void; reject: (err: Error) => void }
  >();
  private progressListeners = new Set<ProgressListener>();
  private tokenListeners = new Set<TokenListener>();

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('../workers/vlm.worker.ts', import.meta.url), {
      type: 'module',
    });
    worker.onmessage = (event: MessageEvent) => {
      const data = event.data;
      if (data?.type === 'progress') {
        for (const cb of this.progressListeners) cb(data.progress as VlmProgress);
        return;
      }
      if (data?.type === 'token') {
        for (const cb of this.tokenListeners) {
          cb({ text: String(data.text ?? ''), tokenCount: Number(data.tokenCount ?? 0) });
        }
        return;
      }
      if (data?.type === 'response') {
        const entry = this.pending.get(data.id);
        if (!entry) return;
        this.pending.delete(data.id);
        if (data.ok) entry.resolve(data.result);
        else entry.reject(new Error(data.error || 'VLM worker error'));
      }
    };
    worker.onerror = (err) => {
      for (const [, entry] of this.pending) {
        entry.reject(new Error(err.message || 'VLM worker crashed'));
      }
      this.pending.clear();
    };
    this.worker = worker;
    return worker;
  }

  onProgress(listener: ProgressListener): () => void {
    this.progressListeners.add(listener);
    return () => this.progressListeners.delete(listener);
  }

  onToken(listener: TokenListener): () => void {
    this.tokenListeners.add(listener);
    return () => this.tokenListeners.delete(listener);
  }

  private call<T>(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const worker = this.ensureWorker();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ ...payload, id }, transfer);
    });
  }

  analyze(params: {
    modelId: VlmModelId;
    imageData: Uint8ClampedArray;
    width: number;
    height: number;
    contextLeadSummary?: string;
    isRoiCrop?: boolean;
    lockedRegion?: string;
    loraPack?: LoraPackSelection;
    /** Confident retrieval country, used by 'auto' to pick a regional pack when nothing is locked. */
    packCountryHint?: string;
  }): Promise<VlmResult> {
    const copy = new Uint8ClampedArray(params.imageData);
    return this.call(
      {
        type: 'analyze',
        modelId: params.modelId,
        imageData: copy,
        width: params.width,
        height: params.height,
        contextLeadSummary: params.contextLeadSummary,
        isRoiCrop: Boolean(params.isRoiCrop),
        lockedRegion: params.lockedRegion,
        loraPack: params.loraPack ?? 'auto',
        packCountryHint: params.packCountryHint,
      },
      [copy.buffer],
    );
  }

  cancel(): void {
    for (const [, entry] of this.pending) {
      entry.reject(new Error('VLM clue check cancelled.'));
    }
    this.pending.clear();
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  }

  async clearCache(): Promise<void> {
    if (typeof caches !== 'undefined') {
      await caches.delete('transformers-cache');
    }
    if (this.worker) {
      await this.call({ type: 'clearCache' });
    }
  }
}
