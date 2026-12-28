import { LEARN } from './example';
import type { ActiveBackend, Analysis, LabelResult, Leads, LoadProgress, ModelSize } from './types';

/** Talks to the worker that holds the models. */
export class Engine {
  private worker = new Worker(new URL('../workers/engine.worker.ts', import.meta.url), { type: 'module' });
  private nextId = 1;
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();

  constructor(onProgress: (p: LoadProgress) => void) {
    this.worker.onmessage = ({ data }: MessageEvent) => {
      if (data.type === 'progress') return onProgress(data.progress);
      const entry = this.pending.get(data.id);
      this.pending.delete(data.id);
      if (data.ok) entry?.resolve(data.result);
      else entry?.reject(new Error(data.error || 'The model stopped'));
    };
    this.worker.onerror = (e) => {
      for (const entry of this.pending.values()) entry.reject(new Error(e.message || 'The model stopped'));
      this.pending.clear();
    };
  }

  private call<T>(message: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  load(size: ModelSize): Promise<{ backend: ActiveBackend; names: Record<string, string> }> {
    return this.call({ type: 'load', size, base: new URL('./', window.location.href).href, learn: LEARN });
  }

  /** `factors` holds countries whose weight is changed; the rest count fully unless `others` says otherwise. */
  analyze(parts: Float32Array[], weights: Weights, key: string): Promise<Analysis> {
    return this.call({ type: 'analyze', parts, weights, key }, parts.map((p) => p.buffer));
  }

  /** The same photo with other country weights; takes no new look at the photo. */
  again(weights: Weights): Promise<Leads> {
    return this.call({ type: 'again', weights });
  }

  /** Compares what was last read of the photo with each line. */
  labels(labels: string[], asPlaces: boolean): Promise<LabelResult> {
    return this.call({ type: 'labels', labels, asPlaces });
  }

  forget(): Promise<void> {
    return this.call({ type: 'forget' });
  }

  dispose(): void {
    this.worker.terminate();
  }
}

export interface Weights {
  /** Only this country, when known. */
  only: string | null;
  /** One list of fitting countries per clue; the others count CLUE_FACTOR. */
  clues: string[][];
}
