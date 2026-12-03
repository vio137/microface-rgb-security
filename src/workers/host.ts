import type { AnalysisInput } from '../core/features';
import type { FrameFeatures } from '../core/types';

export interface WorkerLike {
  postMessage(msg: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  onmessage: ((e: MessageEvent) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
}

/** Owns the analysis worker: lazy start, request/response matching, drop-if-busy, clean shutdown. */
export class AnalysisWorkerHost {
  private worker: WorkerLike | null = null;
  private nextId = 1;
  private pending = new Map<number, (r: { features: FrameFeatures; ms: number } | null) => void>();
  busy = false;
  totalMs = 0;
  count = 0;

  constructor(private factory: () => WorkerLike) {}

  get running(): boolean { return this.worker !== null; }

  start(): void {
    if (this.worker) return;
    const w = this.factory();
    w.onmessage = (e) => {
      const d = e.data as { type: string; id: number; features: FrameFeatures; ms: number };
      if (d.type !== 'result') return;
      const cb = this.pending.get(d.id);
      if (cb) { this.pending.delete(d.id); this.totalMs += d.ms; this.count++; cb({ features: d.features, ms: d.ms }); }
    };
    w.onerror = () => this.flush();
    this.worker = w;
  }

  analyze(input: AnalysisInput): Promise<{ features: FrameFeatures; ms: number } | null> {
    if (!this.worker) this.start();
    const id = this.nextId++;
    this.busy = true;
    return new Promise((resolve) => {
      this.pending.set(id, (r) => { this.busy = false; resolve(r); });
      this.worker!.postMessage({ type: 'analyze', id, input }, [input.full.buffer, input.crop.buffer]);
    });
  }

  reset(): void { this.worker?.postMessage({ type: 'reset' }); }

  private flush(): void {
    for (const cb of this.pending.values()) cb(null);
    this.pending.clear();
    this.busy = false;
  }

  /** Terminates the worker and resolves every in-flight request with null. */
  stop(): void {
    this.flush();
    this.worker?.terminate();
    this.worker = null;
  }
}
