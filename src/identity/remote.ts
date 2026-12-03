import type { WorkerLike } from '../workers/host';

/**
 * Main-thread proxy for the recognition model running in identity.worker.ts.
 * Same surface as SFaceModel/StudentModel (ready, id, version, dim, init, embed, dispose),
 * so sessions can swap it in without changes. Embedding inference no longer blocks the UI.
 */
export class RemoteIdentityModel {
  id = '';
  version = '';
  dim = 0;
  initMs = 0;
  private worker: WorkerLike | null = null;
  private nextId = 1;
  private pending = new Map<number, { ok: (v: never) => void; fail: (e: Error) => void }>();

  constructor(private factory: () => WorkerLike, private kind: 'sface' | 'student') {}

  get ready(): boolean { return this.worker !== null && this.id !== ''; }

  private call<T>(msg: Record<string, unknown>, transfer?: Transferable[]): Promise<T> {
    if (!this.worker) {
      const w = this.factory();
      w.onmessage = (e) => this.onMsg(e);
      w.onerror = () => this.flush(new Error('identity worker crashed'));
      this.worker = w;
    }
    const id = this.nextId++;
    return new Promise<T>((ok, fail) => {
      this.pending.set(id, { ok: ok as never, fail });
      this.worker!.postMessage({ ...msg, id }, transfer);
    });
  }

  private onMsg(e: MessageEvent): void {
    const d = e.data as { id: number; ok: boolean; error?: string } & Record<string, unknown>;
    const p = this.pending.get(d.id);
    if (!p) return;
    this.pending.delete(d.id);
    if (d.ok) p.ok(d as never); else p.fail(new Error(d.error ?? 'worker error'));
  }

  private flush(err: Error): void {
    for (const p of this.pending.values()) p.fail(err);
    this.pending.clear();
    this.worker = null;
    this.id = '';
  }

  async init(base: string): Promise<void> {
    const r = await this.call<{ modelId: string; version: string; dim: number; initMs: number }>({ type: 'init', base, kind: this.kind });
    this.id = r.modelId; this.version = r.version; this.dim = r.dim; this.initMs = r.initMs;
  }

  async embed(face: ImageData): Promise<Float32Array> {
    // copy: the caller may reuse the ImageData, so the buffer is cloned, not transferred
    const copy = face.data.slice();
    const r = await this.call<{ emb: ArrayBuffer }>({ type: 'embed', data: copy.buffer, width: face.width, height: face.height }, [copy.buffer]);
    return new Float32Array(r.emb);
  }

  dispose(): void {
    if (!this.worker) return;
    void this.call({ type: 'dispose' }).catch(() => {});
    this.worker.terminate();
    this.worker = null;
    this.id = '';
  }
}
