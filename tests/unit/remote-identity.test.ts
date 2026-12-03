import { describe, expect, it } from 'vitest';
import { RemoteIdentityModel } from '../../src/identity/remote';
import type { WorkerLike } from '../../src/workers/host';

/** Fake worker that answers init/embed/dispose like identity.worker.ts. */
function fakeWorker(): WorkerLike & { lastMsg: Record<string, unknown> | null } {
  const w: WorkerLike & { lastMsg: Record<string, unknown> | null } = {
    lastMsg: null,
    onmessage: null,
    onerror: null,
    postMessage(msg: unknown) {
      const m = msg as Record<string, unknown>;
      w.lastMsg = m;
      const reply = (r: Record<string, unknown>) => w.onmessage?.({ data: r } as MessageEvent);
      if (m.type === 'init') reply({ type: 'init', id: m.id, ok: true, modelId: 'opencv-zoo/sface-2021dec-int8', version: '1', dim: 128, initMs: 5 });
      else if (m.type === 'embed') {
        const emb = new Float32Array(128).fill(0.088);
        reply({ type: 'embed', id: m.id, ok: true, emb: emb.buffer });
      } else if (m.type === 'dispose') reply({ type: 'dispose', id: m.id, ok: true });
    },
    terminate() {},
  };
  return w;
}

const face = (): ImageData => ({ data: new Uint8ClampedArray(112 * 112 * 4), width: 112, height: 112, colorSpace: "srgb" }) as ImageData;

describe('RemoteIdentityModel', () => {
  it('init populates model info and sets ready', async () => {
    const m = new RemoteIdentityModel(fakeWorker, 'sface');
    expect(m.ready).toBe(false);
    await m.init('https://example.com/');
    expect(m.ready).toBe(true);
    expect(m.id).toBe('opencv-zoo/sface-2021dec-int8');
    expect(m.dim).toBe(128);
    expect(m.initMs).toBe(5);
  });

  it('embed returns a Float32Array of the model dim', async () => {
    const m = new RemoteIdentityModel(fakeWorker, 'sface');
    await m.init('https://example.com/');
    const emb = await m.embed(face());
    expect(emb).toBeInstanceOf(Float32Array);
    expect(emb.length).toBe(128);
    expect(emb[0]).toBeCloseTo(0.088, 5);
  });

  it('surfaces worker errors as rejected promises', async () => {
    const w = fakeWorker();
    w.postMessage = function (msg: unknown) {
      const m2 = msg as Record<string, unknown>;
      this.onmessage?.({ data: { type: m2.type, id: m2.id, ok: false, error: 'boom' } } as MessageEvent);
    };
    const m = new RemoteIdentityModel(() => w, 'sface');
    await expect(m.init('x')).rejects.toThrow('boom');
  });

  it('rejects pending calls when the worker crashes', async () => {
    const w = fakeWorker();
    w.postMessage = () => {}; // never answers
    const m = new RemoteIdentityModel(() => w, 'sface');
    const p = m.embed(face());
    w.onerror?.(new ErrorEvent('error'));
    await expect(p).rejects.toThrow('crashed');
    expect(m.ready).toBe(false);
  });

  it('passes the student kind through to the worker', async () => {
    const w = fakeWorker();
    const m = new RemoteIdentityModel(() => w, 'student');
    await m.init('https://example.com/');
    expect(w.lastMsg?.kind).toBe('student');
  });
});
