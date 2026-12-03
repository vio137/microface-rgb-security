import { describe, expect, it, vi } from 'vitest';
import { decide, type RiskInput } from '../../src/risk/engine';
import { evidence, unavailable, unknown, type Evidence, type State } from '../../src/core/types';
import { MemoryKV } from '../../src/storage/kv';
import { SecureStorageEngine, type EnrollmentRecord } from '../../src/storage/secure';
import { CameraManager, FpsController } from '../../src/camera/camera';
import { AnalysisWorkerHost, type WorkerLike } from '../../src/workers/host';
import { IdentityEngine, cosine, type IdentityTemplate } from '../../src/identity/engine';
import { features } from '../helpers';

const e = (name: string, s: State): Evidence => evidence(name, s, s.toLowerCase());
const all = (s: State, over: Partial<Record<keyof RiskInput, State>> = {}): RiskInput => {
  const keys: (keyof RiskInput)[] = ['face', 'passive', 'active', 'pad', 'deepfake', 'rppg', 'scenelock', 'temporal', 'capture', 'identity'];
  return Object.fromEntries(keys.map((k) => [k, e(k, over[k] ?? s)])) as unknown as RiskInput;
};

describe('RiskEngine', () => {
  it('STANDARD passes with face+active PASS even if others are UNKNOWN, but says identity is not verified', () => {
    const d = decide(all('UNKNOWN', { face: 'PASS', active: 'PASS', identity: 'UNAVAILABLE' }), 'STANDARD');
    expect(d.state).toBe('PASS'); expect(d.identityVerified).toBe(false);
    expect(d.label).toContain('IDENTITY NOT VERIFIED');
  });
  it('UNKNOWN is never PASS: missing required evidence gives UNKNOWN', () => {
    expect(decide(all('PASS', { active: 'UNKNOWN' }), 'STANDARD').state).toBe('UNKNOWN');
    expect(decide(all('PASS', { pad: 'UNKNOWN', identity: 'UNAVAILABLE' }), 'HIGH').state).toBe('UNKNOWN');
  });
  it('unavailable engines never count as success', () => {
    expect(decide(all('PASS', { active: 'UNAVAILABLE' }), 'STANDARD').state).toBe('UNKNOWN');
  });
  it('any mandatory FAIL rejects regardless of other PASSes', () => {
    for (const k of ['face', 'capture', 'temporal', 'active', 'pad', 'passive', 'deepfake', 'scenelock'] as const) {
      const d = decide(all('PASS', { [k]: 'FAIL', identity: 'UNAVAILABLE' }), 'STANDARD');
      expect(d.state).toBe('FAIL'); expect(d.livenessVerified).toBe(false);
    }
  });
  it('MAXIMUM cannot pass without a recognition model, and needs SceneLock + capture + deepfake screening', () => {
    expect(decide(all('PASS', { identity: 'UNAVAILABLE' }), 'MAXIMUM').state).toBe('UNKNOWN');
    expect(decide(all('PASS'), 'MAXIMUM').state).toBe('PASS');
    expect(decide(all('PASS', { scenelock: 'UNKNOWN' }), 'MAXIMUM').state).toBe('UNKNOWN');
    expect(decide(all('PASS', { identity: 'FAIL' }), 'MAXIMUM').state).toBe('FAIL');
  });
  it('rPPG PASS alone is never enough', () => {
    expect(decide(all('UNKNOWN', { rppg: 'PASS', face: 'PASS', identity: 'UNAVAILABLE' }), 'STANDARD').state).toBe('UNKNOWN');
  });
  it('reports disagreement when engines contradict and the risk score is display-only', () => {
    const d = decide(all('PASS', { pad: 'FAIL' }), 'STANDARD');
    expect(d.disagreement).toBeGreaterThan(0); expect(d.risk).toBeGreaterThanOrEqual(0.8);
  });
  it('unavailable/unknown helpers have the right shape', () => {
    expect(unavailable('x', 'r').state).toBe('UNAVAILABLE'); expect(unknown('x', 'r').score).toBeNull();
  });
});

describe('SecureStorageEngine (template encryption, enrollment, deletion)', () => {
  const rec: EnrollmentRecord = { v: 1, createdAt: 1, recognizer: null, embeddings: [[0.123456, 0.654321]], samples: [{ quality: 0.9, yaw: 0, pitch: 0 }] };
  it('round-trips and stores ciphertext, not plaintext', async () => {
    const kv = new MemoryKV(); const s = new SecureStorageEngine(kv);
    await s.saveEnrollment(rec);
    expect(await s.loadEnrollment()).toEqual(rec);
    const raw = (await kv.get<{ ct: ArrayBuffer }>('enrollment'))!;
    expect(new TextDecoder().decode(raw.ct)).not.toContain('0.123456');
    const key = (await kv.get<CryptoKey>('aes-key'))!;
    expect(key.extractable).toBe(false);
  });
  it('uses a fresh IV per save', async () => {
    const kv = new MemoryKV(); const s = new SecureStorageEngine(kv);
    await s.saveEnrollment(rec); const a = (await kv.get<{ iv: Uint8Array }>('enrollment'))!.iv.join(',');
    await s.saveEnrollment(rec); const b = (await kv.get<{ iv: Uint8Array }>('enrollment'))!.iv.join(',');
    expect(a).not.toBe(b);
  });
  it('a tampered record decrypts to null (treated as no enrollment)', async () => {
    const kv = new MemoryKV(); const s = new SecureStorageEngine(kv);
    await s.saveEnrollment(rec);
    const sealed = (await kv.get<{ ct: ArrayBuffer }>('enrollment'))!;
    new Uint8Array(sealed.ct)[3] ^= 0xff;
    expect(await s.loadEnrollment()).toBeNull();
  });
  it('re-enrollment replaces, delete removes the record, clearAll also removes the key', async () => {
    const kv = new MemoryKV(); const s = new SecureStorageEngine(kv);
    await s.saveEnrollment(rec); await s.saveEnrollment({ ...rec, createdAt: 2 });
    expect((await s.loadEnrollment())!.createdAt).toBe(2);
    await s.deleteEnrollment();
    expect(await s.hasEnrollment()).toBe(false); expect(await s.loadEnrollment()).toBeNull();
    expect(await kv.get('aes-key')).toBeDefined();
    await s.saveEnrollment(rec); await s.clearAll();
    expect(await kv.keys()).toEqual([]);
  });
});

describe('CameraManager', () => {
  const mkStream = () => {
    const stops = [vi.fn(), vi.fn()];
    const tracks = stops.map((stop, i) => ({ stop, readyState: 'live', kind: 'video', label: `cam${i}`, muted: false, getSettings: () => ({ width: 480, height: 360 }) }));
    return { stream: { getTracks: () => tracks, getVideoTracks: () => tracks } as unknown as MediaStream, stops };
  };
  it('stop() stops every track immediately and clears the stream', async () => {
    const { stream, stops } = mkStream();
    const cam = new CameraManager({ getUserMedia: async () => stream });
    await cam.start();
    expect(cam.active).toBe(true);
    cam.stop();
    stops.forEach((s) => expect(s).toHaveBeenCalledTimes(1));
    expect(cam.stream).toBeNull();
    expect(cam.info().label).toBeNull();
  });
  it('restarting releases the previous stream first and requests a small resolution', async () => {
    const a = mkStream(), b = mkStream(); const q = [a.stream, b.stream]; const calls: unknown[] = [];
    const cam = new CameraManager({ getUserMedia: async (c) => { calls.push(c); return q.shift()!; } });
    await cam.start(); await cam.start();
    a.stops.forEach((s) => expect(s).toHaveBeenCalled());
    expect((calls[0] as { video: { width: { ideal: number } } }).video.width.ideal).toBe(480);
  });
  it('adaptive FPS goes down when frames are slow and up when cheap, within 5..15', () => {
    const f = new FpsController();
    for (let i = 0; i < 40; i++) f.update(200); expect(f.target).toBe(5);
    for (let i = 0; i < 80; i++) f.update(2); expect(f.target).toBe(15);
  });
});

describe('AnalysisWorkerHost lifecycle', () => {
  class FakeWorker implements WorkerLike {
    onmessage: ((e: MessageEvent) => void) | null = null; onerror: ((e: ErrorEvent) => void) | null = null;
    terminated = false; sent: unknown[] = [];
    postMessage(m: { type: string; id?: number }) { this.sent.push(m); if (m.type === 'analyze') queueMicrotask(() => this.onmessage?.({ data: { type: 'result', id: m.id, features: features(), ms: 2 } } as MessageEvent)); }
    terminate() { this.terminated = true; }
  }
  const input = () => ({ full: new Uint8ClampedArray(4), crop: new Uint8ClampedArray(4), box: null, regions: null });
  it('starts lazily, resolves results, and terminates cleanly', async () => {
    const made: FakeWorker[] = [];
    const h = new AnalysisWorkerHost(() => { const w = new FakeWorker(); made.push(w); return w; });
    expect(h.running).toBe(false); expect(made.length).toBe(0);
    const r = await h.analyze(input());
    expect(r!.ms).toBe(2); expect(h.running).toBe(true); expect(h.count).toBe(1);
    h.stop();
    expect(made[0].terminated).toBe(true); expect(h.running).toBe(false);
  });
  it('stop() resolves in-flight requests with null (no hanging promises) and can restart', async () => {
    let w: FakeWorker | null = null;
    const h = new AnalysisWorkerHost(() => { w = new FakeWorker(); w.postMessage = () => {}; return w; });
    const p = h.analyze(input());
    h.stop();
    expect(await p).toBeNull(); expect(h.busy).toBe(false);
    const h2 = new AnalysisWorkerHost(() => new FakeWorker());
    await h2.analyze(input()); h2.stop(); await h2.analyze(input()); expect(h2.running).toBe(true); h2.stop();
  });
});

describe('IdentityEngine', () => {
  const model = { id: 'm', version: '1', dim: 2, embed: async () => new Float32Array([1, 0]) };
  const tpl: IdentityTemplate = { v: 1, modelId: 'm', modelVersion: '1', embeddings: [[1, 0]], createdAt: 0 };
  it('is UNAVAILABLE without a model (no fabricated identity scores)', () => {
    expect(new IdentityEngine().match(tpl, new Float32Array([1, 0]), 1).state).toBe('UNAVAILABLE');
  });
  it('matches, mismatches, handles low quality and version mismatch', () => {
    const id = new IdentityEngine(); id.setModel(model);
    expect(id.match(tpl, new Float32Array([1, 0.05]), 0.9).state).toBe('PASS');
    expect(id.match(tpl, new Float32Array([0, 1]), 0.9).state).toBe('FAIL');
    expect(id.match(tpl, new Float32Array([1, 0]), 0.2).state).toBe('UNKNOWN');
    expect(id.match(null, new Float32Array([1, 0]), 0.9).state).toBe('UNKNOWN');
    expect(id.match({ ...tpl, modelVersion: '0' }, new Float32Array([1, 0]), 0.9).state).toBe('UNKNOWN');
    expect(cosine([1, 0], [0, 1])).toBe(0);
  });
});
