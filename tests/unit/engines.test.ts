import { describe, expect, it } from 'vitest';
import { FaceEngine, frameQuality } from '../../src/face/engine';
import { PassiveLivenessEngine, countBlinks } from '../../src/passive-liveness/engine';
import { PADLiteEngine, planarity } from '../../src/pad/engine';
import { DeepfakeLiteEngine, clearDeepfakePlugins, registerDeepfakePlugin } from '../../src/deepfake/engine';
import { TemporalEngine, captureIntegrity } from '../../src/temporal/engine';
import { frame, features, naturalClip, landmarks } from '../helpers';
import type { FrameSample } from '../../src/core/types';

const still = (n = 40, t0 = 0): FrameSample[] => Array.from({ length: n }, (_, i) => frame(t0 + i * 100, {}));

describe('FaceEngine (detection rules on landmark output)', () => {
  it('UNKNOWN with no frames or no face', () => {
    const e = new FaceEngine();
    expect(e.evaluate([]).state).toBe('UNKNOWN');
    expect(e.evaluate(Array.from({ length: 15 }, (_, i) => frame(i * 100, {}, { faces: 0, lm: null }))).state).toBe('UNKNOWN');
  });
  it('FAIL on multiple faces', () => {
    const fs = Array.from({ length: 15 }, (_, i) => frame(i * 100, {}, { faces: 2 }));
    expect(new FaceEngine().evaluate(fs).state).toBe('FAIL');
  });
  it('PASS for a single centred face with good size and light', () => {
    expect(new FaceEngine().evaluate(still(15)).state).toBe('PASS');
  });
  it('UNKNOWN when too small, clipped at the edge, off-centre, dark or overexposed', () => {
    const mk = (o: Parameters<typeof frame>[1], f?: Partial<ReturnType<typeof features>>) => Array.from({ length: 15 }, (_, i) => frame(i * 100, o, { features: features(f) }));
    expect(new FaceEngine().evaluate(mk({ scale: 0.15 })).state).toBe('UNKNOWN');
    expect(new FaceEngine().evaluate(mk({ cx: 0.95 })).state).toBe('UNKNOWN');
    expect(new FaceEngine().evaluate(mk({}, { meanLum: 20 })).state).toBe('UNKNOWN');
    expect(new FaceEngine().evaluate(mk({}, { meanLum: 240 })).state).toBe('UNKNOWN');
  });
  it('quality flags implausible landmark layouts', () => {
    const f = frame(0, {});
    const lm = f.lm!; lm[152 * 2 + 1] = 0.1; // chin above the nose
    expect(frameQuality(f)!.plausible).toBe(false);
  });
});

describe('blink detection', () => {
  it('counts short closures only', () => {
    const t = Array.from({ length: 30 }, (_, i) => i * 100);
    const l = t.map((x) => (x >= 500 && x <= 700 ? 0.9 : 0.05));
    expect(countBlinks(l, t)).toBe(1);
    const long = t.map((x) => (x >= 500 && x <= 2000 ? 0.9 : 0.05));
    expect(countBlinks(long, t)).toBe(0);
  });
});

describe('PassiveLivenessEngine', () => {
  it('PASS for natural movement, blink and expression', () => {
    expect(new PassiveLivenessEngine().evaluate(naturalClip()).state).toBe('PASS');
  });
  it('UNKNOWN with too few frames or too short a window', () => {
    expect(new PassiveLivenessEngine().evaluate(naturalClip(1)).state).toBe('UNKNOWN');
  });
  it('FAIL for a perfectly static face over several seconds', () => {
    const e = new PassiveLivenessEngine().evaluate(still(60));
    expect(e.state).toBe('FAIL');
  });
  it('FAIL when landmarks teleport between frames', () => {
    const c = naturalClip();
    c[30].lm = landmarks({ cx: 0.2 });
    expect(new PassiveLivenessEngine().evaluate(c).state).toBe('FAIL');
  });
});

describe('PADLiteEngine', () => {
  const moving = (planar: boolean): FrameSample[] => Array.from({ length: 40 }, (_, i) => frame(i * 100, { planar, yaw: 25 * Math.sin(i / 5), pitch: 8 * Math.sin(i / 7), noise: 0.0008, seed: i }));
  it('measures higher landmark residual for a real 3D head than for a flat image', () => {
    const a = planarity(moving(false), 0.05), b = planarity(moving(true), 0.05);
    expect(a.residual!).toBeGreaterThan(b.residual! * 3);
  });
  it('FAIL when pose indices change but landmarks only follow a flat (affine) warp of one photo', () => {
    // a frontal photo warped by shear: the nose/cheek relation changes like a turn, but the mapping stays affine
    const photo = landmarks({ planar: true });
    const warped = Array.from({ length: 40 }, (_, i) => {
      const b = 1.4 * Math.sin(i / 4) + 0.5 * Math.sin(i / 9);
      const lm = new Float32Array(photo);
      for (let k = 0; k < lm.length; k += 2) lm[k] = photo[k] + b * (photo[k + 1] - 0.5);
      return frame(i * 100, {}, { lm });
    });
    expect(new PADLiteEngine().evaluate(warped).state).toBe('FAIL');
  });
  it('a rigidly moved flat photo shows no pose change, so flatness cannot be assessed (UNKNOWN)', () => {
    const fs = Array.from({ length: 40 }, (_, i) => frame(i * 100, { planar: true, cx: 0.5 + 0.05 * Math.sin(i / 4), scale: 0.4 + 0.02 * Math.sin(i / 5) }));
    expect(new PADLiteEngine().evaluate(fs).state).toBe('UNKNOWN');
  });
  it('PASS for a 3D head moving with clean texture', () => {
    expect(new PADLiteEngine().evaluate(moving(false)).state).toBe('PASS');
  });
  it('UNKNOWN without head movement (flatness not assessable)', () => {
    expect(new PADLiteEngine().evaluate(still(40)).state).toBe('UNKNOWN');
  });
  it('FAIL on persistent spectral spikes (screen pixel grid)', () => {
    const fs = moving(false).map((f) => ({ ...f, features: features({ moirePeak: 400 }) }));
    expect(new PADLiteEngine().evaluate(fs).state).toBe('FAIL');
  });
  it('UNKNOWN (not PASS) when strong glare is present', () => {
    const fs = moving(false).map((f) => ({ ...f, features: features({ specular: 0.2 }) }));
    expect(new PADLiteEngine().evaluate(fs).state).toBe('UNKNOWN');
  });
});

describe('DeepfakeLiteEngine', () => {
  it('UNKNOWN for short clips, PASS (weak) for a clean clip', () => {
    expect(new DeepfakeLiteEngine().evaluate(naturalClip(1)).state).toBe('UNKNOWN');
    const c = naturalClip().map((f) => ({ ...f, features: features({ lrAsym: 0.01 }) }));
    expect(new DeepfakeLiteEngine().evaluate(c).state).toBe('PASS');
  });
  it('FAIL with multiple anomalies, UNKNOWN with one', () => {
    const base = naturalClip();
    const two = base.map((f, i) => ({ ...f, features: features({ lrAsym: i % 2 ? 0.5 : -0.5, sharp: i % 5 === 0 ? 900 : 20 }) }));
    expect(new DeepfakeLiteEngine().evaluate(two).state).toBe('FAIL');
    const one = base.map((f, i) => ({ ...f, features: features({ lrAsym: i % 2 ? 0.5 : -0.5 }) }));
    expect(new DeepfakeLiteEngine().evaluate(one).state).toBe('UNKNOWN');
  });
  it('plugin interface: UNAVAILABLE without a model, uses a registered plugin when present', async () => {
    clearDeepfakePlugins();
    expect((await new DeepfakeLiteEngine().evaluatePlugins([])).state).toBe('UNAVAILABLE');
    registerDeepfakePlugin({ id: 't', evaluate: async () => ({ state: 'FAIL', score: 0.1, reason: 'synthetic' }) });
    expect((await new DeepfakeLiteEngine().evaluatePlugins([])).state).toBe('FAIL');
    clearDeepfakePlugins();
  });
});

describe('TemporalEngine and capture integrity', () => {
  const clip = () => naturalClip(6, 10, 9);
  it('PASS on a fresh clean clip', () => expect(new TemporalEngine().evaluate(clip()).state).toBe('PASS'));
  it('UNKNOWN with few frames', () => expect(new TemporalEngine().evaluate(clip().slice(0, 5)).state).toBe('UNKNOWN'));
  it('FAIL on duplicate frames (frozen/replayed)', () => {
    const c = clip().map((f) => ({ ...f, features: features({ hash: 123 }) }));
    expect(new TemporalEngine().evaluate(c).state).toBe('FAIL');
  });
  it('FAIL on non-monotonic or stale timestamps and drifting media clock', () => {
    const c = clip(); c[20].t = c[19].t - 5;
    expect(new TemporalEngine().evaluate(c).state).toBe('FAIL');
    const s = clip().map((f) => ({ ...f, ageMs: 900 }));
    expect(new TemporalEngine().evaluate(s).state).toBe('FAIL');
    const d = clip().map((f) => ({ ...f, mediaTime: f.t / 1000 / 3 }));
    expect(new TemporalEngine().evaluate(d).state).toBe('FAIL');
  });
  it('FAIL when a trajectory repeats exactly (looped video)', () => {
    const one = naturalClip(2, 10, 5);
    const looped = Array.from({ length: 60 }, (_, i) => ({ ...one[i % 20], t: i * 100, mediaTime: i / 10, features: features() }));
    expect(new TemporalEngine().evaluate(looped).state).toBe('FAIL');
  });
  it('UNKNOWN after a long stall', () => {
    const c = clip(); for (let i = 30; i < c.length; i++) { c[i].t += 3000; c[i].mediaTime = (c[i].mediaTime as number) + 3; }
    expect(new TemporalEngine().evaluate(c).state).toBe('UNKNOWN');
  });
  it('capture integrity: virtual camera FAIL, no label UNKNOWN, normal PASS, muted/ended FAIL', () => {
    const base = { readyState: 'live', muted: false, width: 480, height: 360 };
    expect(captureIntegrity({ ...base, label: 'OBS Virtual Camera' }).state).toBe('FAIL');
    expect(captureIntegrity({ ...base, label: null }).state).toBe('UNKNOWN');
    expect(captureIntegrity({ ...base, label: 'Integrated Webcam' }).state).toBe('PASS');
    expect(captureIntegrity({ ...base, label: 'x', muted: true }).state).toBe('FAIL');
    expect(captureIntegrity({ ...base, label: 'x', readyState: 'ended' }).state).toBe('FAIL');
  });
});
