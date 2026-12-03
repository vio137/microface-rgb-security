import { describe, expect, it } from 'vitest';
import { RPPGEngine } from '../../src/rppg/engine';
import { PALETTE, SceneLockEngine, SceneLockPlan, STEP_MS } from '../../src/scenelock/engine';
import { fft, globalShift, hashGray, laplacianVar, spectrumStats } from '../../src/core/dsp';
import { FrameAnalyzer, CROP, FULL_H, FULL_W } from '../../src/core/features';
import { frame, features } from '../helpers';
import type { FrameSample } from '../../src/core/types';

function noise(seed: number) { let s = seed; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 - 0.5; }; }

describe('rPPG', () => {
  const clip = (hz: number, amp: number, secs = 12, fps = 15) => {
    const r = noise(1);
    return Array.from({ length: secs * fps }, (_, i) => {
      const t = (i * 1000) / fps, s = t / 1000;
      const pulse = Math.sin(2 * Math.PI * hz * s);
      const reg = (k: number) => [120 + r() * 0.2, 150 + amp * pulse * (1 + 0.05 * k) + r() * 0.2, 100 + r() * 0.2];
      return frame(t, { noise: 0 }, { features: features({ regions: [reg(0), reg(1), reg(2), reg(0), reg(0), reg(0)] }) });
    });
  };
  it('recovers a 72 bpm pulse as supporting evidence', () => {
    const e = new RPPGEngine().evaluate(clip(1.2, 1.0));
    expect(e.state).toBe('PASS');
    expect(Math.abs((e.metrics.bpm as number) - 72)).toBeLessThan(8);
  });
  it('UNKNOWN for noise, short capture, or missing regions; never FAIL', () => {
    expect(new RPPGEngine().evaluate(clip(1.2, 0)).state).toBe('UNKNOWN');
    expect(new RPPGEngine().evaluate(clip(1.2, 1.0, 4)).state).toBe('UNKNOWN');
    const noReg = clip(1.2, 1).map((f) => ({ ...f, features: features() }));
    expect(new RPPGEngine().evaluate(noReg).state).toBe('UNKNOWN');
  });
});

describe('SceneLock', () => {
  const plan = new SceneLockPlan(6);
  const sim = (resp: number, fps = 15): FrameSample[] => {
    const r = noise(5);
    const n = Math.floor((plan.durationMs / 1000) * fps);
    return Array.from({ length: n }, (_, i) => {
      const t = (i * 1000) / fps;
      const c = plan.colorAt(Math.max(0, t - 200));
      const reg = (gain: number) => [120 + resp * gain * (c[0] - 150) + r() * 0.3, 120 + resp * gain * (c[1] - 150) + r() * 0.3, 120 + resp * gain * (c[2] - 150) + r() * 0.3];
      return frame(t, {}, { features: features({ regions: [reg(1), reg(0.9), reg(0.8), reg(1.1), reg(0.7), reg(0.6)] }) });
    });
  };
  it('plan uses CSPRNG colours with no immediate repeat, long steps and constant-ish luminance', () => {
    for (let i = 0; i < 30; i++) {
      const p = new SceneLockPlan(6);
      for (let k = 2; k < p.steps.length; k++) expect(p.steps[k].color).not.toEqual(p.steps[k - 1].color);
      p.steps.forEach((s) => expect(s.endMs - s.startMs).toBeGreaterThanOrEqual(700));
    }
    const lum = PALETTE.map((c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
    expect(Math.max(...lum) - Math.min(...lum)).toBeLessThan(120);
    expect(STEP_MS).toBeGreaterThanOrEqual(700);
    expect(new Set(Array.from({ length: 20 }, () => new SceneLockPlan(6).nonce)).size).toBe(20);
  });
  it('PASS when all regions follow the fresh sequence', () => {
    const e = new SceneLockEngine().evaluate(plan, 0, sim(0.1));
    expect(e.evidence.state).toBe('PASS');
  });
  it('UNKNOWN when nothing reflects (no response is not proof of an attack)', () => {
    const e = new SceneLockEngine().evaluate(plan, 0, sim(0));
    expect(e.evidence.state).toBe('UNKNOWN');
  });
  it('does not PASS a response recorded for a different (stale) plan', () => {
    const other = new SceneLockPlan(6);
    const frames = sim(0.1).map((f) => f);
    const e = new SceneLockEngine().evaluate(other, 0, frames);
    // different random plan: with 6 colours each step coincidence is unlikely; allow rare equal plans
    if (JSON.stringify(other.steps) !== JSON.stringify(plan.steps)) expect(e.evidence.state).not.toBe('PASS');
  });
  it('FAIL when illumination moves opposite to the displayed colours', () => {
    expect(new SceneLockEngine().evaluate(plan, 0, sim(-0.1)).evidence.state).toBe('FAIL');
  });
  it('UNKNOWN with too few clean frames', () => {
    expect(new SceneLockEngine().evaluate(plan, 0, sim(0.1).slice(0, 5)).evidence.state).toBe('UNKNOWN');
  });
  it('motion correlation: independent face motion is PASS, coupled or idle is UNKNOWN (never FAIL)', () => {
    const mk = (fm: number, bm: number) => Array.from({ length: 30 }, (_, i) => frame(i * 100, {}, { features: features({ faceMotion: [fm * (i % 2 ? 1 : 0.5), 0], bgMotion: [bm * (i % 2 ? 1 : 0.5), 0] }) }));
    const eng = new SceneLockEngine();
    expect(eng.motionCorrelation(mk(2, 0)).state).toBe('PASS');
    expect(eng.motionCorrelation(mk(2, 2)).state).toBe('UNKNOWN');
    expect(eng.motionCorrelation(mk(0, 0)).state).toBe('UNKNOWN');
  });
});

describe('dsp + frame analyzer', () => {
  it('fft of an impulse is flat', () => {
    const re = new Float64Array(8), im = new Float64Array(8); re[0] = 1; fft(re, im);
    re.forEach((v) => expect(v).toBeCloseTo(1)); 
  });
  it('spectrum: periodic grid gives a far higher peak ratio than noise', () => {
    const r = noise(2);
    const n = 64, grid = new Uint8Array(n * n), nz = new Uint8Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { grid[y * n + x] = 128 + (x % 3 === 0 ? 40 : 0) + r() * 6; nz[y * n + x] = 128 + r() * 60; }
    expect(spectrumStats(grid, n).moirePeak).toBeGreaterThan(spectrumStats(nz, n).moirePeak * 3);
  });
  it('laplacian variance grows with detail; hash changes with any pixel', () => {
    const flat = new Uint8Array(100).fill(100), edge = new Uint8Array(100).map((_, i) => (i % 2 ? 200 : 20));
    expect(laplacianVar(edge, 10, 10)).toBeGreaterThan(laplacianVar(flat, 10, 10));
    const a = new Uint8Array(50), b = new Uint8Array(50); b[7] = 1;
    expect(hashGray(a)).not.toBe(hashGray(b)); expect(hashGray(a)).toBe(hashGray(new Uint8Array(50)));
  });
  it('global shift finds the translation', () => {
    const w = 40, h = 30, a = new Uint8Array(w * h), b = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) a[y * w + x] = (Math.sin(x / 3) * 60 + Math.cos(y / 4) * 60 + 128) | 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) b[y * w + x] = a[y * w + Math.max(0, x - 2)];
    const s = globalShift(a, b, w, h, () => true, 3, 1);
    expect(s.dx).toBe(2); expect(s.dy).toBe(0);
  });
  it('FrameAnalyzer: identical consecutive frames hash equal, motion is measured, regions averaged', () => {
    const an = new FrameAnalyzer();
    const full = new Uint8ClampedArray(FULL_W * FULL_H * 4), crop = new Uint8ClampedArray(CROP * CROP * 4);
    for (let i = 0; i < full.length; i += 4) { const v = (i / 4) % 50 * 3; full[i] = v; full[i + 1] = v; full[i + 2] = v; full[i + 3] = 255; }
    for (let i = 0; i < crop.length; i += 4) { crop[i] = 200; crop[i + 1] = 100; crop[i + 2] = 50; crop[i + 3] = 255; }
    const inp = { full, crop, box: { x: 0.3, y: 0.3, w: 0.4, h: 0.4 }, regions: [[0.4, 0.4, 0.2, 0.2]] };
    const a = an.analyze(inp), b = an.analyze({ ...inp, full: full.slice(), crop: crop.slice() });
    expect(a.hash).toBe(b.hash);
    expect(b.faceMotion).toEqual([0, 0]);
    expect(a.regions[0][0]).toBeCloseTo(200);
    expect(a.regions[0][1]).toBeCloseTo(100);
  });
});
