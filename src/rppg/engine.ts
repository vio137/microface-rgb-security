import type { Evidence, FrameSample } from '../core/types';
import { evidence, unknown } from '../core/types';
import { dominantFrequency } from '../core/dsp';
import { std } from '../core/util';

const FS = 15;

/** Linear resample of (t,value) onto a uniform grid at FS Hz. */
export function resample(t: number[], v: number[]): number[] {
  if (t.length < 2) return [];
  const out: number[] = [];
  const t0 = t[0], t1 = t[t.length - 1];
  let j = 0;
  for (let x = t0; x <= t1; x += 1000 / FS) {
    while (j < t.length - 2 && t[j + 1] < x) j++;
    const a = t[j], b = t[j + 1];
    const w = b > a ? (x - a) / (b - a) : 0;
    out.push(v[j] + (v[j + 1] - v[j]) * Math.min(1, Math.max(0, w)));
  }
  return out;
}

/** POS (Plane-Orthogonal-to-Skin) pulse signal from an RGB trace sampled uniformly. */
export function posSignal(r: number[], g: number[], b: number[], win = 24): number[] {
  const n = r.length, h = new Array(n).fill(0);
  for (let s = 0; s + win <= n; s++) {
    const seg = (a: number[]) => { const x = a.slice(s, s + win); const m = x.reduce((p, q) => p + q, 0) / win || 1; return x.map((q) => q / m); };
    const R = seg(r), G = seg(g), B = seg(b);
    const s1 = G.map((q, i) => q - B[i]);
    const s2 = G.map((q, i) => -2 * R[i] + q + B[i]);
    const a = std(s1) / (std(s2) || 1);
    const p = s1.map((q, i) => q + a * s2[i]);
    const m = p.reduce((x, y) => x + y, 0) / win;
    for (let i = 0; i < win; i++) h[s + i] += p[i] - m;
  }
  return h;
}

export interface RppgOptions { minSeconds: number; minSnr: number }
export const RPPG_DEFAULTS: RppgOptions = { minSeconds: 8, minSnr: 1.2 };

/**
 * Experimental remote photoplethysmography. Returns PASS ("pulse-like signal") or UNKNOWN. It never returns
 * FAIL (no pulse does not prove an attack) and a PASS here must never be the only liveness evidence.
 */
export class RPPGEngine {
  constructor(private o: RppgOptions = RPPG_DEFAULTS) {}

  evaluate(frames: FrameSample[]): Evidence {
    const E = 'RPPGEngine';
    const f = frames.filter((x) => x.faces === 1 && x.features && x.features.regions.length === 6 && x.features.regions[0].every((v) => Number.isFinite(v)));
    if (f.length < 30) return unknown(E, 'not enough frames with measurable skin regions', { frames: f.length });
    const secs = (f[f.length - 1].t - f[0].t) / 1000;
    const fsEst = f.length / secs;
    if (secs < this.o.minSeconds) return unknown(E, `needs ${this.o.minSeconds}s of capture, have ${secs.toFixed(1)}s`, { seconds: Math.round(secs * 10) / 10 });
    if (fsEst < 8) return unknown(E, 'frame rate too low for pulse analysis', { fps: Math.round(fsEst) });
    const lumStd = std(f.map((x) => x.features!.meanLum));
    const motion = std(f.map((x) => x.lm![2])) / 0.01;
    if (lumStd > 12) return unknown(E, 'scene brightness changes too much', { lumStd: Math.round(lumStd) });
    if (motion > 8) return unknown(E, 'too much head movement', { motion: Math.round(motion) });

    const t = f.map((x) => x.t);
    const regions = [0, 1, 2]; // forehead, left cheek, right cheek
    const peaks: { f: number; snr: number }[] = [];
    for (const k of regions) {
      const R = resample(t, f.map((x) => x.features!.regions[k][0]));
      const G = resample(t, f.map((x) => x.features!.regions[k][1]));
      const B = resample(t, f.map((x) => x.features!.regions[k][2]));
      peaks.push(dominantFrequency(posSignal(R, G, B), FS, 0.75, 3.0));
    }
    const fs2 = peaks.map((p) => p.f), snrs = peaks.map((p) => p.snr);
    const spread = Math.max(...fs2) - Math.min(...fs2);
    const snr = Math.min(...snrs);
    const bpm = (fs2.reduce((a, b) => a + b, 0) / fs2.length) * 60;
    const m = { seconds: Math.round(secs * 10) / 10, fps: Math.round(fsEst), bpm: Math.round(bpm), minSnr: Math.round(snr * 100) / 100, regionSpreadHz: Math.round(spread * 100) / 100, quality: Math.round(Math.min(1, snr / 3) * 100) / 100 };
    if (snr >= this.o.minSnr && spread < 0.2) return evidence(E, 'PASS', 'consistent pulse-like periodicity across regions (supporting evidence only)', Math.min(1, snr / 3), m, true);
    return unknown(E, 'no reliable pulse signal (quality too low or regions disagree)', m);
  }
}
