import type { Evidence, FrameSample } from '../core/types';
import { evidence, unknown } from '../core/types';
import { mean, pearson, secureInt, secureNonce, std } from '../core/util';

/**
 * Hues of similar luminance. Only the chroma changes, steps last >= 700 ms (< 1.5 Hz) and brightness stays
 * constant, so the sequence is comfortable and cannot trigger photosensitive flicker.
 */
export const PALETTE: [number, number, number][] = [
  [215, 70, 70], [70, 195, 90], [80, 110, 235], [215, 185, 60], [60, 195, 205], [200, 80, 200]
];
export const NEUTRAL: [number, number, number] = [150, 150, 150];
export const STEP_MS = 800;

export interface ScreenStep { color: [number, number, number]; startMs: number; endMs: number }

export class SceneLockPlan {
  readonly nonce: string;
  readonly steps: ScreenStep[];
  constructor(count = 6, rng: Crypto = globalThis.crypto) {
    this.nonce = secureNonce(16, rng);
    const colors: [number, number, number][] = [NEUTRAL];
    let last = -1;
    for (let i = 0; i < count; i++) {
      let k: number;
      do { k = secureInt(PALETTE.length, rng); } while (k === last);
      last = k; colors.push(PALETTE[k]);
    }
    this.steps = colors.map((c, i) => ({ color: c, startMs: i * STEP_MS, endMs: (i + 1) * STEP_MS }));
  }
  get durationMs(): number { return this.steps.length * STEP_MS; }
  /** The expected colour on screen at time `ms` after start. */
  colorAt(ms: number): [number, number, number] {
    for (const s of this.steps) if (ms >= s.startMs && ms < s.endMs) return s.color;
    return NEUTRAL;
  }
}

const chroma = (c: number[]): [number, number] => { const s = c[0] + c[1] + c[2] || 1; return [c[0] / s, c[1] / s]; };

export interface SceneLockParams { minFrames: number; corrThr: number; minAmp: number; minRegions: number; maxLagMs: number }
export const SCENELOCK_DEFAULTS: SceneLockParams = { minFrames: 14, corrThr: 0.5, minAmp: 0.003, minRegions: 4, maxLagMs: 400 };

export interface SceneLockResult { evidence: Evidence; a: Evidence; b: Evidence; d: Evidence }

export class SceneLockEngine {
  constructor(private p: SceneLockParams = SCENELOCK_DEFAULTS) {}

  /**
   * A: illumination response, D: cross-region consistency, C: freshness (the colour sequence is a fresh random
   * per-session plan, so a recording made earlier cannot match it), B: environmental motion.
   * `frames` must be only those captured while the plan was displayed; `t0` is the plan start time.
   */
  evaluate(plan: SceneLockPlan, t0: number, frames: FrameSample[], motion?: Evidence): SceneLockResult {
    const E = 'SceneLockEngine';
    const f = frames.filter((x) => x.faces === 1 && x.features && x.features.regions.length === 6 && x.features.regions.every((r) => r.every(Number.isFinite)));
    const b = motion ?? unknown('SceneLockB', 'motion correlation not evaluated');
    const total = Math.max(1, frames.length);
    if (f.length < this.p.minFrames || f.length / total < 0.6) {
      const u = unknown(E, 'not enough clean face frames during the colour sequence', { frames: f.length, of: frames.length });
      return { evidence: u, a: u, b, d: u };
    }
    const ts = f.map((x) => x.t - t0);
    let best: { lag: number; regionCorr: number[]; amp: number[] } | null = null;
    let worst: { regionCorr: number[] } | null = null;
    let bestScore = -Infinity, worstScore = Infinity;
    for (let lag = 0; lag <= this.p.maxLagMs; lag += 100) {
      const exp = ts.map((t) => chroma(plan.colorAt(t - lag)));
      const er = exp.map((e) => e[0]), eg = exp.map((e) => e[1]);
      const regionCorr: number[] = [], amp: number[] = [];
      for (let k = 0; k < 6; k++) {
        const cr = f.map((x) => chroma(x.features!.regions[k])[0]), cg = f.map((x) => chroma(x.features!.regions[k])[1]);
        // detrend slow ambient drift/auto-exposure with a short moving average
        const hr = highpass(cr), hg = highpass(cg);
        const c = (pearson(hr, highpass(er)) + pearson(hg, highpass(eg))) / 2;
        regionCorr.push(c);
        const sw = std(er) + std(eg);
        amp.push(sw > 0 ? (std(hr) + std(hg)) / 2 : 0);
      }
      const sc = mean(regionCorr);
      if (sc > bestScore) { bestScore = sc; best = { lag, regionCorr, amp }; }
      if (sc < worstScore) { worstScore = sc; worst = { regionCorr }; }
    }
    const { lag, regionCorr, amp } = best!;
    const responding = regionCorr.filter((c, i) => c > this.p.corrThr && amp[i] > this.p.minAmp).length;
    // inverted response: no lag gives a positive match, while some lag matches strongly with the opposite sign
    const negative = worstScore < -0.4 && bestScore < Math.abs(worstScore) * 0.5 ? worst!.regionCorr.filter((c) => c < -0.3).length : 0;
    // D: do regions move together? mean pairwise correlation of their chroma series
    const series = [0, 1, 2, 3, 4, 5].map((k) => highpass(f.map((x) => chroma(x.features!.regions[k])[0] + chroma(x.features!.regions[k])[1])));
    const pair: number[] = [];
    for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) pair.push(pearson(series[i], series[j]));
    const cross = mean(pair);
    const m = {
      lagMs: lag, responding, negative, crossRegionCorr: round(cross, 2), meanAmp: round(mean(amp), 4),
      regionCorr: regionCorr.map((c) => round(c, 2)).join(' '), nonce: plan.nonce.slice(0, 8)
    };
    const a = responding >= this.p.minRegions
      ? evidence('SceneLockA', 'PASS', `${responding}/6 face regions follow the random colour sequence`, mean(regionCorr), m, true)
      : negative >= 3
        ? evidence('SceneLockA', 'FAIL', 'face illumination moves opposite to the displayed colours', 0, m, true)
        : unknown('SceneLockA', mean(amp) < this.p.minAmp ? 'illumination response below the noise floor (dim room, low brightness or camera auto white balance)' : 'regions do not clearly follow the sequence', m);
    const d = cross > 0.3
      ? evidence('SceneLockD', 'PASS', 'regions change consistently together', cross, m, true)
      : unknown('SceneLockD', 'regions change inconsistently', m);
    let out: Evidence;
    if (a.state === 'FAIL') out = evidence(E, 'FAIL', a.reason, 0, m, true);
    else if (a.state === 'PASS' && d.state === 'PASS' && b.state !== 'FAIL') out = evidence(E, 'PASS', 'fresh random colour sequence reflected consistently on the face (experimental, research-grade)', mean(regionCorr), m, true);
    else out = unknown(E, a.state !== 'PASS' ? a.reason : d.state !== 'PASS' ? d.reason : b.reason, m);
    return { evidence: out, a, b, d };
  }

  /** B: face motion vs background motion from block-matching flow. Never FAILs: coupling is only reported. */
  motionCorrelation(frames: FrameSample[]): Evidence {
    const E = 'SceneLockB';
    const f = frames.filter((x) => x.features && x.faces === 1);
    if (f.length < 12) return unknown(E, 'not enough frames');
    const fm = f.map((x) => Math.hypot(x.features!.faceMotion[0], x.features!.faceMotion[1]));
    const bm = f.map((x) => Math.hypot(x.features!.bgMotion[0], x.features!.bgMotion[1]));
    const mf = mean(fm), mb = mean(bm);
    const ratio = mf / (mb + 0.05);
    const coupling = pearson(fm, bm);
    const m = { faceMotion: round(mf, 2), bgMotion: round(mb, 2), ratio: round(ratio, 2), coupling: round(coupling, 2) };
    if (mf < 0.25) return unknown(E, 'little face movement to compare', m);
    if (ratio >= 2) return evidence(E, 'PASS', 'face moves independently of a steadier background', Math.min(1, ratio / 6), m, true);
    return unknown(E, 'face and background move together (handheld device or scene motion)', m);
  }
}

function highpass(x: number[], w = 5): number[] {
  const out: number[] = [];
  for (let i = 0; i < x.length; i++) {
    let s = 0, n = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(x.length - 1, i + w); j++) { s += x[j]; n++; }
    out.push(x[i] - s / n);
  }
  return out;
}
const round = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d;
