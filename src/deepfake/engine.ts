import type { Evidence, FrameSample } from '../core/types';
import { evidence, unavailable, unknown } from '../core/types';
import { mean, median, pearson, std } from '../core/util';
import { faceWidth } from '../face/landmarks';

/** Optional plugin for a small trained model. None is bundled and none is downloaded automatically. */
export interface DeepfakePlugin {
  id: string;
  evaluate(frames: FrameSample[]): Promise<{ state: 'PASS' | 'FAIL' | 'UNKNOWN'; score: number | null; reason: string }>;
}
const plugins: DeepfakePlugin[] = [];
export const registerDeepfakePlugin = (p: DeepfakePlugin): void => { plugins.push(p); };
export const clearDeepfakePlugins = (): void => { plugins.length = 0; };
export const deepfakePluginIds = (): string[] => plugins.map((p) => p.id);

/** Landmark jitter: high-pass energy relative to face width (3-point moving average removed). */
export function landmarkJitter(frames: FrameSample[]): number {
  const f = frames.filter((x) => x.lm && x.faces === 1);
  if (f.length < 8) return NaN;
  const pts = [1, 33, 263, 61, 291, 152, 10, 234, 454];
  const e: number[] = [];
  for (let i = 1; i < f.length - 1; i++) {
    let s = 0;
    for (const p of pts) {
      for (let c = 0; c < 2; c++) {
        const v = f[i].lm![p * 2 + c], avg = (f[i - 1].lm![p * 2 + c] + v + f[i + 1].lm![p * 2 + c]) / 3;
        s += (v - avg) ** 2;
      }
    }
    e.push(Math.sqrt(s / (pts.length * 2)) / Math.max(1e-6, faceWidth(f[i].lm!)));
  }
  return mean(e);
}

/**
 * First-stage handcrafted screening. It looks for anomalies; finding none does NOT prove the video is
 * genuine, so a PASS here only means "no anomaly seen by these weak checks".
 */
export class DeepfakeLiteEngine {
  evaluate(frames: FrameSample[]): Evidence {
    const E = 'DeepfakeLiteEngine';
    const f = frames.filter((x) => x.lm && x.faces === 1 && x.features);
    if (f.length < 15) return unknown(E, 'not enough frames');
    const jitter = landmarkJitter(f);
    const ring = f.map((x) => x.features!.ringRatio).filter((v) => v > 0);
    const ringCv = ring.length > 5 ? std(ring) / Math.max(1e-6, mean(ring)) : 0;
    const sharp = f.map((x) => x.features!.sharp);
    const sharpCv = std(sharp) / Math.max(1e-6, mean(sharp));
    const asym = std(f.map((x) => x.features!.lrAsym));
    const bl = f.map((x) => x.blend.eyeBlinkLeft ?? 0), br = f.map((x) => x.blend.eyeBlinkRight ?? 0);
    const blinkActive = Math.max(...bl) > 0.5;
    const blinkSym = blinkActive ? pearson(bl, br) : null;
    const anomalies: string[] = [];
    if (jitter > 0.012) anomalies.push('landmark jitter');
    if (ringCv > 1.5) anomalies.push('unstable face boundary texture');
    if (sharpCv > 1.0) anomalies.push('unstable texture sharpness');
    if (asym > 0.15) anomalies.push('unstable left/right lighting');
    if (blinkSym !== null && blinkSym < 0.5) anomalies.push('asymmetric blinking');
    const m = {
      jitter: round(jitter, 5), ringCv: round(ringCv, 2), sharpCv: round(sharpCv, 2), lightAsymStd: round(asym, 3),
      blinkSymmetry: blinkSym === null ? null : round(blinkSym, 2), anomalies: anomalies.join(', ') || 'none',
      medianRing: round(median(ring), 2), plugins: plugins.length
    };
    if (anomalies.length >= 2) return evidence(E, 'FAIL', `multiple anomalies: ${anomalies.join(', ')}`, 0.2, m, true);
    if (anomalies.length === 1) return unknown(E, `one anomaly: ${anomalies[0]}`, m);
    return evidence(E, 'PASS', 'no anomalies seen (weak screening, not proof)', 0.5, m, true);
  }

  /** Runs registered plugins (none by default). Plugin FAIL is mandatory-reject material; UNKNOWN never passes. */
  async evaluatePlugins(frames: FrameSample[]): Promise<Evidence> {
    if (!plugins.length) return unavailable('DeepfakePlugin', 'no trained deepfake model installed');
    const rs = await Promise.all(plugins.map((p) => p.evaluate(frames)));
    const worst = rs.find((r) => r.state === 'FAIL') ?? rs.find((r) => r.state === 'UNKNOWN') ?? rs[0];
    return evidence('DeepfakePlugin', worst.state, worst.reason, worst.score, { plugins: plugins.length }, true);
  }
}
const round = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d;
