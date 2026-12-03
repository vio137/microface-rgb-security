import type { Evidence, FrameSample } from '../core/types';
import { evidence, unknown } from '../core/types';
import { mean, pearson, std } from '../core/util';
import { blinkLevel, browLevel, faceWidth, pitchIndex, rollDeg, smileLevel, yawIndex, NUM_POINTS } from '../face/landmarks';

/**
 * Non-rigid residual between two landmark sets after the best similarity transform (scale+rotation+shift),
 * normalised by face width. Zero for a rigidly moving flat image, positive for deforming faces.
 */
export function nonRigidResidual(a: Float32Array, b: Float32Array, step = 2): number {
  const n = Math.floor(NUM_POINTS / step);
  let ax = 0, ay = 0, bx = 0, by = 0;
  for (let k = 0; k < n; k++) { const i = k * step; ax += a[i * 2]; ay += a[i * 2 + 1]; bx += b[i * 2]; by += b[i * 2 + 1]; }
  ax /= n; ay /= n; bx /= n; by /= n;
  let num_r = 0, num_i = 0, den = 0;
  for (let k = 0; k < n; k++) {
    const i = k * step;
    const pr = a[i * 2] - ax, pi = a[i * 2 + 1] - ay, qr = b[i * 2] - bx, qi = b[i * 2 + 1] - by;
    num_r += pr * qr + pi * qi; num_i += pr * qi - pi * qr; den += pr * pr + pi * pi;
  }
  if (den < 1e-12) return 0;
  const wr = num_r / den, wi = num_i / den;
  let err = 0;
  for (let k = 0; k < n; k++) {
    const i = k * step;
    const pr = a[i * 2] - ax, pi = a[i * 2 + 1] - ay, qr = b[i * 2] - bx, qi = b[i * 2 + 1] - by;
    const er = wr * pr - wi * pi - qr, ei = wr * pi + wi * pr - qi;
    err += er * er + ei * ei;
  }
  return Math.sqrt(err / n) / Math.max(1e-6, faceWidth(b));
}

export interface PassiveParams { minFrames: number; minSeconds: number; nonRigid: number; headStd: number; expressionStd: number; gazeStd: number }
export const PASSIVE_DEFAULTS: PassiveParams = { minFrames: 14, minSeconds: 2.5, nonRigid: 0.004, headStd: 0.012, expressionStd: 0.04, gazeStd: 0.03 };

export function countBlinks(levels: number[], times: number[], thr = 0.5): number {
  let blinks = 0, closedAt: number | null = null;
  for (let i = 0; i < levels.length; i++) {
    if (levels[i] >= thr && closedAt === null) closedAt = times[i];
    else if (levels[i] < thr * 0.7 && closedAt !== null) {
      const d = times[i] - closedAt;
      if (d <= 700) blinks++; // blinks are short; long closures are not counted as blinks
      closedAt = null;
    }
  }
  return blinks;
}

/** Combines several independent weak signals; no single signal can pass. */
export class PassiveLivenessEngine {
  constructor(private p: PassiveParams = PASSIVE_DEFAULTS) {}

  evaluate(all: FrameSample[]): Evidence {
    const E = 'PassiveLivenessEngine';
    const f = all.filter((x) => x.lm && x.faces === 1);
    if (f.length < this.p.minFrames) return unknown(E, 'not enough face frames', { frames: f.length });
    const secs = (f[f.length - 1].t - f[0].t) / 1000;
    if (secs < this.p.minSeconds) return unknown(E, 'observation too short', { seconds: Math.round(secs * 10) / 10 });

    const t = f.map((x) => x.t);
    const blink = f.map((x) => blinkLevel(x.blend, x.lm));
    const blinks = countBlinks(blink, t);
    const yaw = f.map((x) => yawIndex(x.lm!)), pitch = f.map((x) => pitchIndex(x.lm!)), roll = f.map((x) => rollDeg(x.lm!) / 100);
    const headStd = Math.max(std(yaw), std(pitch), std(roll));

    // non-rigid micro-deformation between frames 3 apart
    const res: number[] = [];
    for (let i = 3; i < f.length; i += 1) res.push(nonRigidResidual(f[i - 3].lm!, f[i].lm!));
    const nonRigid = mean(res);

    const gaze = f.map((x) => ((x.blend.eyeLookInLeft ?? 0) + (x.blend.eyeLookOutRight ?? 0)) - ((x.blend.eyeLookOutLeft ?? 0) + (x.blend.eyeLookInRight ?? 0)));
    const gazeStd = std(gaze);
    const expr = Math.max(std(f.map((x) => smileLevel(x.blend))), std(f.map((x) => browLevel(x.blend))), std(f.map((x) => x.blend.jawOpen ?? 0)));

    // teleport check: no landmark jump between consecutive frames larger than 0.35 face widths
    let maxJump = 0;
    for (let i = 1; i < f.length; i++) {
      const d = Math.hypot(f[i].lm![2] - f[i - 1].lm![2], f[i].lm![3] - f[i - 1].lm![3]) / Math.max(1e-6, faceWidth(f[i].lm!));
      maxJump = Math.max(maxJump, d);
    }
    // landmark motion agrees with pixel optical flow of the face (sanity, when both exist)
    const lmDx: number[] = [], flowDx: number[] = [];
    for (let i = 1; i < f.length; i++) {
      const fm = f[i].features?.faceMotion;
      if (!fm) continue;
      lmDx.push((f[i].lm![2] - f[i - 1].lm![2]) * 80); flowDx.push(fm[0]);
    }
    const flowCorr = lmDx.length > 8 && std(lmDx) > 0.15 ? pearson(lmDx, flowDx) : null;

    const signals = {
      blink: blinks >= 1,
      headMotion: headStd > this.p.headStd,
      nonRigid: nonRigid > this.p.nonRigid,
      gaze: gazeStd > this.p.gazeStd,
      expression: expr > this.p.expressionStd
    };
    const positives = Object.values(signals).filter(Boolean).length;
    const m = {
      seconds: Math.round(secs * 10) / 10, frames: f.length, blinks, headStd: round(headStd, 4), nonRigid: round(nonRigid, 5),
      gazeStd: round(gazeStd, 4), exprStd: round(expr, 4), maxJump: round(maxJump, 3),
      flowCorr: flowCorr === null ? null : round(flowCorr, 2), positives
    };
    if (maxJump > 0.35) return evidence(E, 'FAIL', 'landmarks teleport between frames (spliced or injected frames)', 0, m);
    if (flowCorr !== null && flowCorr < -0.2) return evidence(E, 'FAIL', 'landmark motion contradicts pixel motion', 0.1, m);
    if (positives >= 3) return evidence(E, 'PASS', `${positives}/5 natural-life signals present`, positives / 5, m);
    if (positives <= 1 && secs >= 4) return evidence(E, 'FAIL', 'almost no natural variation (static image or frozen face)', positives / 5, m);
    return unknown(E, `only ${positives}/5 signals so far`, m);
  }
}

const round = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d;
