import type { Evidence, FrameSample } from '../core/types';
import { evidence, unavailable, unknown } from '../core/types';
import { median } from '../core/util';
import { affineResidual, pitchIndex, yawIndex } from '../face/landmarks';

export interface PadParams { planarMax: number; solidMin: number; moireFail: number; specularFlag: number; minPoseDelta: number; minTexture: number }
export const PAD_DEFAULTS: PadParams = { planarMax: 0.006, solidMin: 0.010, moireFail: 80, specularFlag: 0.04, minPoseDelta: 0.05, minTexture: 12 };

/**
 * Median affine residual of landmarks against the neutral frame, over frames where the head pose changed.
 * A flat printed or displayed face stays (nearly) affine-consistent; a real head does not.
 */
export function planarity(frames: FrameSample[], minPoseDelta: number): { residual: number | null; used: number } {
  const f = frames.filter((x) => x.lm && x.faces === 1);
  if (f.length < 8) return { residual: null, used: 0 };
  const yaws = f.map((x) => yawIndex(x.lm!)).sort((a, b) => a - b);
  const pits = f.map((x) => pitchIndex(x.lm!)).sort((a, b) => a - b);
  const ref = f.reduce((best, x) => {
    const d = Math.abs(yawIndex(x.lm!) - yaws[yaws.length >> 1]) + Math.abs(pitchIndex(x.lm!) - pits[pits.length >> 1]);
    return d < best.d ? { d, x } : best;
  }, { d: Infinity, x: f[0] }).x;
  const ry = yawIndex(ref.lm!), rp = pitchIndex(ref.lm!);
  const res: number[] = [];
  for (const x of f) {
    const d = Math.max(Math.abs(yawIndex(x.lm!) - ry), Math.abs(pitchIndex(x.lm!) - rp) * 1.2);
    if (d >= minPoseDelta) {
      const r = affineResidual(ref.lm!, x.lm!);
      if (Number.isFinite(r)) res.push(r);
    }
  }
  return { residual: res.length >= 3 ? median(res) : null, used: res.length };
}

export class PADLiteEngine {
  constructor(private p: PadParams = PAD_DEFAULTS) {}

  /** Photograph + screen-replay + physical-presentation screening from RGB only. Experimental. */
  evaluate(frames: FrameSample[]): Evidence {
    const E = 'PADLiteEngine';
    const tex = frames.filter((f) => f.features?.textureValid);
    if (tex.length < 10 && frames.filter((f) => f.lm).length < 10) return unknown(E, 'not enough frames');
    const moire = median(tex.map((f) => f.features!.moirePeak));
    const hf = median(tex.map((f) => f.features!.hfRatio));
    const spec = median(frames.map((f) => f.features?.specular ?? 0));
    const sharp = median(tex.map((f) => f.features!.sharp));
    const moireFrac = tex.length ? tex.filter((f) => f.features!.moirePeak > this.p.moireFail).length / tex.length : 0;
    const pl = planarity(frames, this.p.minPoseDelta);
    const m = {
      textureFrames: tex.length, moirePeakMedian: round(moire, 1), moireFrameFrac: round(moireFrac, 2), hfRatio: round(hf, 3),
      specularFrac: round(spec, 4), sharp: round(sharp, 1), planarResidual: pl.residual === null ? null : round(pl.residual, 4), poseFrames: pl.used,
      neckMotion: 'not implemented', rollingShutter: 'not implemented'
    };
    if (tex.length >= 10 && moireFrac > 0.5) return evidence(E, 'FAIL', 'strong periodic spectral peaks (display pixel grid or moire)', 0.1, m, true);
    if (pl.residual !== null && pl.residual < this.p.planarMax) return evidence(E, 'FAIL', 'facial landmarks move like a flat image (photo or screen)', 0.15, m, true);
    const planarPass = pl.residual !== null && pl.residual > this.p.solidMin;
    if (planarPass && tex.length >= 10) {
      const flagged = spec > this.p.specularFlag;
      return flagged
        ? unknown(E, 'looks 3D but strong glare detected (possible glossy display)', m)
        : evidence(E, 'PASS', 'landmark deformation consistent with a 3D head; no screen texture detected', 0.65, m, true);
    }
    if (pl.residual === null) return unknown(E, 'needs head movement to assess flatness (turn your head)', m);
    return unknown(E, 'flatness inconclusive', m);
  }
}

export const padNotImplemented = (what: string): Evidence => unavailable('PADLiteEngine', `${what} is not implemented`);
const round = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d;
