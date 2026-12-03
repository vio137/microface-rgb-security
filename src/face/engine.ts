import type { Evidence, FrameSample } from '../core/types';
import { evidence, unknown } from '../core/types';
import { median } from '../core/util';
import { LM, NUM_POINTS, faceBox, faceWidth } from './landmarks';

/** Anatomical plausibility of the landmark layout: a coarse occlusion / mis-tracking check. */
export function geometryPlausible(lm: Float32Array): boolean {
  const g = (i: number) => [lm[i * 2], lm[i * 2 + 1]];
  const eyeY = (g(LM.eyeOuterA)[1] + g(LM.eyeOuterB)[1]) / 2;
  const noseY = g(LM.noseTip)[1], mouthY = (g(LM.lipTop)[1] + g(LM.lipBot)[1]) / 2, chinY = g(LM.chin)[1];
  return eyeY < noseY && noseY < mouthY && mouthY < chinY && faceWidth(lm) > 0.02;
}

export interface FaceQuality {
  faces: number; sizeFrac: number; centered: boolean; edgeClipped: boolean;
  lighting: 'dark' | 'ok' | 'bright' | 'unknown'; plausible: boolean; sharp: number;
}

export function frameQuality(f: FrameSample): FaceQuality | null {
  if (!f.lm || f.faces < 1) return null;
  const b = f.box ?? faceBox(f.lm);
  let clipped = false;
  for (let i = 0; i < NUM_POINTS; i++) {
    const x = f.lm[i * 2], y = f.lm[i * 2 + 1];
    if (x < 0.01 || x > 0.99 || y < 0.01 || y > 0.99) { clipped = true; break; }
  }
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  const L = f.features?.meanLum;
  return {
    faces: f.faces,
    sizeFrac: b.w,
    centered: Math.abs(cx - 0.5) < 0.2 && Math.abs(cy - 0.5) < 0.2,
    edgeClipped: clipped,
    lighting: L === undefined ? 'unknown' : L < 45 ? 'dark' : L > 215 ? 'bright' : 'ok',
    plausible: geometryPlausible(f.lm),
    sharp: f.features?.sharp ?? 0
  };
}

/** Face detection, single-face rule, size, position, lighting and occlusion/plausibility over recent frames. */
export class FaceEngine {
  evaluate(frames: FrameSample[]): Evidence {
    const E = 'FaceEngine';
    const recent = frames.slice(-15);
    if (!recent.length) return unknown(E, 'no frames yet');
    const withFace = recent.filter((f) => f.faces >= 1);
    const multi = recent.filter((f) => f.faces > 1).length;
    const m = { frames: recent.length, withFace: withFace.length, multiFaceFrames: multi } as Record<string, number | string | boolean | null>;
    if (multi >= 2) return evidence(E, 'FAIL', 'more than one face in view', 0, m);
    if (withFace.length < recent.length * 0.6) return unknown(E, 'no stable face in view', m);
    const qs = withFace.map(frameQuality).filter((q): q is FaceQuality => q !== null);
    const size = median(qs.map((q) => q.sizeFrac));
    m.faceWidthFrac = Math.round(size * 100) / 100;
    m.lighting = qs[qs.length - 1].lighting;
    if (size < 0.18) return unknown(E, 'face too small: move closer', m);
    if (size > 0.8) return unknown(E, 'face too large: move back', m);
    if (qs.some((q) => q.edgeClipped)) return unknown(E, 'face touches the frame edge (possible occlusion/crop)', m);
    if (qs.filter((q) => !q.plausible).length > qs.length * 0.3) return unknown(E, 'landmark layout implausible (occlusion or tracking loss)', m);
    if (m.lighting === 'dark') return unknown(E, 'too dark', m);
    if (m.lighting === 'bright') return unknown(E, 'overexposed', m);
    if (!qs[qs.length - 1].centered) return unknown(E, 'center your face in the outline', m);
    return evidence(E, 'PASS', 'single face, good size, position and lighting', 1, m);
  }
}
