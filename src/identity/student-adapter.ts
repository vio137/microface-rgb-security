import type { StudentOutputs } from './student';

/**
 * Adapters from the distilled student's raw outputs to the shapes the existing engines consume.
 * Used when the student replaces MediaPipe landmarks (after the detection head is validated);
 * until then only `emb` is consumed (via StudentModel.embed).
 *
 * Mappings are geometric, not learned, and documented as such:
 * - EAR (eye aspect ratio) is high when open: blink score = 1 - clamp01(ear / 0.35), matching
 *   the range of MediaPipe's eyeBlink blendshapes (0 = open, 1 = closed). 0.35 is the typical
 *   open-eye EAR for the MediaPipe topology.
 * - gaze x/y map onto eyeLook directions: positive x = looking right.
 * - mouthOpen maps to jawOpen; smile maps to mouthSmileLeft/Right equally.
 */

const clamp01 = (v: number): number => Math.min(1, Math.max(0, v));

/** Student 478x3 landmarks -> app's xy-pair Float32Array (z dropped). */
export function studentLmToXy(lm: Float32Array): Float32Array {
  if (lm.length !== 478 * 3) throw new Error(`expected 478x3 landmarks, got ${lm.length}`);
  const out = new Float32Array(478 * 2);
  for (let i = 0; i < 478; i++) { out[i * 2] = lm[i * 3]; out[i * 2 + 1] = lm[i * 3 + 1]; }
  return out;
}

/** Student attr vector -> the blendshape keys the engines read. */
export function studentAttrToBlend(attr: Float32Array): Record<string, number> {
  if (attr.length !== 6) throw new Error(`expected 6 attr values, got ${attr.length}`);
  const [earL, earR, gx, gy, mo, sm] = attr;
  const right = clamp01(gx * 4), left = clamp01(-gx * 4), down = clamp01(gy * 4), up = clamp01(-gy * 4);
  return {
    eyeBlinkLeft: clamp01(1 - earL / 0.35),
    eyeBlinkRight: clamp01(1 - earR / 0.35),
    eyeLookInLeft: left, eyeLookOutLeft: right,   // left eye: in = toward nose = right side of image
    eyeLookInRight: right, eyeLookOutRight: left,
    eyeLookUpLeft: up, eyeLookUpRight: up,
    eyeLookDownLeft: down, eyeLookDownRight: down,
    jawOpen: clamp01(mo * 4),
    mouthSmileLeft: clamp01(sm), mouthSmileRight: clamp01(sm),
  };
}

/** Everything a frame needs from one student pass, in engine shapes. */
export function studentToFrameSignals(o: StudentOutputs): { lm: Float32Array; blend: Record<string, number>; padReal: number; quality: number } {
  return { lm: studentLmToXy(o.lm), blend: studentAttrToBlend(o.attr), padReal: o.pad[1], quality: o.qual };
}
