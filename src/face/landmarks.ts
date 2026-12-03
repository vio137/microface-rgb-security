import { clamp, dist } from '../core/util';
import type { Box } from '../core/types';

/** MediaPipe Face Mesh (478-point) indices used by MicroFace. Coordinates are unmirrored camera space. */
export const LM = {
  noseTip: 1, noseBridge: 168, forehead: 10, chin: 152,
  cheekImgLeft: 234, cheekImgRight: 454,
  eyeOuterA: 33, eyeInnerA: 133, eyeTopA: 159, eyeBotA: 145,
  eyeOuterB: 263, eyeInnerB: 362, eyeTopB: 386, eyeBotB: 374,
  mouthL: 61, mouthR: 291, lipTop: 13, lipBot: 14,
  browA: 105, browB: 334
} as const;

export const LM_COUNT = 478;
export const NUM_POINTS = 468;

const x = (lm: Float32Array, i: number) => lm[i * 2];
const y = (lm: Float32Array, i: number) => lm[i * 2 + 1];

export function faceBox(lm: Float32Array): Box {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (let i = 0; i < NUM_POINTS; i++) {
    const px = lm[i * 2], py = lm[i * 2 + 1];
    if (px < x0) x0 = px; if (px > x1) x1 = px;
    if (py < y0) y0 = py; if (py > y1) y1 = py;
  }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/** Normalised yaw index: positive when the subject turns toward their own left (nose moves to image right). */
export function yawIndex(lm: Float32Array): number {
  const l = x(lm, LM.cheekImgLeft), r = x(lm, LM.cheekImgRight);
  const w = r - l;
  if (w < 1e-6) return 0;
  return (x(lm, LM.noseTip) - (l + r) / 2) / w;
}

/** Pitch index: nose position between the eye line and the chin. Falls when looking up, rises when looking down. */
export function pitchIndex(lm: Float32Array): number {
  const eyeY = (y(lm, LM.eyeOuterA) + y(lm, LM.eyeOuterB)) / 2;
  const h = y(lm, LM.chin) - eyeY;
  if (h < 1e-6) return 0;
  return (y(lm, LM.noseTip) - eyeY) / h;
}

/** Roll in degrees from the outer eye corners. Sign-free use: compare |delta|. */
export function rollDeg(lm: Float32Array, aspect = 1): number {
  const dx = (x(lm, LM.eyeOuterB) - x(lm, LM.eyeOuterA)) * aspect;
  const dy = (y(lm, LM.eyeOuterB) - y(lm, LM.eyeOuterA));
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

/** Geometric eye aspect ratio (average of both eyes). ~0.25-0.35 open, <0.15 closed. */
export function eyeAspectRatio(lm: Float32Array): number {
  const ea = dist(x(lm, LM.eyeTopA), y(lm, LM.eyeTopA), x(lm, LM.eyeBotA), y(lm, LM.eyeBotA)) /
    Math.max(1e-6, dist(x(lm, LM.eyeOuterA), y(lm, LM.eyeOuterA), x(lm, LM.eyeInnerA), y(lm, LM.eyeInnerA)));
  const eb = dist(x(lm, LM.eyeTopB), y(lm, LM.eyeTopB), x(lm, LM.eyeBotB), y(lm, LM.eyeBotB)) /
    Math.max(1e-6, dist(x(lm, LM.eyeOuterB), y(lm, LM.eyeOuterB), x(lm, LM.eyeInnerB), y(lm, LM.eyeInnerB)));
  return (ea + eb) / 2;
}

export const faceWidth = (lm: Float32Array): number => Math.abs(x(lm, LM.cheekImgRight) - x(lm, LM.cheekImgLeft));

/** Eye openness 0 (closed) .. 1 (open) from blendshapes when available, else geometric EAR. */
export function blinkLevel(blend: Record<string, number>, lm: Float32Array | null): number {
  const a = blend.eyeBlinkLeft, b = blend.eyeBlinkRight;
  if (a !== undefined && b !== undefined) return (a + b) / 2;
  if (!lm) return 0;
  return clamp(1 - eyeAspectRatio(lm) / 0.3, 0, 1);
}
export const smileLevel = (b: Record<string, number>): number => ((b.mouthSmileLeft ?? 0) + (b.mouthSmileRight ?? 0)) / 2;
export const browLevel = (b: Record<string, number>): number =>
  Math.max(b.browInnerUp ?? 0, ((b.browOuterUpLeft ?? 0) + (b.browOuterUpRight ?? 0)) / 2);

/**
 * Fit an affine transform (6 params) mapping landmark set `a` to `b` by least squares and return the
 * RMS residual normalised by face width. A flat photo moving or rotating in front of the camera is
 * (to first order) an affine/projective image transform and leaves a small residual; a real 3D head
 * that turns leaves a larger, structured residual (nose and cheeks move differently).
 */
export function affineResidual(a: Float32Array, b: Float32Array, step = 3): number {
  const n = Math.floor(NUM_POINTS / step);
  // Normal equations for x' = p0*x + p1*y + p2, y' = q0*x + q1*y + q2
  let sxx = 0, sxy = 0, sx = 0, syy = 0, sy = 0, s1 = 0;
  let bx0 = 0, bx1 = 0, bx2 = 0, by0 = 0, by1 = 0, by2 = 0;
  for (let k = 0; k < n; k++) {
    const i = k * step;
    const px = a[i * 2], py = a[i * 2 + 1], tx = b[i * 2], ty = b[i * 2 + 1];
    sxx += px * px; sxy += px * py; sx += px; syy += py * py; sy += py; s1 += 1;
    bx0 += px * tx; bx1 += py * tx; bx2 += tx;
    by0 += px * ty; by1 += py * ty; by2 += ty;
  }
  const M = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, s1]];
  const px = solve3(M, [bx0, bx1, bx2]);
  const py = solve3(M, [by0, by1, by2]);
  if (!px || !py) return NaN;
  let err = 0;
  for (let k = 0; k < n; k++) {
    const i = k * step;
    const ox = a[i * 2], oy = a[i * 2 + 1];
    const ex = px[0] * ox + px[1] * oy + px[2] - b[i * 2];
    const ey = py[0] * ox + py[1] * oy + py[2] - b[i * 2 + 1];
    err += ex * ex + ey * ey;
  }
  const fw = Math.max(1e-6, faceWidth(b));
  return Math.sqrt(err / n) / fw;
}

function solve3(M: number[][], v: number[]): number[] | null {
  const A = M.map((r, i) => [...r, v[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) return null;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 4; k++) A[r][k] -= f * A[c][k];
    }
  }
  return [A[0][3] / A[0][0], A[1][3] / A[1][1], A[2][3] / A[2][2]];
}

/** Regions (normalised coords) used for rPPG and SceneLock, derived from landmarks. */
export type RegionName = 'forehead' | 'leftCheek' | 'rightCheek' | 'nose' | 'eyes' | 'mouth';
export const REGION_NAMES: RegionName[] = ['forehead', 'leftCheek', 'rightCheek', 'nose', 'eyes', 'mouth'];

export function regionBoxes(lm: Float32Array): Record<RegionName, Box> {
  const fw = faceWidth(lm);
  const cx = (i: number) => x(lm, i), cy = (i: number) => y(lm, i);
  const mk = (px: number, py: number, w: number, h: number): Box => ({ x: px - w / 2, y: py - h / 2, w, h });
  const eyeMidX = (cx(LM.eyeOuterA) + cx(LM.eyeOuterB)) / 2;
  const eyeMidY = (cy(LM.eyeOuterA) + cy(LM.eyeOuterB)) / 2;
  const browY = (cy(LM.browA) + cy(LM.browB)) / 2;
  const foreY = (cy(LM.forehead) + browY) / 2;
  return {
    forehead: mk(eyeMidX, foreY, fw * 0.4, Math.max(0.02, (browY - cy(LM.forehead)) * 0.6)),
    leftCheek: mk(cx(LM.cheekImgRight) - fw * 0.22, (cy(LM.noseTip) + cy(LM.mouthR)) / 2, fw * 0.2, fw * 0.16),
    rightCheek: mk(cx(LM.cheekImgLeft) + fw * 0.22, (cy(LM.noseTip) + cy(LM.mouthL)) / 2, fw * 0.2, fw * 0.16),
    nose: mk(cx(LM.noseTip), (cy(LM.noseBridge) + cy(LM.noseTip)) / 2, fw * 0.12, fw * 0.14),
    eyes: mk(eyeMidX, eyeMidY, fw * 0.6, fw * 0.1),
    mouth: mk((cx(LM.mouthL) + cx(LM.mouthR)) / 2, (cy(LM.lipTop) + cy(LM.lipBot)) / 2, fw * 0.3, fw * 0.1)
  };
}
