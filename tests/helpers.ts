import type { FrameFeatures, FrameSample } from '../src/core/types';
import { LM_COUNT } from '../src/face/landmarks';

function rng(seed: number) {
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// Canonical 3D layout (x right, y down, z toward camera; units of face width)
const KEY: Record<number, [number, number, number]> = {
  234: [-0.5, 0.05, 0], 454: [0.5, 0.05, 0], 1: [0, 0.12, 0.35], 168: [0, -0.05, 0.15],
  33: [-0.3, -0.1, 0.1], 133: [-0.1, -0.08, 0.15], 159: [-0.2, -0.13, 0.15], 145: [-0.2, -0.07, 0.15],
  263: [0.3, -0.1, 0.1], 362: [0.1, -0.08, 0.15], 386: [0.2, -0.13, 0.15], 374: [0.2, -0.07, 0.15],
  61: [-0.18, 0.4, 0.15], 291: [0.18, 0.4, 0.15], 13: [0, 0.37, 0.2], 14: [0, 0.43, 0.2],
  152: [0, 0.7, 0.1], 10: [0, -0.5, 0.1], 105: [-0.2, -0.2, 0.15], 334: [0.2, -0.2, 0.15]
};

const base: [number, number, number][] = (() => {
  const r = rng(42);
  const pts: [number, number, number][] = [];
  for (let i = 0; i < LM_COUNT; i++) {
    if (KEY[i]) { pts.push(KEY[i]); continue; }
    const u = r() * 2 - 1, th = r() * Math.PI * 2, s = Math.sqrt(1 - u * u);
    pts.push([0.45 * s * Math.cos(th), 0.55 * u * 0.9 + 0.1, 0.3 * s * Math.sin(th) + 0.1]);
  }
  return pts;
})();

export interface FaceOpts {
  yaw?: number; pitch?: number; roll?: number; // degrees
  blink?: number; smile?: number; brow?: number;
  /** flatten the head into a plane before rotating (a photograph) */
  planar?: boolean; noise?: number; seed?: number; scale?: number; cx?: number; cy?: number;
}

export function landmarks(o: FaceOpts = {}): Float32Array {
  const th = ((o.yaw ?? 0) * Math.PI) / 180, ph = ((o.pitch ?? 0) * Math.PI) / 180, ro = ((o.roll ?? 0) * Math.PI) / 180;
  const sc = o.scale ?? 0.4, cx = o.cx ?? 0.5, cy = o.cy ?? 0.5;
  const r = rng(o.seed ?? 7);
  const out = new Float32Array(LM_COUNT * 2);
  base.forEach(([x0, y0, z0], i) => {
    let x = x0, y = y0, z = o.planar ? 0 : z0;
    if (o.blink && (i === 159 || i === 386)) y += 0.05 * o.blink; // lower the upper lid
    if (o.planar) { /* photo rotates as a plane */ }
    let x1 = x * Math.cos(th) + z * Math.sin(th); let z1 = -x * Math.sin(th) + z * Math.cos(th);
    let y1 = y * Math.cos(ph) - z1 * Math.sin(ph); z1 = y * Math.sin(ph) + z1 * Math.cos(ph);
    const xr = x1 * Math.cos(ro) - y1 * Math.sin(ro), yr = x1 * Math.sin(ro) + y1 * Math.cos(ro);
    x = xr; y = yr;
    const n = o.noise ?? 0;
    out[i * 2] = cx + x * sc + (r() - 0.5) * n;
    out[i * 2 + 1] = cy + y * sc + (r() - 0.5) * n;
  });
  return out;
}

export const features = (over: Partial<FrameFeatures> = {}): FrameFeatures => ({
  hash: Math.floor(Math.random() * 2 ** 32), meanLum: 120, faceMotion: [0, 0], bgMotion: [0, 0], bgResidual: 1, sharp: 60,
  hfRatio: 0.1, moirePeak: 8, specular: 0, ringRatio: 1, lrAsym: 0, regions: [], textureValid: true, ...over
});

export function frame(t: number, o: FaceOpts = {}, extra: Partial<FrameSample> = {}): FrameSample {
  const lm = landmarks(o);
  const blend: Record<string, number> = {
    eyeBlinkLeft: o.blink ?? 0.05, eyeBlinkRight: o.blink ?? 0.05, mouthSmileLeft: o.smile ?? 0.02, mouthSmileRight: o.smile ?? 0.02, browInnerUp: o.brow ?? 0.05
  };
  return { t, mediaTime: t / 1000, ageMs: 30, faces: 1, lm, blend, box: null, features: features(), ...extra };
}

/** A natural-looking 6 s clip at 10 fps: head sway, a blink, small expression changes, landmark micro-noise. */
export function naturalClip(seconds = 6, fps = 10, seed = 3): FrameSample[] {
  const r = rng(seed);
  const out: FrameSample[] = [];
  for (let i = 0; i < seconds * fps; i++) {
    const t = (i * 1000) / fps;
    const s = i / fps;
    const blinking = Math.abs(s - 2.4) < 0.15;
    const o: FaceOpts = {
      yaw: 14 * Math.sin(s * 1.3), pitch: 6 * Math.sin(s * 0.9 + 1), roll: 4 * Math.sin(s * 0.7),
      blink: blinking ? 0.9 : 0.05 + r() * 0.02, smile: 0.1 + 0.15 * Math.sin(s * 1.1) ** 2, brow: 0.1 + 0.2 * Math.sin(s * 0.8) ** 2,
      noise: 0.002, seed: i + 100
    };
    const f = frame(t, o);
    f.blend.jawOpen = 0.1 + 0.1 * Math.sin(s * 2) ** 2;
    f.blend.eyeLookInLeft = 0.1 + 0.1 * Math.sin(s * 2.2); f.blend.eyeLookOutRight = 0.1 + 0.1 * Math.sin(s * 2.2);
    out.push(f);
  }
  return out;
}
