import { globalShift, hashGray, laplacianVar, spectrumStats, toGray } from './dsp';
import type { FrameFeatures } from './types';

export const FULL_W = 80, FULL_H = 60, CROP = 128;

export interface AnalysisInput {
  full: Uint8ClampedArray; // FULL_W x FULL_H RGBA of the whole frame
  crop: Uint8ClampedArray; // CROP x CROP RGBA of the face crop (face box expanded)
  box: { x: number; y: number; w: number; h: number } | null; // normalised face box in the full frame
  /** 6 region boxes (x,y,w,h) normalised to the crop. */
  regions: number[][] | null;
}

/** Stateful per-session analyser. State holds the previous frame for motion estimation. */
export class FrameAnalyzer {
  private prev: Uint8Array | null = null;
  private gFull = new Uint8Array(FULL_W * FULL_H);
  private gCrop = new Uint8Array(CROP * CROP);
  private gFFT = new Uint8Array(64 * 64);

  reset(): void { this.prev = null; }

  analyze(inp: AnalysisInput): FrameFeatures {
    const g = toGray(inp.full, this.gFull);
    const hash = hashGray(g);
    let meanLum = 0;
    for (let i = 0; i < g.length; i++) meanLum += g[i];
    meanLum /= g.length;

    let faceMotion: [number, number] = [0, 0], bgMotion: [number, number] = [0, 0], bgResidual = 0;
    if (this.prev && inp.box) {
      const b = inp.box;
      const fx0 = (b.x - b.w * 0.05) * FULL_W, fx1 = (b.x + b.w * 1.05) * FULL_W;
      const fy0 = (b.y - b.h * 0.05) * FULL_H, fy1 = (b.y + b.h * 1.05) * FULL_H;
      const inFace = (x: number, y: number) => x >= fx0 && x <= fx1 && y >= fy0 && y <= fy1;
      const fs = globalShift(this.prev, g, FULL_W, FULL_H, (x, y) => inFace(x, y), 3, 1);
      const bs = globalShift(this.prev, g, FULL_W, FULL_H, (x, y) => !inFace(x, y) && (x < 0.22 * FULL_W || x > 0.78 * FULL_W || y < 0.2 * FULL_H), 3, 2);
      faceMotion = [fs.dx, fs.dy];
      bgMotion = [bs.dx, bs.dy];
      bgResidual = bs.sad;
    }
    if (!this.prev) this.prev = new Uint8Array(g.length);
    this.prev.set(g);

    const gc = toGray(inp.crop, this.gCrop);
    const sharp = laplacianVar(gc, CROP, CROP, 8, 8, CROP - 8, CROP - 8);
    // ring (outer border band) vs inner sharpness: blend-boundary cue for deepfake screening
    const ringSharp = (laplacianVar(gc, CROP, CROP, 1, 1, CROP - 1, 14) + laplacianVar(gc, CROP, CROP, 1, CROP - 14, CROP - 1, CROP - 1)) / 2;
    const innerSharp = laplacianVar(gc, CROP, CROP, 32, 32, CROP - 32, CROP - 32);
    const ringRatio = innerSharp > 1e-6 ? ringSharp / innerSharp : 0;

    // 64x64 centre patch (native pixels) for spectrum analysis
    const o = (CROP - 64) >> 1;
    for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) this.gFFT[y * 64 + x] = gc[(y + o) * CROP + x + o];
    const textureValid = innerSharp > 2; // very flat/blurred crops give meaningless spectra
    const sp = textureValid ? spectrumStats(this.gFFT, 64) : { hfRatio: 0, moirePeak: 0 };

    let spec = 0, cnt = 0, left = 0, right = 0, nl = 0, nr = 0;
    for (let y = 32; y < CROP - 32; y++) {
      for (let x = 32; x < CROP - 32; x++) {
        const i = (y * CROP + x) * 4;
        if (inp.crop[i] >= 250 && inp.crop[i + 1] >= 250 && inp.crop[i + 2] >= 250) spec++;
        cnt++;
        if (x < CROP / 2) { left += gc[y * CROP + x]; nl++; } else { right += gc[y * CROP + x]; nr++; }
      }
    }
    const lm = left / Math.max(1, nl), rm = right / Math.max(1, nr);
    const lrAsym = (lm - rm) / Math.max(1, (lm + rm) / 2);

    const regions: number[][] = [];
    if (inp.regions) {
      for (const r of inp.regions) {
        const x0 = Math.max(0, Math.floor(r[0] * CROP)), y0 = Math.max(0, Math.floor(r[1] * CROP));
        const x1 = Math.min(CROP, Math.ceil((r[0] + r[2]) * CROP)), y1 = Math.min(CROP, Math.ceil((r[1] + r[3]) * CROP));
        let R = 0, G = 0, B = 0, n = 0;
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
          const i = (y * CROP + x) * 4;
          R += inp.crop[i]; G += inp.crop[i + 1]; B += inp.crop[i + 2]; n++;
        }
        regions.push(n ? [R / n, G / n, B / n] : [NaN, NaN, NaN]);
      }
    }
    return {
      hash, meanLum, faceMotion, bgMotion, bgResidual, sharp,
      hfRatio: sp.hfRatio, moirePeak: sp.moirePeak, specular: spec / Math.max(1, cnt),
      ringRatio, lrAsym, regions, textureValid
    };
  }
}
