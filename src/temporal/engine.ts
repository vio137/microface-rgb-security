import type { Evidence, FrameSample } from '../core/types';
import { evidence, unknown } from '../core/types';
import { std } from '../core/util';

export interface CaptureInfo {
  label: string | null;
  readyState: string | null;
  muted: boolean | null;
  width: number | null;
  height: number | null;
}

const VIRTUAL_CAM = /virtual|obs[ -]|obs$|manycam|snap camera|droidcam|xsplit|vcam|splitcam|camo|epoccam|iriun|ndi|mmhmm|youcam|webcamoid/i;

/** Capture integrity from what the browser reports. Trivially bypassable by a compromised page or OS. */
export function captureIntegrity(c: CaptureInfo): Evidence {
  const m = { label: c.label, readyState: c.readyState, muted: c.muted, width: c.width, height: c.height };
  if (c.readyState && c.readyState !== 'live') return evidence('CaptureIntegrity', 'FAIL', 'camera track is not live', 0, m);
  if (c.muted) return evidence('CaptureIntegrity', 'FAIL', 'camera track is muted', 0, m);
  if (!c.label) return unknown('CaptureIntegrity', 'camera label not available; cannot check for virtual cameras', m);
  if (VIRTUAL_CAM.test(c.label)) return evidence('CaptureIntegrity', 'FAIL', 'camera name matches a known virtual-camera pattern', 0, m);
  return evidence('CaptureIntegrity', 'PASS', 'real-looking camera name, track live (not tamper-proof)', 0.6, m, true);
}

/** Squared distance between two equal-length vectors, normalised per element. */
const vdist = (a: number[], b: number[]): number => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s / a.length;
};

/** Replay / freshness checks over a window of frames. */
export class TemporalEngine {
  evaluate(frames: FrameSample[]): Evidence {
    const E = 'TemporalEngine';
    if (frames.length < 12) return unknown(E, 'not enough frames', { frames: frames.length });
    const m: Record<string, number | string | boolean | null> = { frames: frames.length };

    // 1. timestamps monotonic, gaps, media-time agreement
    let nonMono = 0, maxGap = 0;
    for (let i = 1; i < frames.length; i++) {
      const dt = frames[i].t - frames[i - 1].t;
      if (dt <= 0) nonMono++;
      maxGap = Math.max(maxGap, dt);
    }
    m.nonMonotonic = nonMono; m.maxGapMs = Math.round(maxGap);
    if (nonMono > 0) return evidence(E, 'FAIL', 'timestamps are not monotonic', 0, m);
    const mt = frames.filter((f) => f.mediaTime !== null);
    if (mt.length > 8) {
      const wall = (mt[mt.length - 1].t - mt[0].t) / 1000;
      const media = (mt[mt.length - 1].mediaTime as number) - (mt[0].mediaTime as number);
      if (wall > 1) {
        const rate = media / wall;
        m.mediaRate = Math.round(rate * 100) / 100;
        if (rate < 0.7 || rate > 1.4) return evidence(E, 'FAIL', 'media clock drifts from wall clock (possible injected/replayed stream)', 0.1, m);
      }
    }
    const stale = frames.filter((f) => f.ageMs !== null && f.ageMs > 500).length;
    m.staleFrames = stale;
    if (stale > frames.length * 0.2) return evidence(E, 'FAIL', 'many frames are stale (older than 500 ms at processing time)', 0.1, m);

    // 2. duplicate frames
    let dup = 0, n = 0;
    for (let i = 1; i < frames.length; i++) {
      const a = frames[i].features?.hash, b = frames[i - 1].features?.hash;
      if (a === undefined || b === undefined) continue;
      n++; if (a === b) dup++;
    }
    const dupRatio = n ? dup / n : 0;
    m.duplicateRatio = Math.round(dupRatio * 1000) / 1000;
    if (n > 8 && dupRatio > 0.3) return evidence(E, 'FAIL', 'many exactly duplicated frames (frozen or replayed video)', 0.1, m);

    // 3. repeated landmark trajectory (looped video): compare non-overlapping windows
    const series: number[][] = [];
    for (const f of frames) {
      if (!f.lm || f.faces !== 1) continue;
      series.push([f.lm[2], f.lm[3], (f.blend.eyeBlinkLeft ?? 0), (f.blend.jawOpen ?? 0), (f.blend.mouthSmileLeft ?? 0)]);
    }
    const W = 10;
    let loop = false, comparable = 0;
    if (series.length >= W * 3) {
      const wins: number[][] = [];
      for (let i = 0; i + W <= series.length; i += W) wins.push(series.slice(i, i + W).flat());
      for (let i = 0; i < wins.length && !loop; i++) {
        for (let j = i + 1; j < wins.length; j++) {
          const mv = std(wins[i]) + std(wins[j]);
          if (mv < 0.01) continue; // static: not informative
          comparable++;
          if (vdist(wins[i], wins[j]) < 1e-9) { loop = true; break; }
        }
      }
    }
    m.loopDetected = loop; m.comparableWindows = comparable;
    if (loop) return evidence(E, 'FAIL', 'a landmark trajectory repeated exactly (looped replay)', 0, m);
    if (maxGap > 1500) return unknown(E, 'capture stalled for more than 1.5 s', m);
    return evidence(E, 'PASS', 'timestamps fresh and monotonic, no duplicate or looped frames', 0.8, m);
  }
}
