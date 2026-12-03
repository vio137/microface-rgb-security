import type { Box } from '../core/types';
import { faceBox } from './landmarks';

export interface Detection { faces: number; lm: Float32Array | null; blend: Record<string, number>; box: Box | null }

interface LandmarkerLike {
  detectForVideo(v: HTMLVideoElement | HTMLCanvasElement, ts: number): {
    faceLandmarks: { x: number; y: number }[][];
    faceBlendshapes?: { categories: { categoryName: string; score: number }[] }[];
  };
  close(): void;
}

/** MediaPipe Face Landmarker, loaded lazily (code, WASM and ~3.7 MB model are fetched on first use). */
export class LandmarkEngine {
  private lm: LandmarkerLike | null = null;
  initMs = 0;
  delegate = 'CPU';
  get ready(): boolean { return this.lm !== null; }

  async init(base: string, tryGpu: boolean): Promise<void> {
    if (this.lm) return;
    const t0 = performance.now();
    const { FilesetResolver, FaceLandmarker } = await import('@mediapipe/tasks-vision');
    const fileset = await FilesetResolver.forVisionTasks(`${base}mediapipe/wasm`);
    const make = (delegate: 'CPU' | 'GPU') => FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `${base}models/face_landmarker.task`, delegate },
      runningMode: 'VIDEO', numFaces: 2, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: false,
      minFaceDetectionConfidence: 0.5, minTrackingConfidence: 0.5
    });
    try {
      this.lm = (await make(tryGpu ? 'GPU' : 'CPU')) as unknown as LandmarkerLike;
      this.delegate = tryGpu ? 'GPU' : 'CPU';
    } catch (err) {
      if (!tryGpu) throw err;
      this.lm = (await make('CPU')) as unknown as LandmarkerLike; // graceful fallback without GPU
      this.delegate = 'CPU (GPU unavailable)';
    }
    this.initMs = performance.now() - t0;
  }

  detect(video: HTMLVideoElement | HTMLCanvasElement, ts: number): Detection {
    if (!this.lm) throw new Error('landmarker not initialised');
    const r = this.lm.detectForVideo(video, ts);
    const n = r.faceLandmarks.length;
    if (!n) return { faces: 0, lm: null, blend: {}, box: null };
    const pts = r.faceLandmarks[0];
    const lm = new Float32Array(pts.length * 2);
    for (let i = 0; i < pts.length; i++) { lm[i * 2] = pts[i].x; lm[i * 2 + 1] = pts[i].y; }
    const blend: Record<string, number> = {};
    for (const c of r.faceBlendshapes?.[0]?.categories ?? []) blend[c.categoryName] = c.score;
    return { faces: n, lm, blend, box: faceBox(lm) };
  }

  dispose(): void { this.lm?.close(); this.lm = null; }
}
