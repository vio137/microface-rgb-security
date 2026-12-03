import type { IdentityModel } from './engine';

type Ort = typeof import('onnxruntime-web/wasm');

/**
 * OpenCV Zoo SFace (int8 ONNX, 128-d embeddings) run with onnxruntime-web (WASM, single thread).
 * Input: aligned 112x112 RGB, raw 0..255, NCHW (same as OpenCV's FaceRecognizerSF).
 */
export class SFaceModel implements IdentityModel {
  readonly id = 'opencv-zoo/sface-2021dec-int8';
  readonly version = '1';
  readonly dim = 128;
  initMs = 0;
  private sess: import('onnxruntime-web/wasm').InferenceSession | null = null;
  private ort: Ort | null = null;
  private inName = '';
  get ready(): boolean { return this.sess !== null; }

  async init(base: string): Promise<void> {
    if (this.sess) return;
    const t0 = performance.now();
    const ort = await import('onnxruntime-web/wasm');
    ort.env.wasm.wasmPaths = `${base}ort/`;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    this.sess = await ort.InferenceSession.create(`${base}models/face_recognition_sface_2021dec_int8.onnx`, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    this.ort = ort;
    this.inName = this.sess.inputNames[0];
    this.initMs = performance.now() - t0;
  }

  async embed(face: ImageData): Promise<Float32Array> {
    if (!this.sess || !this.ort) throw new Error('recognition model not loaded');
    if (face.width !== 112 || face.height !== 112) throw new Error('expected a 112x112 aligned face');
    const n = 112 * 112, x = new Float32Array(3 * n), d = face.data;
    for (let i = 0; i < n; i++) { x[i] = d[i * 4]; x[n + i] = d[i * 4 + 1]; x[2 * n + i] = d[i * 4 + 2]; }
    const out = await this.sess.run({ [this.inName]: new this.ort.Tensor('float32', x, [1, 3, 112, 112]) });
    const v = Float32Array.from(out[this.sess.outputNames[0]].data as Float32Array);
    return l2(v);
  }

  dispose(): void { void this.sess?.release(); this.sess = null; }
}

export function l2(v: Float32Array): Float32Array {
  let s = 0; for (const a of v) s += a * a;
  const k = s > 0 ? 1 / Math.sqrt(s) : 0;
  return v.map((a) => a * k) as Float32Array;
}
