type Ort = typeof import('onnxruntime-web/wasm');
type Session = import('onnxruntime-web/wasm').InferenceSession;

export interface StudentOutputs {
  /** 128-d L2-normalized identity embedding (SFace-distilled). */
  emb: Float32Array;
  /** 478x3 landmarks in normalized image coords (MediaPipe-distilled). */
  lm: Float32Array;
  /** anti-spoof softmax probs [fakeA, real, fakeB] (MiniFASNet-distilled, synthetic spoofs). */
  pad: Float32Array;
  /** face quality in [0,1] (sigmoid). */
  qual: number;
  /** detection: [objectness logit, cx, cy, w, h] (bbox via sigmoid, normalized). */
  det: Float32Array;
  /** attributes: [earL, earR, gazeX, gazeY, mouthOpen, smile]. */
  attr: Float32Array;
  /** occlusion probs [eyes, nose, mouth, other] (sigmoid). */
  occ: Float32Array;
  /** 28x28 relative depth map (Depth-Anything-V2-Small-distilled). */
  depth: Float32Array;
}

/**
 * MicroFace six-head distilled student (student3_int8.onnx), run with onnxruntime-web (WASM).
 * Input: 112x112 RGB face crop, normalized to [-1,1] (matching the training recipe).
 * Output order is fixed by distill/train_v2.ipynb: [emb, lm, pad, qual, det, attr, occ, depth].
 *
 * Flag-gated: constructed only when the student model is enabled; SFace + MediaPipe remain
 * the default engines until the student passes the LFW bar in docs/MODEL_CARD.md.
 */
export class StudentModel {
  readonly id = 'microface/student3-int8';
  readonly version = '1';
  readonly dim = 128;
  initMs = 0;
  private sess: Session | null = null;
  private ort: Ort | null = null;
  private inName = '';
  get ready(): boolean { return this.sess !== null; }

  ep: 'webgpu' | 'wasm' = 'wasm';

  async init(base: string, file = 'models/student3_int8.onnx'): Promise<void> {
    if (this.sess) return;
    const t0 = performance.now();
    const ort = await import('onnxruntime-web/wasm');
    ort.env.wasm.wasmPaths = `${base}ort/`;
    ort.env.wasm.numThreads = 1; // GitHub Pages cannot set COOP/COEP, so no SharedArrayBuffer threads; SIMD is on by default
    ort.env.wasm.proxy = false;
    const url = `${base}${file}`;
    try {
      if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
        this.sess = await ort.InferenceSession.create(url, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
        this.ep = 'webgpu';
      } else {
        throw new Error('no webgpu');
      }
    } catch {
      this.sess = await ort.InferenceSession.create(url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      this.ep = 'wasm';
    }
    this.ort = ort;
    this.inName = this.sess.inputNames[0];
    this.initMs = performance.now() - t0;
  }

  /** Test hook: inject a fake session. */
  attach(sess: Session, ort: Ort, inName: string): void {
    this.sess = sess; this.ort = ort; this.inName = inName;
  }

  /** IdentityModel-compatible adapter: embed via the 128-d head. */
  async embed(face: ImageData): Promise<Float32Array> {
    return (await this.run(face)).emb;
  }

  async run(face: ImageData): Promise<StudentOutputs> {
    if (!this.sess || !this.ort) throw new Error('student model not loaded');
    if (face.width !== 112 || face.height !== 112) throw new Error('expected a 112x112 face crop');
    const n = 112 * 112, x = new Float32Array(3 * n), d = face.data;
    for (let i = 0; i < n; i++) {
      x[i] = d[i * 4] / 127.5 - 1;
      x[n + i] = d[i * 4 + 1] / 127.5 - 1;
      x[2 * n + i] = d[i * 4 + 2] / 127.5 - 1;
    }
    const out = await this.sess.run({ [this.inName]: new this.ort.Tensor('float32', x, [1, 3, 112, 112]) });
    const names = this.sess.outputNames;
    const get = (i: number): Float32Array => Float32Array.from(out[names[i]].data as Float32Array);
    return parseOutputs(names.map((_, i) => get(i)));
  }

  dispose(): void { void this.sess?.release(); this.sess = null; }
}

/** Parse raw outputs in the fixed notebook order [emb, lm, pad, qual, det, attr, occ, depth]. */
export function parseOutputs(raw: Float32Array[]): StudentOutputs {
  if (raw.length !== 8) throw new Error(`expected 8 outputs, got ${raw.length}`);
  const emb = l2(raw[0]);
  const lm = raw[1];
  const pad = softmax(raw[2]);
  const qual = sigmoid(raw[3][0]);
  const det = raw[4];
  const attr = raw[5];
  const occ = raw[6].map(sigmoid) as Float32Array;
  const depth = raw[7];
  return { emb, lm, pad, qual, det, attr, occ, depth };
}

export function l2(v: Float32Array): Float32Array {
  let s = 0; for (const a of v) s += a * a;
  const k = s > 0 ? 1 / Math.sqrt(s) : 0;
  return v.map((a) => a * k) as Float32Array;
}

function sigmoid(a: number): number { return 1 / (1 + Math.exp(-a)); }

function softmax(v: Float32Array): Float32Array {
  let mx = -Infinity; for (const a of v) mx = Math.max(mx, a);
  let s = 0; const e = v.map((a) => { const t = Math.exp(a - mx); s += t; return t; }) as Float32Array;
  return e.map((a) => a / s) as Float32Array;
}
