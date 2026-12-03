// Copies the MediaPipe WASM runtime from node_modules and downloads the face landmark model.
// Neither is committed to git: the model is fetched at build time from Google's public bucket
// (Apache-2.0, https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
import { cpSync, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const MODEL_PATH = 'public/models/face_landmarker.task';

mkdirSync('public/models', { recursive: true });
mkdirSync('public/mediapipe', { recursive: true });
cpSync('node_modules/@mediapipe/tasks-vision/wasm', 'public/mediapipe/wasm', { recursive: true });

if (!existsSync(MODEL_PATH) || statSync(MODEL_PATH).size < 1_000_000) {
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`model download failed: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  writeFileSync(MODEL_PATH, buf);
  console.log('model downloaded', buf.length, 'bytes sha256', createHash('sha256').update(buf).digest('hex'));
} else {
  console.log('model present', statSync(MODEL_PATH).size, 'bytes');
}

// Face recognition: OpenCV Zoo SFace int8 ONNX (Apache-2.0), run by onnxruntime-web (MIT). Not committed.
const SFACE_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec_int8.onnx';
const SFACE_PATH = 'public/models/face_recognition_sface_2021dec_int8.onnx';
if (!existsSync(SFACE_PATH) || statSync(SFACE_PATH).size < 1_000_000) {
  const res = await fetch(SFACE_URL, { redirect: 'follow' });
  if (!res.ok) throw new Error(`sface download failed: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const h = createHash('sha256').update(buf).digest('hex');
  if (h !== '2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a') throw new Error('sface sha256 mismatch: ' + h);
  writeFileSync(SFACE_PATH, buf);
  console.log('sface downloaded', buf.length, 'bytes sha256', createHash('sha256').update(buf).digest('hex'));
} else console.log('sface present', statSync(SFACE_PATH).size, 'bytes');
mkdirSync('public/ort', { recursive: true });
for (const f of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) cpSync(`node_modules/onnxruntime-web/dist/${f}`, `public/ort/${f}`);
