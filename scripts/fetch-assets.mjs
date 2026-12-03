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
