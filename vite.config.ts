import { defineConfig } from 'vite';

// base './' keeps asset paths valid under GitHub Pages sub-paths (/microface-rgb-security/).
export default defineConfig({
  base: './',
  build: { target: 'es2022', sourcemap: false, chunkSizeWarningLimit: 400 },
  worker: { format: 'es' },
  // use onnxruntime-web's loader that fetches its wasm from public/ort at runtime (no duplicate copy in assets/)
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', 'module', 'browser', 'development|production'] },
  test: { environment: 'node', include: ['tests/**/*.test.ts'] }
} as never);
