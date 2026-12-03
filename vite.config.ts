import { defineConfig } from 'vite';

// base './' keeps asset paths valid under GitHub Pages sub-paths (/microface-rgb-security/).
export default defineConfig({
  base: './',
  build: { target: 'es2022', sourcemap: false, chunkSizeWarningLimit: 400 },
  worker: { format: 'es' },
  test: { environment: 'node', include: ['tests/**/*.test.ts'] }
} as never);
