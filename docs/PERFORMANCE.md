# Performance
Measured at build (npm run size): initial app JS about 29 KB gzip. Deferred: Face Landmarker model 3.76 MB; MediaPipe wasm about 9.4 MB raw (about 2.9 MB gzip) per variant, two variants shipped (simd, nosimd), one is loaded. This exceeds the 8 MB preferred deferred budget on raw size.
Inference speed and memory are measured in-app on the Performance page on the user's own device. Numbers measured in the build sandbox (no GPU, headless Chrome) are in docs/VALIDATION.md and are not representative of phones.

Identity adds (loaded only for Enroll/Authenticate): SFace int8 model 9.9 MB and onnxruntime-web wasm 14.8 MB raw (about 3.8 MB gzip). Total first-use download for authentication is about 20 MB on the wire.
