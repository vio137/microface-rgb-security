# Privacy
Video is processed in the browser and never uploaded. No analytics, no cookies, no accounts. Frames are not stored. Optional local records are AES-GCM encrypted in IndexedDB on this device; the key lives in the same browser profile, so this does not defend against a compromised device. Clear it from the Privacy page. The model and wasm are downloaded from this site (model originally from Google's MediaPipe storage at build time).

Face embeddings (128 numbers per sample) for enrolled people are stored encrypted in this browser. Embeddings are biometric data: delete them from the People or Privacy page. Nothing is uploaded.
