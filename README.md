# MicroFace: lightweight RGB face liveness and anti-spoofing demo

Browser-only (Vite + TypeScript + MediaPipe Face Landmarker). Uses a normal RGB webcam. No server, no uploads.

Live: https://vio137.github.io/microface-rgb-security/

## Honest status
MicroFace is an **experimental research demo**. It is not a certified biometric product.
- Face tracking and landmark-based liveness checks are implemented and unit tested (synthetic data).
- Face recognition uses the open **SFace** model (OpenCV Zoo, Apache-2.0, int8 ONNX, 128-d) via onnxruntime-web. Measured here on 1000 LFW pairs (500 same + 500 impostor, YuNet detection + alignCrop): **98.4% best accuracy, 0.0% false accepts at the shipped threshold** (docs/VALIDATION.md). Thresholds remain model-level operating points, not calibrated for your users.
- Each enrolled face gets one random 6-character ID (31-symbol alphabet, about 887 million combinations) with an ECDSA P-256 signature over the ID, model and template hash. The ID is random and is not computed from the face (face scans are never identical twice). Duplicate enrollment of an already-matching face is refused. Everything is stored encrypted in this browser only; there is no server and no cross-device sync.
- No face system can promise "never fails": expect false rejects and rare false accepts. Identical twins and very different lighting or pose can confuse it.
- Thresholds are uncalibrated heuristics. No FAR/FRR/APCER/BPCER has been measured. No real-person or real-attack validation was done (the build environment had no webcam).
- See docs/LIMITATIONS.md and docs/VALIDATION.md.

## Engines
Face, Identity (SFace recognition, signed multi-person registry), Landmark, PassiveLiveness, ActiveLiveness (random challenge-response), PADLite (planarity), DeepfakeLite (heuristics, plugin interface only), SceneLock (screen-light echo), Temporal, Risk, SecureStorage (AES-GCM in IndexedDB). Each reports PASS / FAIL / UNKNOWN / UNAVAILABLE.

## Run
```
npm ci
npm run dev        # fetches model + wasm, starts Vite
npm test
npm run build      # typecheck, build, size report (fails if initial gzip > 300 KB)
```
Model and wasm are fetched at build time into `public/models`. The exact model binaries are also vendored in `models/` (see below).

## Test with a webcam
Open the live URL over HTTPS, go to Camera, allow the camera, follow the prompted challenges. Use Lab for the 8 manual scenarios (live, photo, screen replay, covered camera, etc.) and export JSON.

## Shipped models and research model
Model binaries live in `models/`:
- `models/face_recognition_sface_2021dec_int8.onnx` (9.9 MB): the shipped SFace int8 identity model from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), Apache-2.0, byte-identical to the build-time download (sha256 `2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a`).
- `models/student3_int8.onnx` (3.3 MB): the research-only distilled student. Identity is at chance level (LFW about 50.5-51.0%), so it is not shipped and not used by the app. See docs/MODEL_CARD.md.

**Shipped identity model: SFace** (int8, 128-d), 98.4% best accuracy on the stated 1,000-pair LFW test (docs/VALIDATION.md). MediaPipe Face Landmarker supplies landmarks.

**Research only, not used by the app:** `distill/` holds notebooks for a small distilled multi-head student (MobileNetV3-Small, FairFace, distilled from SFace, MediaPipe, YuNet, MiniFASNet, Depth Anything V2 Small). Measured result: identity at chance level (LFW about 50.5-51.0%), anti-spoof AUC 0.51 (chance), depth weak. It does not meet the ship rule, so it is not shipped and the `mf.student=1` flag should not be used. A second GPU training run was not completed. Anti-spoof and depth outputs are experimental, with no real-attack validation. See docs/MODEL_CARD.md.

## Docs
docs/ARCHITECTURE.md, THREAT_MODEL.md, PRIVACY.md, PERFORMANCE.md, LIMITATIONS.md, VALIDATION.md, MODEL_CARD.md
