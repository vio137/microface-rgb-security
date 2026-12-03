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
Model and wasm are fetched at build time and are not committed.

## Test with a webcam
Open the live URL over HTTPS, go to Camera, allow the camera, follow the prompted challenges. Use Lab for the 8 manual scenarios (live, photo, screen replay, covered camera, etc.) and export JSON.

## Unified distilled model (in progress)
`distill/train.ipynb` + `distill/train_v2.ipynb` train a single small model (MobileNetV3-Small, ~4 MB int8)
from scratch on FairFace (CC BY 4.0), distilled from MediaPipe FaceLandmarker, SFace, YuNet (MIT),
MiniFASNet and Depth Anything V2 Small (Apache-2.0). Eight outputs in one ONNX file: 128-d identity
embedding, 478 landmarks, anti-spoof, face quality, detection, eye/gaze/mouth attributes, occlusion,
relative depth. Ships behind the `mf.student=1` flag only if it measures within ~1-2 points of the
SFace teacher on the same LFW protocol. See docs/MODEL_CARD.md.

## Docs
docs/ARCHITECTURE.md, THREAT_MODEL.md, PRIVACY.md, PERFORMANCE.md, LIMITATIONS.md, VALIDATION.md, MODEL_CARD.md
