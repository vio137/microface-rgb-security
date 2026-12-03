# MicroFace: lightweight RGB face liveness and anti-spoofing demo

Browser-only (Vite + TypeScript + MediaPipe Face Landmarker). Uses a normal RGB webcam. No server, no uploads.

Live: https://vio137.github.io/microface-rgb-security/

## Honest status
MicroFace is an **experimental research demo**. It is not a certified biometric product.
- Face tracking and landmark-based liveness checks are implemented and unit tested (synthetic data).
- **No face recognition model is bundled.** Identity is `UNAVAILABLE`, so the MAXIMUM profile can never PASS. A PASS in STANDARD/HIGH means "live face seen, identity not verified".
- Thresholds are uncalibrated heuristics. No FAR/FRR/APCER/BPCER has been measured. No real-person or real-attack validation was done (the build environment had no webcam).
- See docs/LIMITATIONS.md and docs/VALIDATION.md.

## Engines
Face, Identity (unavailable), Landmark, PassiveLiveness, ActiveLiveness (random challenge-response), PADLite (planarity), DeepfakeLite (heuristics, plugin interface only), RPPG (never fails, never sufficient alone), SceneLock (screen-light echo), Temporal, Risk, SecureStorage (AES-GCM in IndexedDB). Each reports PASS / FAIL / UNKNOWN / UNAVAILABLE.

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

## Docs
docs/ARCHITECTURE.md, THREAT_MODEL.md, PRIVACY.md, PERFORMANCE.md, LIMITATIONS.md, VALIDATION.md
