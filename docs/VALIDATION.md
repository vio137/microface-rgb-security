# Validation
| Item | Status |
|---|---|
| Unit tests (synthetic signals + identity) | 89+ passing |
| Typecheck, production build, size budget | passing |
| Prod dependency audit | 0 vulnerabilities (dev-only test runner advisory remains) |
| Browser smoke test with fake camera | see below |
| Recognition on 6 public photos (3 of one person, 3 others, local harness tests/browser/embed.html): same-person similarity 0.79 to 0.99, different people at most 0.28 | small sanity check only, not an accuracy measurement |
| Browser enroll/duplicate/identify/reject flow with a looped photo as fake camera: person A enrolled, A again refused as duplicate, B got a different ID, A and B recognised, and the frozen photo was rejected by liveness | done once in headless Chrome |
| Real webcam, real people | NOT done |
| Real attacks (print, replay, deepfake) | NOT done |
| FAR/FRR on LFW pairs | measured, see below; APCER/BPCER (attack presentation) NOT measured |

## LFW evaluation (2026-12-03, sandbox, offline)
- Protocol: 500 same-person + 500 different-person pairs, stratified from the LFW test subset (scikit-learn copy). Detection: YuNet; alignment: similarity crop from the two eye detections; embeddings: SFace.
- Results (cosine similarity thresholds):

| Model | Best accuracy | At threshold 0.40 | Same-person mean sim | Impostor 99th pct sim |
|---|---|---|---|---|
| SFace int8 (shipped) | 0.984 @ th 0.33 | FAR 0.000, FRR 0.040 | 0.637 | 0.299 |
| SFace fp32 (reference) | 0.984 @ th 0.33 | FAR 0.000, FRR 0.038 | 0.654 | 0.303 |

- int8 quantization costs ~0.2 percentage points of accuracy and slightly shifts similarities down; at the shipped threshold (identify 0.40, duplicate-block 0.363) both variants show zero false accepts on these 500 impostor pairs.
- Caveats: 1000 stratified pairs, not the full LFW 6000; controlled web images, not webcam frames; no presentation attacks; no demographic breakdown. Real-world webcam FRR will be worse.
- Thresholds unchanged after measurement: identify 0.40, margin 0.05, duplicate 0.363.
| Cross-browser (Safari, Firefox, mobile) | NOT tested |

## Smoke test (live site, headless Chrome, synthetic test-pattern camera, no face present)
- All routes render; camera starts; model initializes (CPU/XNNPACK, 2.7 s init).
- Landmark inference avg 5.3 ms/frame, worker 0.4 ms, 12 FPS processing, JS heap 11 MB, main thread 9.5% busy.
- These are sandbox numbers with no face in frame (landmarker did not run face-mesh tracking), not representative of phones or real faces. The engines were not exercised on a real face.
- Transfer on page load: wasm 2.8 MB, model 3.3 MB, JS about 66 KB gzip total.
