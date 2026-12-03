# Validation
| Item | Status |
|---|---|
| Unit tests (synthetic signals) | 81 passing |
| Typecheck, production build, size budget | passing |
| Prod dependency audit | 0 vulnerabilities (dev-only test runner advisory remains) |
| Browser smoke test with fake camera | see below |
| Recognition on 6 public photos (3 of one person, 3 others, local harness tests/browser/embed.html): same-person similarity 0.79 to 0.99, different people at most 0.28 | small sanity check only, not an accuracy measurement |
| Browser enroll/duplicate/identify/reject flow with a looped photo as fake camera: person A enrolled, A again refused as duplicate, B got a different ID, A and B recognised, and the frozen photo was rejected by liveness | done once in headless Chrome |
| Real webcam, real people | NOT done |
| Real attacks (print, replay, deepfake) | NOT done |
| FAR/FRR/APCER/BPCER | NOT measured |
| Cross-browser (Safari, Firefox, mobile) | NOT tested |

## Smoke test (live site, headless Chrome, synthetic test-pattern camera, no face present)
- All routes render; camera starts; model initializes (CPU/XNNPACK, 2.7 s init).
- Landmark inference avg 5.3 ms/frame, worker 0.4 ms, 12 FPS processing, JS heap 11 MB, main thread 9.5% busy.
- These are sandbox numbers with no face in frame (landmarker did not run face-mesh tracking), not representative of phones or real faces. The engines were not exercised on a real face.
- Transfer on page load: wasm 2.8 MB, model 3.3 MB, JS about 66 KB gzip total.
