# Limitations
- Recognition uses the public SFace model. Its accuracy was not measured by us on real users, demographics, cameras or lighting; thresholds (match 0.40, margin 0.05, duplicate 0.363) are uncalibrated. Public face-recognition models are trained on large web-scraped datasets whose licensing and demographic balance are open questions.
- A face is statistical, not a unique key: one person can fail to match across lighting or pose, twins and look-alikes can match, and two enrollments of the same person are only blocked when the model scores them as the same.
- The 6-character ID is random and registry-local. IDs, templates and the signing key live only in this browser and are not portable or recoverable; clearing site data deletes them. The signature proves a record was not edited by someone without the key, not that the person is who they say.
- Enrollment on a screen photo or video of someone else would be accepted if the liveness checks are fooled; enrollment itself does not run the full liveness suite.
- Heuristic, uncalibrated thresholds; no error rates measured.
- PAD planarity only catches flat or affine-warped images, not a replayed video of a real head.
- SceneLock A returns UNKNOWN with no response and FAIL only on an inverted response; SceneLock B never FAILs.
- Not implemented: face-neck motion, rolling-shutter check, screen-boundary detection, trained deepfake model.
- Capture integrity is a bypassable camera-label check.
- Local encryption does not protect against a compromised browser or OS.
- WebAuthn is a local demo with no server verification.
- Deferred downloads (about 13 MB raw for one wasm variant plus model) are heavy for low-end phones.
- Active liveness rejects a one-frame jump only when frames arrive faster than about 70 ms apart (>14 FPS). On slower cameras a fast real move can skip the intermediate frame, so it is accepted but needs a doubled hold. A frame-injection attacker can therefore avoid the trajectory check by presenting frames slower than that; the other checks (random order, expiry, hold, PAD, temporal) still apply.

## Active challenge pacing (updated 2026-12-03)
Each prompted step allows up to 3 attempts with a fresh 12-second window each, with a short pause before the next prompt (no back-to-back prompts). The whole attempt is still capped at 150 seconds, and the freshness checks are unchanged: random order, per-challenge expiry, single use, human-plausible reaction time and a gradual movement trajectory are all still enforced on every attempt. More forgiving for people, not more permissive for recordings.
