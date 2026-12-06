# MicroFace Student - Model Card

Status: RESEARCH ONLY. NOT SHIPPED. The student did not meet the ship rule. The app uses SFace
(98.4% best accuracy on 1,000 LFW pairs) for identity. Pad and depth outputs are experimental and
have no real-attack validation. The GPU training run 2 was not completed. The table below is
the design; the measured results section holds what was actually observed.

## Overview

`student3_int8.onnx` is a single small model (MobileNetV3-Small backbone, 112x112 RGB input,
int8 dynamic quantization) with six output heads, distilled from three teachers and
self-supervised signals. It is designed to replace the two shipped models
(MediaPipe FaceLandmarker ~3.8 MB + SFace int8 ~9.9 MB) and add four new capabilities.

| Output | Shape | What it is | Teacher / supervision |
| --- | --- | --- | --- |
| emb | 128 | L2-normalized identity embedding | SFace (opencv_zoo, Apache-2.0) |
| lm | 478x3 | Face-mesh landmarks, normalized coords | MediaPipe FaceLandmarker |
| pad | 3 | Anti-spoof probs [fake_a, real, fake_b] | MiniFASNet (see license note) on synthetic spoofs |
| qual | 1 | Face-quality score in [0,1] | Self-supervised degradation strength |
| det | 5 | Face objectness logit + bbox (cx,cy,w,h) | YuNet (MIT) on random-crop windows |
| attr | 6 | EAR L/R, gaze x/y, mouth-open, smile | Geometry from MediaPipe landmarks |
| occ | 4 | Occlusion probs [eyes, nose, mouth, other] | Self-supervised synthetic occlusions |
| depth | 28x28 | Relative depth map (anti-spoof relief cue) | Depth Anything V2 Small, training-time only |

## Training data

- FairFace (CC BY 4.0, https://github.com/joojs/fairface): 86,744 train + 10,954 val images.
  Teacher labels (embedding, landmarks) produced on Colab by the actual shipped teachers.
- Synthetic spoofs: 25,000 print-simulation and screen-simulation images derived from FairFace
  (deterministic seed). LIMITATION: simulated attacks only; no real attack photos. CASIA-FASD,
  Replay-Attack, OULU-NPU, SiW and CelebA-Spoof were NOT used (all need signed agreements or
  accounts). The motion/liveness checks in the app remain the primary spoof defense; pad is
  extra evidence for the risk engine, never a sole decider.
- Detection windows: ~34,000 random 112x112 crops of FairFace images, labeled by YuNet.
- Quality: degradation applied on the fly during training (blur, downscale, noise), target known.

## Training recipe

- Warm start from the baseline 2-head student (15 epochs, OneCycleLR, AdamW).
- 8 epochs, batch 128, AdamW 1.5e-4, OneCycleLR, AMP.
- Loss: emb cosine + 5 * landmark smooth-L1 + 2 * pad KL(soft targets) + quality MSE
  + detection (obj BCE + 2 * bbox smooth-L1) + attr MSE.
- Augmentation: horizontal flip (landmark loss masked, attr targets corrected), photometric
  jitter, quality degradation.
- EMA of weights (0.999); best checkpoint by val embedding agreement kept.
- Export: ONNX opset 17 + dynamic int8 quantization.

## Measured results

Observed results from the distilled student (run 1, as recorded in the project notes; not re-run for this edit). Baselines for comparison: SFace teacher LFW 98.4% best
(500 same + 500 impostor pairs, zero false accepts at threshold 0.40); baseline 2-head student.

| Metric | Baseline student | Six-head student |
| --- | --- | --- |
| LFW best acc | n/a | about 50.5-51.0% (chance) |
| Val emb cosine vs teacher | TBD | TBD |
| Val landmark err | TBD | TBD |
| pad AUC (synthetic val spoofs) | n/a | 0.51 (chance) |
| det mean IoU / obj AUC | n/a | TBD |
| qual Spearman | n/a | TBD |
| attr per-dim correlation | n/a | TBD |
| occ per-region accuracy | n/a | TBD |
| depth teacher corr / flatness AUC | n/a | weak (250 depth labels); not usable |

Other rows remain TBD (not measured). Ship rule: a head ships only if it measures no worse than its baseline. None did, so none ships.

## Licenses and provenance

| Item | License / terms | Note |
| --- | --- | --- |
| FairFace images | CC BY 4.0 | attribution required |
| SFace teacher | Apache-2.0 | opencv_zoo |
| MediaPipe landmarker teacher | Apache-2.0 | google-ai-edge |
| YuNet teacher | MIT | opencv_zoo |
| MiniFASNet code | Apache-2.0 | minivision-ai |
| Depth Anything V2 Small | Apache-2.0 (code + weights) | depth teacher, training-time only; weights never shipped |
| MiniFASNet PRETRAINED WEIGHTS | UNCONFIRMED | weights ship inside the Apache-2.0 repo; an unanswered GitHub issue (#146) asks the author to confirm the weight license. Recorded here per the owner's instruction. If this matters for your use, re-train the pad head on your own labeled data or drop the head. |
| LFW (eval only) | research benchmark | never shipped |

## Known limitations

- pad head is verified only against synthetic spoofs and the MiniFASNet teacher, not real attacks.
- No real-person or real-attack webcam validation was possible in the build environment.
- Embedding thresholds must be re-measured before the student replaces SFace in the live app.
