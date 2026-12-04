# Distillation pipeline

How the unified student model is built. Everything runs in `distill/train.ipynb` (baseline,
2 heads) then `distill/train_v2.ipynb` (full 8-head student). Both are Colab notebooks, T4 GPU,
fully resumable: every labeling cell writes parts to disk and skips finished parts, every
training cell resumes from the latest checkpoint.

## Stage 1 - teachers label FairFace (train.ipynb cell 3)

97,698 FairFace images (86,744 train + 10,954 val, CC BY 4.0) are labeled by the actual shipped
teachers: SFace int8 (128-d) embedding per image, MediaPipe FaceLandmarker 478x3 landmarks per image
(+ an ok flag when no face is found). Saved as `labels/NNNNNN.npz` parts of 4096 images.
Measured pace on a Colab T4: ~5.1 min per 4096 images (CPU-bound landmark inference).

## Stage 2 - baseline student (train.ipynb cells 4-8)

MobileNetV3-Small from scratch (no pretrained weights), heads: 128-d embedding (cosine loss) and
landmarks (smooth-L1, masked by ok). 15 epochs, batch 128, AdamW 3e-4, OneCycleLR, AMP.
Eval: embedding cosine + landmark error vs teachers on held-out val; LFW verification
(500 same + 500 impostor pairs, YuNet + alignCrop, same protocol as docs/VALIDATION.md).
Export: ONNX opset 17 + dynamic int8.

## Stage 3 - six more heads (train_v2.ipynb)

Warm start from the baseline. New supervision, all openly downloadable, no accounts, no
signed agreements:

| Head | Supervision | Cost |
| --- | --- | --- |
| pad (anti-spoof, 3) | MiniFASNet soft labels on 25k synthetic print/screen spoofs made from FairFace + all real labeled images | ~15 min labeling |
| qual (quality, 1) | self-supervised: known degradation strength applied in the loader | free |
| det (objectness + bbox, 5) | YuNet labels ~34k random 112x112 windows | ~10 min |
| attr (eye/gaze/mouth, 6) | geometry from the saved 478 landmarks (iris points) | free |
| occ (occlusion, 4) | self-supervised synthetic occlusions in the loader | free |
| depth (28x28) | Depth Anything V2 Small labels on ~59k images (spoof sources, spoofs, val) | ~25 min |

Training tweaks: EMA weights (0.999), best-checkpoint selection by val embedding agreement,
horizontal-flip augmentation (landmark loss masked, attribute targets mirrored), photometric
jitter, 2-layer MLP heads, OneCycleLR, AMP.

## Stage 4 - measurement before shipping

The notebook measures, and docs/MODEL_CARD.md records:

1. Per-head agreement with its teacher on held-out val.
2. LFW verification three ways: plain, flip-TTA, simulated 4-frame embedding averaging.
3. The ACTUAL shipped int8 ONNX artifact on the same LFW pairs (not just the fp32 torch model).
4. Regression check: embedding and landmark heads must not degrade vs the 2-head baseline.

Ship rule: a head ships only if it measures no worse than its baseline. The app loads the
student only behind the `mf.student=1` flag; SFace + MediaPipe stay the default engines.

## Honest limits

- Synthetic spoofs are not real attack photos; pad/depth heads are verified against their
  teachers, not against real attacks. Motion/liveness checks remain the primary defense.
- MiniFASNet pretrained weights have an unconfirmed license (unanswered upstream issue);
  recorded in the model card.
- No webcam exists in the build environment; no real-person validation is possible here.

## Depth labeling: time-boxed subset vs the full 15-part run

The depth teacher (Depth Anything V2 Small) runs at 518x518 on a free Colab CPU. Measured: part 0 (4096 images)
took more than 80 minutes, so the full 59000-image job (15 parts of 4096) projects to well over 17 hours.
Decision (owner-approved): time-box depth labeling to roughly 2.3 hours of wall time, keep whatever parts have been
saved (same seeded scheme, same part boundaries), and train the depth head on that subset only. Rows without a
depth label are masked out of the depth loss; the other seven heads train on their full data.
The depth-head validation numbers come from on-the-fly teacher labels for a sampled subset of validation images.
To run the full job instead: leave cell 5b running to completion (it resumes from labels_depth/*.npz and Drive).
Depth head quality with the subset is reported as measured, not assumed to match a full run.
