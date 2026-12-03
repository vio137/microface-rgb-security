# Training / evaluation data licenses

Research done 2026-12-03 for the planned teacher-student distillation work
(a small unified model trained from scratch, supervised by the MediaPipe face
landmarker and SFace embeddings).

## Candidate datasets and verdicts

| Dataset | License / terms | Verdict |
|---|---|---|
| FairFace (108,501 face images, balanced race/gender/age, from YFCC-100M Flickr) | CC BY 4.0. The authors state they only used images under "Attribution" and "Share Alike" Creative Commons licenses that permit derivative works and commercial usage, and that the dataset "can be used for training a new model". | **Selected** for training, with caveats below. |
| FFHQ (70k faces, NVIDIA) | CC BY-NC-SA 4.0 overall; the repository explicitly says the dataset "is not intended for, and should not be used for, development or improvement of facial recognition technologies". | Excluded (non-commercial + explicit face-recognition ban). |
| DigiFace-1M (1.2M synthetic faces, Microsoft) | "Research Use of Data Agreement" (R-UDA): non-commercial research only; results may not be used in any product or service. | Excluded (non-commercial). |
| Generated Photos (synthetic faces) | Free tier: personal/non-commercial only with attribution; commercial use requires a paid license; API terms prohibit machine-learning use. | Excluded (non-commercial at free tier; ML use barred by API terms). |
| StyleGAN/StyleGAN3 generated faces | StyleGAN code CC BY-NC 4.0 / NVIDIA Source Code License (research/eval only); FFHQ training data is NC-SA, so generated outputs are at best legally gray for commercial use. | Excluded (unclear/NC). |
| MS-Celeb-1M / MS1M variants, VGGFace2, CASIA-WebFace | Research-only terms and/or withdrawn. | Excluded. |
| LFW | Images scraped from the web with no uniform license; standard academic evaluation use. | Used for evaluation only, never shipped or redistributed in this repo. |

## FairFace usage caveats (recorded honestly)

1. Attribution: CC BY 4.0 requires credit. An open issue on the FairFace repo
   notes the per-image CC attribution metadata is incomplete, so full
   per-image attribution may not be achievable; we will credit the FairFace
   dataset and paper and link the license.
2. Share Alike: some source images carry CC BY-SA. Whether trained model
   weights count as an "adapted work" of the images under Share Alike is
   unsettled. If the unified model ships, this will be stated in its model
   card; the default pipeline (MediaPipe + SFace) is unaffected.
3. No identity labels are needed or used: the teachers generate all
   supervision (landmark coordinates, embeddings).

## Teachers

- MediaPipe Face Landmarker (face_landmarker.task): distributed by Google
  under the MediaPipe models terms (Apache-2.0 code; model card on
  storage.googleapis.com). Used as the landmark teacher.
- SFace (opencv_zoo, Apache-2.0): embedding teacher.

No model weights or dataset images are committed to this repository.
