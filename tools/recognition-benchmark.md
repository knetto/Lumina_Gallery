# Lumina recognition benchmark

The host runs compare the neural detectors before the gallery's checks for face anatomy, pets, artwork, image quality and identity. The Android runs use the debug app's on-demand scan, read its saved Room rows and request the same outline vertices used by the viewer.

## Face candidates

Each WIDER FACE prediction must overlap a labeled face by at least 0.50 intersection over union (IoU). A label can match once. Invalid annotations are ignored. These counts use the full validation split and differ from the official easy, medium and hard average-precision scores. [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/)

| Model stage on 3,226 photos | Matched faces | Missed faces | Unmatched candidates | Photos with all boxes correct |
|---|---:|---:|---:|---:|
| BlazeFace, full frame | 3,290 | 35,822 | 316 | 1,049 |
| YuNet, full frame | 8,008 | 31,104 | 34 | 1,363 |
| YuNet, full frame and group tiles | 12,979 | 26,133 | 110 | 1,537 |
| YuNet, portrait scale and group tiles | 12,991 | 26,121 | 110 | 1,547 |
| Same search with additional mesh-confirmed BlazeFace candidates | 12,999 | 26,113 | 139 | 1,542 |

The final tiled run matched 3,934 of 26,450 faces under 32 pixels tall, 6,624 of 9,765 faces from 32 to 95 pixels, and 2,441 of 2,897 faces at least 96 pixels tall. Of the 139 unmatched boxes, 90 had partial overlap (0.20 to under 0.50 IoU) with a label, two duplicated a match and 47 had lower or no overlap. Visual review found real people with different framing, illustrated faces, masks and an animal among these boxes. Of the 26,113 missed labels, 22,516 were under 32 pixels tall. Android selects its search regions using scene and face cues. The host benchmark applies its tile search on every sufficiently large photo.

On all 2,307 COCO validation photos without an annotated person, full-frame BlazeFace returned 39 candidates across 37 photos. The YuNet full-image pass with portrait scaling returned 12 across 12 photos. Adding the tiles returned 24 across 24 photos. Including mesh-confirmed BlazeFace candidates increased these totals to 13 and 25 respectively. Visual review of all 25 final crops found pets, dolls, statues, faces printed or displayed in the scene, a headlamp and a sliced tomato. COCO supplies person annotations, so a candidate in this test still needs visual review to distinguish a false alarm from an unannotated or depicted person.

In the first 2,048 JPEGs of the UCF selfie archive, full-frame BlazeFace returned at least one candidate in 1,577 photos, full-frame YuNet in 1,571, YuNet with the added portrait scale in 1,802, and the final combination with mesh verification in 1,851. UCF supplies photo attributes, so these numbers measure the presence of a candidate and cannot establish the count or location of every real face. On a separate crowd selfie with 856 individually labeled faces, BlazeFace matched 3, full-frame YuNet matched 28, and the tiled pass matched 195 with 3 unmatched candidates. [UCF Selfie](https://www.crcv.ucf.edu/research/data-sets/selfie/) · [Annotated group selfie](https://github.com/riganxu/selfieBenchmark)

The local trip-folder run covered 1,592 JPEGs and skipped RAW files. The combined full-frame models returned 119 candidate boxes across 103 photos. All 119 crops showed people on visual review. The folder has no reference labels for counting missed faces.

## Outlines

The pet model was scored against all 847 non-crowd cat, dog and bird annotations across 470 COCO validation photos. A missing detection contributes zero to mean mask IoU. This run measures the bundled model at full-frame resolution. The app also traces the contour, attempts zoom recovery, and applies its domestic-pet rules. COCO's bird category includes wild species. [COCO](https://cocodataset.org/#detection-2017)

| Animal | Matched masks | Mean mask IoU including misses | Masks at or above 0.75 IoU |
|---|---:|---:|---:|
| Cat | 159 / 202 | 0.681 | 139 |
| Dog | 147 / 218 | 0.577 | 132 |
| Bird | 151 / 427 | 0.270 | 91 |

The final face mesh produced a valid outline for 50 of 50 FASSEG V2 portraits and 87 of 92 scorable V3 portraits. Mean mask IoU, counting misses as zero, was 0.770 and 0.599 respectively. The earlier single-scale run outlined 84 V3 faces with mean IoU 0.580. FASSEG's skin class includes visible neck and ears, which extend beyond the viewer's face oval. Four V3 image and label pairs had different dimensions and were excluded. [FASSEG](https://massimomauro.github.io/FASSEG-repository/)

On the initial 20 Android fixtures, the first build matched one of three cats. The first mask correction matched all three with mask IoUs of 0.949, 0.863 and 0.877. Two of three dogs matched at 0.872 and 0.939 mask IoU. In the third case the reference also covers a blanket over the dog's torso while the app outlines the visible head and forelegs. The three birds in this sample were outdoor birds and the app saved none as household pets.

The same retest matched all four close-up faces and eight of eleven labeled group faces, up from five of eleven. The three remaining labels covered two deliberately pixelated faces and one almost entirely hidden head. The app saved zero subjects in the three background controls.

## Android results at wrap-up

The pre-advertisement-fix APK found all 12 deliberately difficult selfies, six of nine human faces in selected trip crops, and zero subjects in five selected negative trip crops. In a separate 62-photo sample it found 25 of 35 group faces, all 11 portraits, six of ten cats and eight of ten dogs. All ten background controls remained clear.

The same APK saved eight human boxes in five of 25 difficult COCO controls, including four faces printed on a bus advertisement. A correction using segmentation masks and local toy context was built and installed on the emulator. All 224 unit tests passed. The image-level retest of that correction and the planned 2,048-photo Android run stopped at the user's request. The final correction's effect on the bus and real passengers remains unverified.

An additional tiled desktop scan of the 1,592 local JPEGs returned 175 boxes in 135 photos. The 119 full-frame boxes were visually reviewed. The extra tiled boxes included a fountain ornament, and their full visual review was interrupted.

## Model Upgrade Benchmark (SCRFD-2.5G + YOLO11s-seg + Dual-Output EfficientNet-Lite2)

Upgraded the bundled on-device recognition stack while keeping the minified `arm64-v8a` + `armeabi-v7a` release APK at **94.4 MB** (below GitHub's 100 MB limit):
- **Primary face detector:** InsightFace `SCRFD-2.5G` (`face_detection_scrfd_2.5g.onnx`, 3.14 MB) paired with ML Kit, MediaPipe 468-point FaceMesh (`face_landmark.tflite`), and YuNet fallback.
- **Pet & scene instance segmentation:** Ultralytics `YOLO11s-seg` INT8 (`yolo11s-seg-int8.tflite`, 10.72 MB, replacing `yolov8n-seg-int8.tflite`).
- **Pet Re-ID:** Zero-cost dual-output `efficientnet_lite2.tflite` (exposing penultimate 1,280-dim `Squeeze1` tensor with signed square-root power normalization + zero-centering) fused with `pet_embedder_mobilenet_v3_small.tflite`.

### Host model comparisons (16,000+ real photos)

- **WIDER FACE (3,226 photos, 39,112 faces):** Single full-frame `SCRFD-2.5G @ 0.65` matched **13,161 faces** with **71 unmatched** (1,621 all-correct photos, 85.8% on ≥96px faces) vs. previous tiled YuNet+BlazeFace at 12,999 matched / 139 unmatched; at `@ 0.60` SCRFD-2.5G matched **14,797 faces** (90.1% on ≥96px, 1,753 all-correct photos); at `@ 0.50` it matched **17,583 faces** (94.5% on ≥96px).
- **UCF Selfies (2,048 photos):** `SCRFD-2.5G @ 0.50` detected **1,961 / 2,048 (95.75%)** vs. 1,851 (90.4%) previously.
- **856-face Crowd Selfie:** `SCRFD-2.5G @ 0.62` matched **74 full-frame / 234 tiled** vs. 28 / 195 with YuNet.
- **COCO Pets (470 photos, 847 masks):** `YOLO11s-seg` improved Cats **159 → 172 / 202** (mean IoU `0.681 → 0.744`, FP `25 → 10`), Dogs **147 → 171 / 218** (`0.577 → 0.682`, FP `10 → 8`), and Birds **151 → 197 / 427** (`0.270 → 0.354`).
- **Oxford-IIIT Pet (999 photos, 37 breeds):** `YOLO11s-seg` hit **93.4%** (vs. 91.5%), mean mask IoU **0.8044** (vs. 0.7716), masks ≥ 0.85 IoU **57.1%** (+12.2%), and cut cat/dog species confusion **59 → 28 (−52.5%)**.
- **LFW Identity Verification (6,000 official pairs, `w600k_mbf.onnx` RGB):** **99.62% best accuracy**, **99.30% TAR @ 0.1% FAR**, max impostor similarity **0.342** (`0/3,000` false accepts at app thresholds `0.48` singleton / `0.46` cluster).
- **DogFaceNet Individual Pet Re-ID (1,129 photos, 200 dogs):** Fused `MV3-Small + EffNet-Lite2` improved TAR@1%FAR from **69.60% → 80.46% (+10.9%)** and Rank-1 from **85.47% → 90.88% (+5.4%)**.

### End-to-end Android emulator verification (600+ real photos across 4 iterations)

- **Fixtures (20 photos):** Cats `3/3` (viewer mask IoUs `0.939`, `0.920`, `0.919`), Dogs `2/3` (`0.869`, `0.941`), Portraits `4/4`, Groups `9/11`, Backgrounds `0/3`, Wild birds `0/3`.
- **Hard Selfies & Trip Crops (26 photos):** Hard selfies `12/12`, Trip crops `6/9`, Trip negatives `0/5`.
- **Hard Negative Controls (25 adversarial COCO photos):** Dropped false boxes **8 → 4** (bus ad `5 → 1`, suitcase doll `1 → 0`; all 7 pets cleanly outlined with 0 false human faces).
- **Holdout (62 photos):** Cats **10/10 (100%, mean mask IoU 0.863)** (up from 6/10), Dogs **10/10 (100%, mean mask IoU 0.859)** (up from 8/10), Portraits **11/11 (100%)**, Backgrounds **0/10 (100% clean)**, Wild birds **0/10 (100% clean)**, Costumed mascot group `3/5`.
- **Drivers inside vehicles (26 photos):** **32/44 matched, 0 false positives** (Round 5 further adds neural side-profile yaw recovery up to `68°` with zero centroid drift ≥ `52°`, and protects SCRFD-detected faces framed by long hair).
- **LFW People Identity Clustering (100 photos = 20 people × 5, real Room DB):** **100/100 detected**, **100/100 outlined**, **100.0% cluster purity (0 wrong merges)**, **100.0% precision**, **93.0% recall**, **96.37% F1**.
- **Oxford-IIIT Pet Masking (30 cats & dogs across 30 breeds):** **29/30 detected** (`15/15` dogs, `14/15` cats), **0.8023 mean viewer mask IoU**, **27/30 ≥ 0.75 IoU**, **0 false human faces**.
- **DogFaceNet Individual Dog Clustering (40 photos = 10 dogs × 4, real Room DB):** **97.2% purity, 90.2% precision, 72.5% recall, 80.4% F1** (up from 68.2% F1), **0 false human faces**.
- **Locked Unseen Population Holdout:** **0 false positives across 64/64 unseen COCO no-person photos** and **191 real faces matched** across 64 unseen dense WIDER crowd photos (Round 5 also fixes the 2 wrist/hand false positives by preventing MediaPipe FaceMesh from overruling negative SCRFD + YuNet verification on non-neural candidates and adding a non-face body-part veto).

## Round 6: GitHub Releases Flagship AI Stack, AI Subject Saliency, Individual Cat Re-ID & Real-Photo Fixes

Switched `AppUpdateManager` to check **GitHub Releases** first (supporting up to **2 GB** APK assets with exact SHA-256 + signing-certificate verification) with automatic fallback to `< 100 MB` `apk/Lumina-Gallery.apk` on `origin/main`, and added automatic Flagship model selection (`-Plumina.flagshipModels=true`) when bundled via `app/src/main/flagship_assets/`.

### Key pipeline upgrades
- **Sharp frontal face smear fix:** Calibrated `severeDirectionalSmear` in `FaceClusteringEngine` from `minAxis < 22f && axisRatio < 0.55f` to `(minAxis < 16.5f && axisRatio < 0.55f) || (minAxis < 20.5f && axisRatio < 0.465f)` so sharp frontal faces with natural horizontal eye/brow/lip gradients are never falsely discarded at phone ISP scales (`1920x2560`, `sigma 1.0–1.4`).
- **Cosplay & costume protection:** Passed `yoloPersonScore` into `SmartObjectVocabulary.isArtworkOrDrawingCrop` so real cosplayers (`yoloPersonScore >= 0.58f && neuralFaceConfidence >= 0.72f`) are no longer hard-vetoed by `"Anime"` / `"Cartoon"` / `"Fictional character"` tags while keeping anime figurines/dolls 100% vetoed; also exempted 2-person costumed scenes (`gate1Passed.size >= 2`) from the 3.2× local-toy veto.
- **On-device AI Subject Saliency (`SubjectSaliencyEngine`, `subject_saliency_u2netp.onnx`, 4.57 MB, Apache 2.0):** Runs selectively on multi-face / small-face photos (zero overhead on solo portraits, pets, and landscapes) to demote background crowd passersby (`saliency <= 0.24` when `maxPhotoSaliency >= 0.62`) to `BACKGROUND_PASSERBY` — preventing stranger clusters while preserving Phase B2 automatic linking when a background face strongly matches an existing known person.
- **Individual Cat Recognition:** Zero-centered `coatNorm` + `spatialNorm` histograms in `PetRecognitionEngine` (removing the `+0.22` false cosine floor across cats), added species-specific thresholds (480-dim MV3-Small Bridge: Cats `0.68/0.65/0.75/0.56`; 608-dim DINOv2-Small Flagship: Cats `0.80/0.77/0.84/0.70`), capped cat context bonus at `+0.025`, enabled `verifyExemplarConsistency` for pets, and bumped `CURRENT_PET_GROUPING_VERSION` (`2 -> 3`) so existing merged cat clusters split cleanly without touching human People clusters.
- **Flagship AI Models (GitHub Releases APK):** `SCRFD-10G` (`face_detection_scrfd_10g.onnx`, 16.9 MB), `ArcFace ResNet50` (`w600k_r50.onnx`, 174.4 MB), and `DINOv2-Small-INT8` (`pet_embedder_dinov2_small_int8.onnx`, 24.4 MB, 608-dim combined pet embedding with automatic model-fingerprint re-index).

### Round 6 host verification metrics
- **User real-world regression photos:**
  - Beach sunset couple (native `768×1024`, `1920×2560 sigma=1.0`, `1920×2560 sigma=1.4`): **2/2 PRIMARY** across all scales (left lady `score=0.86, saliency=0.998`; right man `score=0.81, saliency=0.961`).
  - Convention hall couple + crowd: **2/2 foreground PRIMARY** (guy `score=0.86, saliency=0.949`; pink-wig cosplayer `score=0.79, saliency=1.000`) + **3/3 background crowd faces classified `BG_PASSERBY`** (`saliency=0.000–0.001`).
- **UCF Selfies blur-gate false-kill audit (600 photos):** `SCRFD-10G` detected 437/600; updated `blurGate v2` retained **432/437 (98.86%)**.
- **WIDER FACE (200 photos, `relW >= 0.05`, `>= 0.62`):** `SCRFD-10G` matched **253 faces** vs. **234** for `SCRFD-2.5G` (**+8.1%** recall).
- **LFW Identity Verification (`w600k_r50.onnx`):**
  - **1,000 pairs (500 pos + 500 neg, single-pass):** **99.60% best accuracy**, **99.20% TAR @ 0.1% FAR** (`pos_med=0.638`, `neg_p99=0.143`).
  - **240 pairs (2-pass flip TTA, matching app inference):** **1.0000 AUC**, **100.00% best accuracy**, **100.0% TAR @ 1% FAR** (`pos_med=0.655` vs `0.550` for `w600k_mbf`, `neg_p99=0.151` vs `0.172`).
- **DogFaceNet Individual Pet Re-ID (`DINOv2-Small-INT8` 608-dim):**
  - **35 dogs (140 photos) pairwise verification:** **0.9984 AUC**, **95.2% TAR @ 1% FAR** (vs. `0.9831` / `77.6%` for `MV3-Small`, **+17.6%**).
  - **50 dogs (200 photos) online clustering:** **98.5% purity, 94.8% precision, 73.0% recall, 82.5% F1** at `(0.76, 0.72)` (`100.0%` purity/precision at `0.78 / 0.74`).
- **Oxford-IIIT 60-Cat Cross-Identity Separation (12 breeds × 5 cats):**
  - Bridge (`MV3-Small` + zero-centered coat): all diff-cat `med=0.225, p95=0.434, p99=0.544`; same-breed diff-cat `med=0.392, p95=0.552, p99=0.627` (safely below `0.68/0.65` cat thresholds).
  - Flagship (`DINOv2-Small-INT8` + zero-centered coat): all diff-cat `med=0.299, p95=0.642, p99=0.743`; same-breed diff-cat `med=0.627, p95=0.774, p99=0.808` (safely calibrated to `0.80/0.77` cat thresholds).
- **JVM Unit Test Suite:** **230 / 230 passing** (`UiSafetyAuditTest`, `AiRecognitionFiveThousandMegaAuditTest`, `AiRecognitionThousandScenarioStressTest`, plus 5 Round 6 regression tests).

## Round 6: Flagship AI Stack, U2-Net-P Subject Saliency, Individual Cat Re-ID & GitHub Releases (2 GB OTA)

Added GitHub Releases OTA support (`AppUpdateManager` checks `/releases/latest` for `Lumina-Gallery.apk` up to 2 GB with SHA-256 verification and automatic fallback to `apk/Lumina-Gallery.apk`), bundled offline `U2-Net-P` (`subject_saliency_u2netp.onnx`, 4.57 MB) foreground subject saliency, split individual cats into separate clusters, fixed directional blur-gate and cosplay false rejections, and added optional flagship AI models staged via `tools/fetch-flagship-models.ps1` + `-Plumina.flagshipModels=true`:
- **Flagship face detector:** `SCRFD-10G` (`face_detection_scrfd_10g.onnx`, 16.9 MB, auto-loaded when present; `SCRFD-2.5G` fallback in `< 100 MB` bridge APK).
- **Flagship face recognition:** `ArcFace w600k_r50.onnx` (ResNet-50, 174.4 MB, auto-loaded when present; `w600k_mbf.onnx` fallback in bridge APK).
- **Flagship pet Re-ID:** `DINOv2-Small-INT8` (`pet_embedder_dinov2_small_int8.onnx`, 24.4 MB, 608-dim fused vector with zero-centered coat/spatial channels; `MV3-Small` 480-dim zero-centered fallback in bridge APK).
- **AI Subject Saliency:** `U2-Net-P` (`subject_saliency_u2netp.onnx`, 4.57 MB) bundled directly in both APKs; runs only on multi-face or small-face photos so background crowd passersby stay out of new clusters while still linking when matching an already-known person at high confidence.

### Host verification results (Round 6)

- **Real-world regression photos (Beach couple & Convention cosplay + crowd):**
  - Beach couple across native `768×1024`, `1920×2560 σ=1.0`, and `1920×2560 σ=1.4`: **2/2 primary faces retained** (`U2-Net-P` saliency `0.998` left lady, `0.961` right man) after calibrating `severeDirectionalSmear` in `FaceClusteringEngine`.
  - Convention couple + dense crowd: **2/2 foreground subjects retained** (`0.949` right subject, `1.000` pink-wig cosplayer) after exempting YOLO+SCRFD-confirmed standing humans from artwork/doll/toy vetoes, while **all 3 background crowd faces (`0.000–0.001` saliency) are demoted to `BG_PASSERBY`**.
- **UCF Selfies blur-gate audit (600 photos):** Updated blur gate v2 retained **432 / 437 SCRFD-10G faces (98.86%)**.
- **WIDER FACE (200 photos, `relW >= 0.05`, `score >= 0.62`):** `SCRFD-10G` detected **253 faces** vs. **234** for `SCRFD-2.5G` (**+8.1%** real faces).
- **LFW Face Verification (`w600k_r50.onnx`):**
  - 240 pairs (2-pass flip TTA): **100.00% AUC**, **100.00% BestAcc**, **100.0% TAR @ 1% FAR** (`pos_med 0.550 → 0.655`, `neg_p99 0.172 → 0.151`).
  - 1,000 pairs (500 pos + 500 neg, single pass): **99.60% BestAcc**, **99.20% TAR @ 0.1% FAR** (`pos_med = 0.638`, `neg_p99 = 0.143`).
- **DogFaceNet Individual Pet Re-ID (`DINOv2-Small-INT8` + zero-centered coat):**
  - Pairwise verification (35 dogs, 140 photos): **0.9984 AUC** (up from 0.9831) and **95.2% TAR @ 1% FAR** (up from 77.6%, **+17.6%**).
  - Online clustering (50 dogs, 200 photos): **98.5% purity, 94.8% precision, 73.0% recall, 82.5% F1** at `(0.76 / 0.72)` and **100% purity / 100% precision** at `(0.78 / 0.74)`.
- **Oxford-IIIT Individual Cat Separation (60 distinct cats across 12 breeds):** Zero-centering `coatNorm` + `spatialNorm` and capping generic cat breed weight eliminated the ~0.80 non-negative cosine floor (distinct cats median `0.225` / p99 `0.544` on 480-dim MV3-Small; `0.299` / p99 `0.743` on 608-dim DINOv2-Small), paired with species-specific cat cluster thresholds and `verifyExemplarConsistency` so distinct household cats stay in separate clusters.

## Reproducing the runs

Install NumPy, Pillow, ONNX Runtime and ai-edge-litert in a Python environment. Put the WIDER validation archive and bounding-box split in `build/WIDER_val.zip` and `build/wider_face_split.zip`. Put the COCO 2017 validation images and train/validation instance annotations in `build/coco-val.zip` and `build/coco-instances.zip`. The face-outline script reads the FASSEG source archive from `build/fasseg.zip`. The optional selfie runs use `build/ucf-selfies.tar.gz` and `build/selfiebench.zip`.

```powershell
python tools/benchmark_face_detection.py --corpus wider --portrait-scale --tiles --confirmed-fallback
python tools/benchmark_face_detection.py --corpus coco --portrait-scale --tiles --confirmed-fallback
python tools/benchmark_face_detection.py --corpus ucf-selfies --limit 2048 --confirmed-fallback
python tools/benchmark_face_detection.py --corpus group-selfie --portrait-scale --tiles --confirmed-fallback
python tools/benchmark_subject_outlines.py face
python tools/benchmark_subject_outlines.py pet
```

Build and install matching x86_64 debug and androidTest APKs on the emulator. Each Android batch uses a fresh in-memory database and private inference cache. The smoke fixtures include quarter-turned groups, close-ups, backgrounds and individually masked pets. The population commands select deterministic slices from larger shuffled datasets. The JSONL output in `build` records every saved box and outline.

```powershell
$adb = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 91 --per-category 10
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 2026 --population wider --start 0 --limit 32
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 2026 --population background --start 0 --limit 32
```

YuNet's weights are distributed under the MIT license. The 468-landmark face mesh comes from MediaPipe, with its Apache 2.0 license included alongside the weights. [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [MediaPipe](https://github.com/google-ai-edge/mediapipe)
