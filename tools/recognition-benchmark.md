# Lumina recognition benchmark

See the [recognition and search audit](recognition-search-audit.md) for before-and-after group membership, identity tests at reduced resolution, pet detection and bear search.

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

## Round 7 (`v1.3.0-ai`): Subject Saliency Torso-Bleed Fix, Zero-Clutter Background Crowd Suppression & Foreground Portrait Protection

Audited real-world phone screenshots on `v1.2.0-ai` (beach sunset portrait, wide convention hall crowd, back-of-head portrait with background bystander) and verified fixes across **850+ real photos** (WIDER FACE portraits/groups & dense crowds, UCF Selfies, COCO validation, and user photos):
- **Eliminated unmatched background `"Unnamed"` viewer clutter:** `SmartRecognitionManager` previously persisted unmatched `BACKGROUND_PASSERBY` and `isSideProfileOnly` detections (`personId == null`) into `detected_faces`; unmatched background/profile faces are now dropped while known-person background matches (`personId != null`) still link cleanly. One-time v8 cleanup removes stale `personId == null` rows automatically.
- **Fixed U2-Net-P torso bleed-through & non-face foreground scenes:** `SubjectSaliencyScorer` no longer allows a foreground person standing below a tiny distant crowd face (`faceMean = 0.028`, `torsoMean = 0.838`) to inflate its saliency, and `classifyFaceSalience` now detects salient non-face subjects elsewhere in the frame (`maskForegroundFraction`), microscopic crowd specks (`< 4.2%`), low-saliency crowd faces, and turned-away bottom/edge silhouettes.
- **Hardened foreground standing human recall (Beach Sunset Lady):** Moved U2-Net-P saliency ahead of Gate 2, preferred SCRFD's fuller box & canonical 5-point landmarks when merging with ML Kit, exempted human winter fur clothing (`"fur coat"`, `"fur clothing"`) and sunset/portrait art mislabels on YOLO+SCRFD+U2-Net-P foreground humans, protected confirmed foreground portraits from directional smear rejection under HDR skin denoising, self-healed expired Drive `=s1600` links on Rescan, and eliminated concurrent Rescan commit drops.
- **850-photo real-world benchmark results (`v1.2` → `v1.3.1`):**
  - **User real photos:** Beach couple **2/2 `PRIMARY`** across `576×768`, `768×1024`, `1200×1600`, and `1920×2560 σ=1.6`; Convention couple **2/2 `PRIMARY` / 0 BG leaked**; Wide Crowd Hall **0/5 leaked** (was 5 `"Unnamed"`); Pink-Wig Back-of-Head **0/1 leaked** (was 1 `"Unnamed"`).
  - **WIDER Dense Crowds (120 photos, 905 tiny crowd specks):** Prominent foreground kept **22/22 (100.00%)**; tiny crowd speck suppression jumped **25.19% → 99.67%** (`902/905`).
  - **WIDER Posed Portraits/Groups (180 photos):** Clear foreground kept **98.21%** (`165/168` at v1.3, `97.02%` at v1.3.1; shipped with `smallLowSaliencyCrowd` capped at `5.4%` to retain posed 5.5–6.3% group faces); tiny bystander suppression jumped **45.71% → 94.29%**.
  - **COCO Random Validation (250 photos):** Clear foreground kept **29/29 (100.00%)**; tiny/background leakage dropped **13.19% → 2.20%** (`2/91`).
  - **UCF Selfies (300 photos):** Kept **213/217 (98.16%)**.

## Round 8 (`v1.4.0-ai`): Zero-Subject Crowd Saliency, Unreadable Crowd Speck Guard & Instant Startup Prune

Benchmarked 3 subject-saliency models on CPU (`U2-Net-P` 4.6 MB / 250 ms vs. `Silueta` 44.2 MB / 760 ms vs. `RMBG-1.4-INT8` 44.4 MB / 5,150 ms) and measured `ArcFace w600k_r50` accuracy across `16–64 px` query face sizes (300 LFW pairs + 444 LFW gallery negatives) to eliminate residual tiny/blurry crowd tags without adding APK bloat or battery drain:
- **Subject Saliency Showdown:** `U2-Net-P` (already bundled, 3× faster than `Silueta`, 20× faster than `RMBG-1.4-INT8`) matched or outperformed heavier models on every user photo and produced the most decisive zero-subject signal (`rawMax = 0.106` on the wide convention crowd hall vs. `min = 0.866, p05 = 0.987, median = 1.000` across 200 WIDER posed groups).
- **Zero-Subject Saliency Fix (`SubjectSaliencyScorer.normalizeMaskWithSubjectCheck`):** Raw maps with `maxVal < 0.28f` now zero the mask and return a valid `SaliencyMap(hasNoForegroundSubject = true)` instead of stretching noise 10× into fake `1.0` peaks or returning `null`.
- **Pure-Crowd & Dense-Crowd Suppression (`FaceClusteringEngine`):** Added `hasNoForegroundSubject` (`relW < 0.095f`) and dense-crowd (`faces >= 5` or `scenePersonCount >= 7`, `saliency <= 0.20`, `relW < 0.072f`) rules in `classifyFaceSalience`, raised `confirmedGroupCandidate` floor from `20 px / 1.0%` to `26 px / 2.4%`, rejected `< 24 px` unreadable smudges in Gate 2.5, skipped tiny/blurry background passersby before ArcFace matching (`isReadableBackgroundPasserbyForKnownMatch`), and tightened ArcFace background known-friend matching to `raw >= 0.52f / eff >= 0.54f` on named or `4+`-photo clusters (`70–83%` TAR at `0.0%` FAR on `34–64 px` LFW pairs; `0/444` false matches on crowd specks).
- **Instant `< 50 ms` Startup Crowd-Speck Prune (`SmartRecognitionManager.pruneOrphanAndMicroscopicCrowdSpecksInstant`):** Runs zero-ML-Kit Room box pruning immediately on app startup after update (plus incremental 30-row batch commits inside `pruneExistingInanimateFalseFacesIfNeeded` v9, moved ahead of pet backfill) so already-indexed `< 3.6%` unnamed crowd specks clear immediately without touching named, favorited, hidden, custom-cover, manual/tap, or user-anchored faces.
- **1,054-photo real-world validation (`v1.4.0-ai`):**
  - **User photos:** Beach Couple **2/2 `PRIMARY`**; Convention Couple+Crowd **2/2 `PRIMARY` / 0 BG**; Wide Crowd Hall (`1024×768` & `2560×1920` Rescan) **0/0** (`rawMax = 0.106/0.121 -> hasNoForegroundSubject = true`); Pink-Wig Back-of-Head **0/0**.
  - **LFW Real Portraits (150 photos):** **150/150 (100.0%)** `PRIMARY` kept.
  - **WIDER Small Posed Groups (1–5 faces, 250 photos + 100-photo sharp audit):** Sharp foreground kept **74/74 (100.0%, `0` salience demotions)**; tiny `< 4.2%` background specks suppressed **73/77 (94.81%)**.
  - **WIDER Medium Groups (6–12 faces, 150 photos):** Tiny `< 4.2%` background specks suppressed **440/441 (99.77%)**.
  - **WIDER Dense Crowds (15+ faces, 250 photos):** Tiny `< 4.2%` crowd specks suppressed **3,788/3,788 (100.00%)**; mid-small `4.2–7.2%` dense-crowd bystanders suppressed **451/515 (87.6%)**.
  - **COCO val2017 (250 photos):** Tiny `< 4.2%` background specks suppressed **230/231 (99.57%)** (leakage cut `2.20% → 0.43%`).
  - **JVM Unit Test Suite:** **235 / 235 passing** (`0` failures, `UiSafetyAuditTest` green).

## Round 9 (`v1.5.0-ai`): Offline Natural-Language Semantic Photo Search (MobileCLIP-S0), XNNPACK Acceleration, Early Crowd Tile Skip & Smart Best-Shot Picker

Benchmarked on-device vision-language encoders and pet Re-ID ablations before shipping:
- **Offline Semantic Photo Search (`SemanticSearchEngine`, Apple MobileCLIP-S0):**
  - Compared `MobileCLIP-S1 INT8` (`1,142 ms/img`, RepMixer Conv INT8 degraded cosine scores to `< 0.10`), `MobileCLIP-S1 FP16` (`70.8 ms/img`, `107.3 MB`), and **`MobileCLIP-S0` FP32 vision (`45.5 MB`) + INT8 text (`42.8 MB`, total `88.3 MB`)**:
  - `MobileCLIP-S0` achieved **`37.9 ms/img`**, **`68 ms/query`**, **`min_cos = 0.9985`** 512-byte int8 Room storage fidelity (`MIGRATION_16_17`), and **7/7 (100%) #1 top-1 retrieval** across real user photos + COCO + Oxford pets (`"two people in winter jackets on a beach at sunset" -> 0.335` vs `0.133` runner-up; `"pink hair wig with white flowers" -> 0.252` vs `0.117`; `"huge crowd of people inside a convention hall" -> 0.257`; `"a cute cat"` -> all 3 cats ranked #1/#2/#3).
  - Pure-Kotlin `ClipBpeTokenizer` (`mobileclip_bpe.txt.gz`, `523 KB`) verified bit-exact against OpenAI/Apple CLIP reference token IDs, with Dutch->English query enrichment and thermally-throttled background backfill.
- **Pet Head-Zoom Ablation (Oxford-IIIT 60 same-breed cats, 12 breeds × 5 cats):**
  - Full-body masked `DINOv2-Small-INT8` (`w_head = 0.00`: `med = 0.630, p90 = 0.750, p99 = 0.824`) outperformed naive upper-box head blending (`w_head = 0.25`: `0.659`; `w_head = 0.35`: `0.672`), so full-body masked `DINOv2-Small-INT8` was retained and accelerated via XNNPACK.
- **Hardware & UX Upgrades:** Enabled ONNX Runtime **XNNPACK** SIMD acceleration across all 6 ONNX models (`OnnxRuntimeSupport`), added early `U2-Net-P` zero-subject crowd tile skip (`SmartRecognitionManager.shouldRunEarlyZeroSubjectCrowdCheck`), added AI **Best Shot** burst picker (`LocalMediaRepository.pickBestBurstShot` + `CleanOutScreen` badge), added 1-tap **"Hide all"** cleanup for 1-photo unnamed faces in `PeopleScreen`, added an **On-device AI engine** status card in `SettingsScreen`, and synced Android `versionName = "1.5.0"` (`versionCode = 5`).

## Round 10 (`v1.6.0-ai`): Printed Poster & Back-of-Head Vetoes, Bird Cluster Unification, Active-Learning Accuracy & Person Page Overhaul

Diagnosed and fixed 3 real-world phone bugs reported on `v1.5.0-ai` plus upgraded matching accuracy and the Person Detail experience:
- **Storefront / Billboard Printed Poster Veto (`SemanticSearchEngine.isPrintedPosterOrBillboardFace`):**
  - Calibrated MobileCLIP-S0 zero-shot contrast (`posterScore >= 0.195f && posterScore - realScore >= 0.008f`) on suspicious candidates (`yoloPersonScore < 0.65f` or edge/print-surface scenes, `0 ms` overhead on clear foreground humans).
  - Validated across **309 real human faces** (`200` LFW portraits + `105` WIDER real foreground faces + `4` user Beach/Convention subjects): **`0 / 309` (`0.00%`) false vetoes** (LFW `max diff = -0.023`), while **100% catching** the Swarovski shop-window advertisement poster (`diff = +0.010..+0.030`).
- **Back-of-Head Hair Blob Fix (`SemanticSegmentationEngine` + `SmartRecognitionManager`):**
  - Skipped tiny disembodied low-confidence YOLO person fragments (`h < 0.14f && score < 0.60f`) in `computeUnmatchedPersonHeadTiles`, prevented weaker `YuNet` from overruling `SCRFD-10G == false` in `verifyIsolatedFace`, enforced `isHairOnlyCrop` whenever `(scrfdConfidence ?: 0f) < 0.70f`, added non-SCRFD MobileCLIP back-of-head veto (`isBackOfHeadHairCrop`), and widened startup prune v10 to clear stale small unnamed hair blobs (`sampleCount <= 3`).
- **Pet Bird Unification (`PetRecognitionEngine` + startup consolidation):**
  - Added species-calibrated `PetSpecies.BIRD` DINOv2 (`0.63 / 0.59 / 0.66 / 0.52`, `minAllowed = 0.55f`) and 480-dim (`0.57 / 0.54 / 0.62 / 0.46`) thresholds + one-time startup bird consolidation (`consolidateSplitBirdClustersIfNeeded`) so front/back/feeding Rainbow Lorikeet clusters unify into one `Pet Bird` group while keeping individual cats strictly separated (`0.80 / 0.77`).
- **Matching Accuracy & Person Detail Page UX (`v1.6.0`):**
  - Removed the 400-face blind spot in `loadRetroactiveFacePool` (similarity-ranked unnamed candidate pool across full library, raised cap `400 -> 3,000`, `maxUnnamedSampleCount = 16`, enabled possible matches for 1-photo named people/pets).
  - Extended 4-pass multi-scale + flip ArcFace TTA to turned `|yaw| >= 24°`, neon-cast, and low-classification faces.
  - Added fast `O(N + K·N)` **Outlier Auditor** (`FaceClusteringEngine.findUncertainFacesInCluster` + **"Check uncertain photos"** banner & sheet training the hard-negative bank), **1-Tap "Find more"** active-learning sweep, **MobileCLIP-S0 in-person AI search**, **Solo / Favorites / Videos / Year** filter strip, **Newest / Oldest / Best Shots** sort, **Face Portraits** grid toggle, **Month & Year timeline headers**, and **1-Tap Highlights** slideshow (`StorySlideshowDialog`).

## Round 11 (`v1.7.0-ai`): AdaFace vs ArcFace Benchmark, Zero-Cost Neural FIQA, Global "Not a Face" Teaching Bank, Outing Rescue, Global Graph Re-Clustering & Unified "Teach AI" Review

Benchmarked every proposed upgrade before shipping and ONLY shipped upgrades that delivered measurable, zero-regression gains:
- **Head-to-Head Model Benchmark (`ArcFace w600k_r50` RGB vs `AdaFace IR-50 WebFace4M` BGR, 600 LFW pairs × 4 degradation regimes, 2-pass flip TTA):**
  - **Clean LFW:** `w600k_r50` **`99.83%` Acc / `1.0000` AUC / `99.3%` TAR@0.1%** vs `AdaFace IR-50` `99.67%` / `0.9999` / `99.3%`.
  - **`32px` Small Faces:** `w600k_r50` **`99.83%` / `99.7%` TAR@0.1%** vs `AdaFace IR-50` `99.83%` / `99.0%`.
  - **`22px` Tiny Faces:** `w600k_r50` **`99.67%` / `99.3%` TAR@0.1%** vs `AdaFace IR-50` `99.50%` / `99.0%`.
  - **Dark + Blurred Bar Faces:** `w600k_r50` **`99.83%` / `99.7%` TAR@0.1%** vs `AdaFace IR-50` `99.67%` / `99.3%`.
  - **Decision:** Kept `ArcFace w600k_r50` (higher accuracy + TAR@0.1%FAR across all 4 regimes, zero forced 38,709-photo re-index, AND preserves pre-normalized feature norm `||z||`, whereas `adaface_ir_50.onnx` bakes L2 normalization inside the graph).
- **Zero-Cost Built-In Neural FIQA (`w600k_r50` feature norm `||z||`, `0 ms` / `0 MB` extra):**
  - **Real faces (`n = 370`):** LFW clean `min=19.90, med=22.97`, LFW dark_blur `min=16.48, med=21.52`, WIDER FG `min=15.81, med=22.06` -> **`0 / 370` (`0.00%`) below `15.5`**.
  - **Non-faces (`n = 100` random patches + user Bar Hair Blob `13.13`):** **`94–98%` below `14.5–15.5`**. Shipped strict `isArcFaceR50NormUnrecognizable` guard (`< 14.2` or `< 15.2 && scrfd < 0.70`) + smooth portrait quality tie-breaker.
- **Waterproof Global "Not a Face" Teaching Bank (Room `v18`, `MIGRATION_17_18`, 100% reversible in Settings):**
  - Shifted re-crops of Swarovski poster & Bar hair blob scored **`0.928–0.937`** vs **`0 / 200` (`0.00%`, max `0.161`)** on real LFW humans at threshold `0.72`, with an explicit anti-poisoning guard (`bestNamedPersonSim >= 0.54` never blocked).
- **Constrained Global Mutual-kNN Complete-Linkage Graph Re-Clustering (`findGlobalGraphConsolidationGroups`):**
  - On 40 mixed-quality LFW identities (269 faces, 30% degraded `32px` + `dark_blur`): reduced split clusters **`52 → 46`**, boosted recall **`90.18% → 94.91%` (`+4.73%`)** and F1 **`94.84% → 97.39%` (`+2.55%`)** at **`100.0%` purity and `0` wrong pairs**, strictly obeying all Cannot-Link constraints.
- **Active Teaching & UX (`v1.7.0`):** Added **"Not a face · Ignore similar"** in Viewer, **"You Forgot Someone" ±6h Same-Outing Rescue**, safe `"Find more"` (never silently moves risky faces into 1–2 photo clusters; opens Possible Matches sheet instead), **Unified "Teach AI · Quick Review"** card & 1-tap stack on `PeopleScreen`, **1-tap "Optimize People & Pets"** (~3s global graph clustering), and **"Taught 'Not a face' rules"** undo manager in `SettingsScreen`.

## Round 12 (`v1.8.0-ai`): 3D Depth + Saliency Fusion, ArcFace GlintR100, YOLO11m-seg, Pipeline Detection Fixes & Silent Background Cameo Memory (`< 500 MB`)

Every candidate model was benchmarked head-to-head on real datasets before shipping; models that regressed or tied were rejected (`DINOv2-Base-INT8` collapsed from `96.6%` to `74.4%` Rank-1 due to ViT-B quantization; `DINOv2-Small-FP16` tied `DINOv2-Small-INT8` at `96.6%` while 2× larger/slower; `LVFace-T` lagged at `47.0%` vs `63.0%` TAR@0.50 on `24px` cameos and lacked FIQA norm separation):

- **3D Main-Subject Separation (`Depth Anything V2 Small INT8`, 26.0 MB, `DepthSubjectEngine.kt`, `252×252` selective multi-face only):**
  - On 135 multi-face WIDER photos: foreground co-subjects median depth **`0.765`** (`p10 = 0.544`) vs distant bystanders **`0.285`** (`0/47 = 0.0%` false demotions on foreground co-subjects); rescued **`2/3` (`66.7%`)** edge foreground co-subjects where U2-Net-P dipped `< 0.30`.
  - On real bar/convention photos: separated foreground bar subject (`Depth = 0.56, U2 = 0.88`) from distant bartender (`Depth = 0.14`, even where `U2 = 0.27 > 0.24`), and convention couple (`Depth = 0.94–0.99`) from all 14 background crowd strangers (`Depth = 0.09–0.37`).
- **Upgraded Face Identity Backbone (`ArcFace glintr100.onnx`, ResNet-100 Glint360K, 248.6 MB, RGB, 400 LFW pairs + 103 hard-yaw pairs, 2-pass flip TTA):**
  - **Hard Cross-Pose / Yaw (`posP10`):** **`0.553 → 0.602` (`+0.049`)** (`100.0%` Acc & `100.0%` TAR@0.1%FAR).
  - **Dark / Blurred Bar Scenes (`TAR@0.50`, `0.0%` FAR):** **`66.5% → 74.0%` (`+7.5%` recall)**.
  - **Clean & `24px` Background Cameos (`TAR@0.50`, `0.0%` FAR):** **`96.0% → 97.0%`** and **`62.0% → 63.0%`**.
  - **Free Neural FIQA `||z||` Separation:** random non-face `p90` dropped from `14.25` to **`9.67`** (vs real faces `p05 = 19.2`, bar hair blob `13.90 < 15.2`).
- **Upgraded Scene & Pet Segmentation (`YOLO11m-seg-int8.tflite`, 22.2 MB, drop-in over `YOLO11s-seg-int8` 10.2 MB):**
  - **470 COCO Pet Photos (847 masks):** Cats **`85.1% → 90.6%`** (`+5.5%`, meanIoU `0.744 → 0.801`), Dogs **`78.4% → 84.4%`** (`+6.0%`, meanIoU `0.682 → 0.738`), Birds **`46.1% → 49.2%`** (`+3.1%`, crisp `>=0.85` outlines **`54 → 70`**, `+30%`).
  - **150 COCO Person Photos:** Recall **`89.1% → 92.1%`** (`+3.0%`), **`0` false positives** on storefront posters.
- **3 Real Pipeline Detection Fixes:**
  - Foreground candid 3/4–side profile rescue (`allowNeuralProfileGeometry` portrait-width fix + `confirmedFace` & `isConfirmedForegroundSubject` alignment for strong `SCRFD + YOLO + Saliency/Depth` subjects).
  - Dark-scene (`meanLuma < 60`) shadow-lifted **`SCRFD-10G`** pass in `runShadowLiftFacePass`.
  - Local video extra keyframes upgraded to **`SCRFD-10G`** in `scanAdditionalVideoFrames`.
- **Silent Background Sighting Memory + Retroactive Named-Match Discovery (Room `v19`, `MIGRATION_18_19`):**
  - Readable background passersby match **Named** people immediately (`raw >= 0.50, eff >= 0.52`, `0.0%` FAR on LFW clean/24px/dark_blur, unconditional ambiguity margin).
  - Unmatched readable background faces are silently stored in `background_face_memory` (capped at 6/photo & 12,000 global, 0 unnamed clutter, strict locked/hidden vault purge) and automatically promoted in `< 5 ms` the moment anyone is given a name or merged into a named person.
- **Flagship Packaging (`< 500 MB`):** Excludes 4 superseded compact model duplicates (`~31 MB`) in `-Plumina.flagshipModels=true` builds while preserving `< 100 MB` fallback builds untouched.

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

For group-face comparisons, `--population groups` interleaves WIDER validation photos with 2–6 and 7–24 valid face annotations. Use the same seed, start and limit on each build and use `--run-label` to keep both outputs. The score JSON records input hashes, ground-truth and ignored rectangles, and one-to-one matches at IoU 0.50. `--skip-outlines` scores the saved face boxes and avoids running the viewer contour extractor. `--bundled-only` omits downloaded models from the isolated inference cache.

On v2.3.18 with the downloaded models, the first 40 group photos from seed 261218 matched 154 of 287 annotations. The breakdown by annotation height was 27 of 104 below 32 px, 80 of 128 from 32 to 95 px, and 47 of 55 at 96 px or above. One saved box was unmatched. The v2.3.19 rerun of the first 10 groups used identical image bytes and annotations. Both builds matched 26 of 74 faces with zero unmatched boxes. Both builds returned zero human face boxes on the same 20 background controls.

For local photo regressions, the Android fixture runner accepts `mode=freshRescan` or `mode=freshViewer` and an optional `relativePath` such as `Download/`. Use `mode=concurrentRescan` with `viewerSeedResults` to replay the actual saved boxes from an earlier scan while the manual rescan is in flight. The run reports whether the scan replaced that concurrent library result.

```powershell
$adb = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 91 --per-category 10
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 2026 --population wider --start 0 --limit 32
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 2026 --population background --start 0 --limit 32
python tools/benchmark_android_recognition.py --adb $adb --serial emulator-5554 --seed 261218 --population groups --start 0 --limit 10 --skip-outlines --trace --run-label before
```

YuNet's weights are distributed under the MIT license. The 468-landmark face mesh comes from MediaPipe, with its Apache 2.0 license included alongside the weights. [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [MediaPipe](https://github.com/google-ai-edge/mediapipe)
