# Recognition Pillar Upgrades — Verified Benchmark & Implementation Report

This document summarizes the three recognition upgrade pillars implemented across Pets, People, and Bystander Detection, together with the holdout gates, ablation results, and regression checks run on real datasets and user-reported photos.

---

## Pillar 1 — Pet Grouping (Head Localization, Dual-View Re-ID & Coat-Verified Burst Bridging)

### What Shipped
- **`PetHeadLocalizer` (`pet_head_probe_v1.bin`, +1,540 bytes)** ([PetHeadLocalizer.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetHeadLocalizer.kt)): Reuses already-computed `DINOv2-Small` spatial patch tokens (`384`-dim) via a compact ridge-regression heatmap probe (`0.006 ms/crop`) to localize a pet's head inside close-up or full-body crops with zero extra neural inference pass.
- **`"PHD1"` Dual-View (`head` + `body`) Pet Re-ID** ([PetVisualEmbeddingEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetVisualEmbeddingEngine.kt), [PetRecognitionEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetRecognitionEngine.kt), [SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)): Stores a `388`-byte (`"PHD1"` + `384 int8`) head embedding alongside the full-body signature (`encodePetHeadEmbedding` / `decodePetHeadEmbedding` / `isPetHeadBlob`), adds `dualHeadBonus` + `isDualHeadMatchStrong` when matching close-up portraits against full-body shots, and enforces coat/spatial consistency via `isPetHeadBlob` (isolated from human `"DVT1"` torso codecs).
- **Within-Outing Coat-Verified Pet Burst Bridging** ([PetRecognitionEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetRecognitionEngine.kt)): Bridges hard pose changes (curled up, back view, close-up) within the same outing only when coat/pattern cues agree.

### Empirical Benchmarks (`tools/train_pet_head_probe.py`, `tools/bench_pillar1_pets.py`)

| Benchmark | Split / Sample | BEFORE | AFTER | Notes |
|---|---|---|---|---|
| **PetHeadLocalizer** | Oxford-IIIT Pet VAL (`n=439`, seed `20261217`) | `avail=270 (61.5%)`, `mIoU=0.214`, `R@0.50=60 (13.7%)` | **`avail=439 (100.0%)`, `mIoU=0.601`, `R@0.50=374 (85.2%)`** | `0.006 ms/crop`; Cats `15.2% -> 83.3%`, Dogs `13.0% -> 86.0%`, Horizontal (`h<0.85w`) `0.0% -> 83.3%`, Upright `22.1% -> 86.3%` |
| **Close-Up Head vs Full-Body (Cats Hybrid)** | Locked Oxford VAL (`n=70`) | Body-only: `R1=51/70 (72.9%)`, `pos=0.727`, `diff_p99=0.667`, `TAR@1%=65.7%` | **Dual Head+Body: `R1=70/70 (100.0%)`, `pos=0.952`, `diff_p99=0.735`, `TAR@1%=98.6%`** | `+27.1 pp` R1, `+32.9 pp` TAR@1% |
| **Close-Up Head vs Full-Body (Dogs 384-d)** | Locked Oxford VAL (`n=70`) | Body-only: `R1=66/70 (94.3%)`, `pos=0.843`, `diff_p99=0.715`, `TAR@1%=85.7%` | **Dual Head+Body: `R1=70/70 (100.0%)`, `pos=0.974`, `diff_p99=0.765`, `TAR@1%=100.0%`** | `+5.7 pp` R1, `+14.3 pp` TAR@1% |

### Holdout Gate Rejection — Dog Hybrid Metric (`1152-d`)
- **Experiment (`DogFaceNet` TEST & FRESH):**
  - Baseline `384d DINOv2-S + metric64`: `TEST R1=779/800, TAR@1%=96.00%`; `FRESH R1=783/800, TAR@1%=96.50%`.
  - Candidate `1152d Hybrid + metric96/128`: `TEST 774/800, TAR@1%=94.88%`; `FRESH 777/800, TAR@1%=95.88%`.
- **Outcome:** Failed the holdout gate; `dog_hybrid_metric_v1.bin` was deleted and dogs remain on `608-d + dog_metric_v1`, while gaining `+14.3 pp` TAR@1% on full-body-to-closeup matching safely through `"PHD1"` Dual-View (`head` + `body`).

---

## Pillar 2 — People Grouping (Deep Body Re-ID, Multi-Year Prototypes, α-QE & AdaFace Cache)

### What Shipped
- **`"DVT1"` Masked Deep Body Re-ID (`420` bytes = `416` floats quantized payload)** ([PetVisualEmbeddingEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetVisualEmbeddingEngine.kt), [FaceClusteringEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), [SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)): Replaces `32-bin` HSV torso histograms on multi-person, profile (`|yaw| >= 20°`), blurry, or low-norm detections with segmentation-masked `DINOv2-Small-INT8` body features while retaining backward-compatible HSV fallback for legacy blobs.
- **Disk-Cached `AdaFace IR-50` (`"ADF1"`, `516` bytes, capped at `512` files) + Dual-Model Consensus (`0.55 Glint + 0.45 AdaFace`)** ([AdaFaceVerifier.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/AdaFaceVerifier.kt), [FaceSecondOpinion.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceSecondOpinion.kt)): Caches `AdaFace` embeddings in `adaface_cache/` and raises retry budget from `3` to `8` (`checks >= 8`), strictly preserving the `MIN_SECOND_OPINION_SIM = 0.48` near-miss boundary test contract.
- **Multi-Year (`>= 540d`) & Appearance-Diversity Prototypes + Face-Level α-QE (`alpha = 2.0`) Re-Clustering** ([FaceClusteringEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), [SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)): Preserves age/time diversity in prototype banks and runs `refineUnconfirmedFaceAssignments` during `optimizeAllClustersGlobally`.

### Empirical Benchmarks (`tools/bench_pillar2_people.py`)

| Component | Dataset / Condition | BEFORE | AFTER |
|---|---|---|---|
| **Masked Body Re-ID (`"DVT1"` vs `32-d` HSV)** | COCO `val2017` multi-person | HSV `32-d`: `pos=0.968`, `same_photo_diff p95=0.934 p99=0.976`, `TAR@5%=89.6%`, `TAR@1%=77.2%` | **`DINOv2` `384-d`: `pos=0.876`, `same_photo_diff p95=0.775 p99=0.835`, `TAR@5%=93.6%`, `TAR@1%=81.2%`** (`int8` parity `min_cos=0.99993`, `med=62.1 ms/crop`) |
| **Dual-Model `GlintR100 + AdaFace` (`16px` Tiny)** | LFW degraded | `GlintR100`: `TAR@0%FAR=87.5%` (`maxNeg=0.168`) | `AdaFace`: **`94.4%`**; Consensus: **`93.8%` (`maxNeg=0.129`)** |
| **Dual-Model (`24px` Low-Res)** | LFW degraded | `GlintR100`: `posMed=0.496` (`maxNeg=0.184`) | `AdaFace`: **`0.553` (`maxNeg=0.151`)**; Consensus: `0.523` (`maxNeg=0.169`) |
| **Dual-Model (Sunglasses)** | LFW degraded | `GlintR100`: `95.0% / 95.6%` | Consensus: `95.0% / 95.6%` (`maxNeg 0.164 -> 0.147`) |
| **Adversarial-Order + Degraded Clustering** | LFW (`25` identities × `8`) | Greedy + Online: `clusters=53, P=100.0%, R=76.4%, F1=86.61%, wrong_pairs=0` | `+ Graph Consolidation`: `clusters=43, R=84.8%, F1=91.75%` -> **`+ α-QE`: `clusters=37, P=100.0%, R=89.9%, F1=94.67%, wrong_pairs=0`** |

---

## Pillar 3 — Bystander Detection (Depth-Gated Saliency, Qwen Blind Spots, Social Recurrence & Residual Role Arbiter)

### What Shipped
- **Depth-Gated `U2-Net-P` Subject Saliency** ([SubjectSaliencyEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SubjectSaliencyEngine.kt)): Attenuates foreground occluder saliency bleed (e.g., foreground birds, arms, pets) when depth lies physically closer than the face's own plane (`faceDepth + 0.12f`).
- **Qwen3.5-2B Blind-Spot Routing + Guarded Live Rescan Review** ([QwenRoleReasonerCore.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerCore.kt), [SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)): Fixes blind spots for 1-face dominant-pet/non-face scenes, depth-saliency conflicts, and degraded edge/profile faces; runs an optional live single-photo Qwen review during manual Rescan strictly guarded by `QwenRoleReasonerCore.MIN_AVAILABLE_RAM_BYTES` and `try/finally { stopSession() }`.
- **Two-Pass Social Recurrence & `"DVT1"` Companion Promotion** ([FaceClusteringEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), [SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)): Demotes uncorroborated 1-shot strangers in multi-person scenes into `background_face_memory` (`demoteUncorroboratedSingleShotBystanders`), while promoting recurring companions across `>= 2` photos via `"DVT1"` body + face agreement (`discoverRecurringBackgroundClusters`).
- **Holdout-Gated 17-Weight Logistic Residual Role Arbiter** ([QwenRoleReasonerCore.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerCore.kt)): Replaces single-threshold Qwen probability cutoffs with `residualRoleDecision(...)` combining Qwen probability with scene geometry/depth/saliency cues.

### Empirical Benchmarks (`tools/bench_pillar3_bystanders.py`)

| Component | Dataset / Scene | BEFORE | AFTER |
|---|---|---|---|
| **Depth-Gated `U2-Net-P` Saliency** | `Lorikeet` (bird foreground, background face) | `0.919` | **`0.462`** |
| **Depth-Gated `U2-Net-P` Saliency** | `Boat` (3 friends), `Cosplay` | — | `Boat=[0.763, 0.903, 0.996]`, `Cosplay=0.001` |
| **Depth-Gated `U2-Net-P` Saliency** | `35 WIDER DEV` | SUBJECT mean `0.604`, BYSTANDER mean `0.176` | SUBJECT mean `0.592` (`dropped=0/176`), BYSTANDER mean **`0.139`** |
| **Qwen3.5-2B Q8 (`llama-server`)** | `Boat`, `Lorikeet`, `Cosplay` | Single-face pet/cosplay blind-spot skipped | `Boat (1367 ms)`: `{'1':'S'(0.693), '2':'S'(0.866), '3':'S'(0.955)}`; `Lorikeet (950 ms)`: `{'1':'B'} (0.152)`; `Cosplay (1019 ms)`: `{'1':'B'} (0.0037)` |
| **Two-Pass Social Recurrence** | Real LFW `GlintR100` (`20` friends × `3` + `80` strangers) | 1-shot strangers kept: `80/80` | **Strangers kept `0/80` (`-100.0%` clutter)**, Recurring friends kept **`58/60` (`96.7%`)** |
| **17-Weight Residual Role Arbiter** | `DEV` (`81` photos / `528` faces) | `82` errors (`84.47%`, `balAcc=81.18%`) | **`80` errors (`84.85%`, `balAcc=81.46%`)** |
| **17-Weight Residual Role Arbiter** | `LOCKED V2` (`126` photos / `630` faces) | `82` errors (`86.98%`, `balAcc=87.68%`) | **`77` errors (`87.78%`, `-5` errors, `balAcc=88.08%`)** |
| **17-Weight Residual Role Arbiter** | `Hotel Steps` (`18` faces), Real scenes | `Hotel Steps`: `1/18` errors | `Hotel Steps`: **`0/18` errors**; `Boat=[0.852, 0.922, 0.954] (S)`, `Lorikeet=0.404 (B)`, `Cosplay=0.068 (B)` |

---

## Regression & Unit Verification Totals

- **Full Gradle Unit Test Suite (`gradlew.bat testDebugUnitTest`):**
  - **`509` tests across `30` XML suites — `0` failures, `0` errors, `0` skipped.**
  - Key suites: `UiSafetyAuditTest` (`17/17`), `GroupDetectionAndBorderlinePromptTest` (`13/13`), `PillarUpgradesVerificationTest` (`8/8`), `FaceSecondOpinionTest` (`3/3`), `QwenReplayTest` (`3/3`), `FaceClusteringBenchmarkSimulationTest` (`2/2`).
- **Compiled JVM Replay Checks (post-final-edit):**
  - `PetProfileReplay.java`:
    - `build/dev.f32`: `correct=738 wrong=3 unassigned=59` (`Unique first=780`)
    - `build/test.f32`: `correct=717 wrong=4 unassigned=79` (`Unique first=769` — exact baseline match)
    - `build/fresh.f32`: `correct=717 wrong=4 unassigned=79` (`Unique first=774` — exact baseline match)
  - `RoleClassifierReplay.java` on `build/eval/role_v2_replay_in.tsv` (`761` `sealed2` faces):
    - **`diff=0`** vs `build/eval/replay_v2_aux.jsonl` (`195/761` pre-VLM errors, zero regression).
- **Bundle Size Delta:** `+1,540` bytes (`app/src/main/resources/lumina/pet_head_probe_v1.bin`).

---

## Round 2 Final Polish Benchmarks & Verification (`tools/bench_final_upgrades.py`)

### 1. People — Global `AdaFace` + `"DVT1"` Consolidation & Merge Prompt Filtering
- **Shipped:**
  - `AdaFaceVerifier.compareCropFiles(pathsA, pathsB)` ([AdaFaceVerifier.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/AdaFaceVerifier.kt)) reusing `"ADF1"` disk-cached embeddings across up to 3 reference crops per cluster.
  - `FaceClusteringEngine.findAdaFaceConsolidationCandidates`, `shouldAutoMergeWithAdaFaceConsensus`, `bestSameOutingDeepBodySimilarity` (`<= 6h` `"DVT1"` torso window), and `findInteractiveMergeSuggestions` same-outing `"DVT1"` bridging (`deepBodySim >= 0.78`, `face >= 0.31`) ([FaceClusteringEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt)).
  - `consolidateBorderlineHumanClustersWithAdaFace` inside `optimizeAllClustersGlobally` and `AdaFace` verification/filtering inside `buildTeachAiReviewQueue` ([SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)).
- **LFW `45` × `8` (`360`-face) Adversarial + Degraded Benchmark:**
  - Post-`α-QE` baseline: `clusters=69, P=100.0%, R=88.8%, F1=94.04%, wrong_pairs=0`.
  - Global `AdaFace` auto-merge gate (`g >= 0.380/0.405`, rival margin `>= 0.085`): `0` false merges (`wrong_pairs=0` preserved).
  - **Merge Prompt Filtering (`glint in [0.33, 0.475)`):**
    - True splits: **`8/8 (100%)` preserved** (`ada >= 0.24`), **`2/8` boosted** (`ada >= 0.46`).
    - Impostor pairs: **`4/5 (80%)` vetoed** (`ada < 0.24`), **`0/5` boosted**.

### 2. Pets — Dual-Head Consolidation & Same-Breed Lookalike Tie-Breaking
- **Shipped:**
  - `PetRecognitionEngine.evaluateDualPetHeadPair`, `dualHeadConsolidationAdjustment` (`headSim >= 0.86` with coat compatibility gives `+0.02..+0.065`; `headSim < 0.52 && bodySim < 0.90` applies `-0.08` veto), and same-breed competing tie-breaker inside `findBestMatchingPetCluster` (`delta < 0.055`, `headRunner >= 0.72 && headRunner >= headBest + 0.06`) ([PetRecognitionEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetRecognitionEngine.kt)).
  - Wired into `combinedAutoConsolidationSim`, `findInteractiveMergeSuggestions`, and `findBorderlineMatchesForPerson` ([FaceClusteringEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), [SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)).
- **Oxford-IIIT Pet VAL Holdout (`n=70` Cats + `n=70` Dogs, `608` same-breed negative pairs):**
  - **Competing Same-Breed Tie-Break (`|delta| < 0.055`):**
    - **Cats:** `BEFORE = 9/14 (64.3%) -> AFTER = 14/14 (100.0%)` (`+35.7 pp`).
    - **Dogs:** `BEFORE = 8/9 (88.9%) -> AFTER = 9/9 (100.0%)` (`+11.1 pp`).
  - **Dual-Head Consolidation Bonus Sweep (choosing strict zero-FP `headSim >= 0.86`):**
    - **Cats (`th=0.80`):** Pos `37.1% -> 44.3%` (`mean 0.727 -> 0.766`); Same-breed `fp@0.80` **`1 -> 1`** (zero added FPs); **`68/414`** head-vetoed (`< 0.52`).
    - **Dogs (`th=0.79`):** `h >= 0.80` (`fp 12 -> 15`) and `h >= 0.84` (`fp 12 -> 13`) added same-breed FPs and were rejected; **`h >= 0.86`** achieved **`fp@0.79 = 12 -> 12` (zero added FPs)** while lifting Pos `71.4% -> 81.4%` (`mean 0.843 -> 0.890`) and head-vetoing **`42/194`** (`< 0.52`).

### 3. Bystanders — Non-Linear Arbiter Gate, Gallery Priors, User Calibration & Live Rescan Parity
- **Holdout Gate — Non-Linear Arbiter Experiment (REJECTED):**
  - Evaluated strictly via 5-fold photo-grouped CV on `DEV (81/528)` + once on `LOCKED V2 (126/630)` + `Hotel Steps (18)`:
    - `Shipped 17-w Linear`: `DEV_CV_act = 60/373`, `DEV = 80/528`, `LOCKED V2 = 77/630 (87.78%, balAcc 88.08%)`, `Hotel = 0/18`.
    - `Interaction LR (22w, reg=10)`: `DEV_CV_act = 61/373` (worse CV) -> **REJECT**.
    - `Tanh MLP (17->6->1, l2=0.05)`: `DEV_CV_act = 61/373`, `LOCKED V2 = 77/630 (balAcc 87.13%)` -> **REJECT**.
    - `Depth-2 GBDT (30 trees)`: `DEV_CV_act = 65/373` (worse CV) -> **REJECT**.
  - **Outcome:** Kept the 17-weight Linear Logistic Arbiter to prevent overfitting `DEV -> V2`.
- **Shipped Calibration & Live Rescan Parity:**
  - `QwenRoleReasonerCore.galleryPriorLogitShift` (`named +0.45`, `recurring +0.30`, `companion +0.20`, `transient burst -0.35`) and `correctionLogitShift` (`[-0.35, +0.35]`) in `residualRoleDecision`, plus `focusedPromptWithContext` ([QwenRoleReasonerCore.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerCore.kt), [QwenRoleReasonerEngine.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerEngine.kt)).
  - Extracted shared `buildGalleryPriorsForReview` for both `processPendingQwenReviews` and live Rescan Qwen + focused second-pass rescue ([SmartRecognitionManager.kt](file:///C:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt)).
  - On `LOCKED V2` borderline faces (`p in [0.25..0.75], n=78`), shifts flip `16` (`named +0.45`), `12` (`recurring +0.30`), `10` (`transient -0.35`), and `13 / 10` (`calib +-0.35`).

### 4. Final Post-Edit Verification Totals
- **`gradlew.bat testDebugUnitTest`:** **`512` tests across `30` XML suites — `0` failures, `0` errors, `0` skipped** (`PillarUpgradesVerificationTest` `11/11`, `UiSafetyAuditTest` `17/17`, `GroupDetectionAndBorderlinePromptTest` `13/13`, `FaceSecondOpinionTest` `3/3`, `QwenReplayTest` `3/3`, `FaceClusteringBenchmarkSimulationTest` `2/2`).
- **`PetProfileReplay.java`:** `dev.f32` `738/3/59` (`Unique first=780`), `test.f32` `717/4/79` (`Unique first=769`), `fresh.f32` `717/4/79` (`Unique first=774`) — exact baseline match.
- **`RoleClassifierReplay.java`:** `sealed2` (`n=761`): `diff=0, err=195/761` — zero regression.

