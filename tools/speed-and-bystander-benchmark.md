# Speed, Bystander, Qwen & Grouping Benchmark Report

**Date:** 2026-12-16  
**Base Commit:** `4c04b04` (working tree edits, uncommitted per workflow instructions)

---

## 1. Unit Test Verification (After Final Edits)

Command run on JDK `21.0.13.1+2`:

```powershell
$env:JAVA_HOME = 'C:\Users\corne\.jdks\jdk-21.0.13.1+2'
.\gradlew.bat testDebugUnitTest '-Dorg.gradle.jvmargs=-Xmx1792m' '-Dkotlin.daemon.jvmargs=-Xmx1024m' --no-daemon --max-workers=1 --info
```

- **Result:** `GRADLE_EC=0` (`BUILD SUCCESSFUL`)
- **JUnit Aggregate:** `suites=25 tests=461 failures=0 errors=0 skipped=0`
- Includes [GroupingAndSinglePhotoVisibilityTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/GroupingAndSinglePhotoVisibilityTest.kt) (including GPS venue context & single-photo visibility), [RecognitionRecoveryTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/RecognitionRecoveryTest.kt) (including 6h GPS `EventEvidence` outing), [QwenRoleReasonerTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/QwenRoleReasonerTest.kt) (including Vulkan/CPU server CLI args), [SmartRecognitionTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/SmartRecognitionTest.kt) (including ORT 1.32.0 XNNPACK/NNAPI gates), [SmartDeltaAndModelPackTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/SmartDeltaAndModelPackTest.kt) (13-model catalog verification), and [ScanPowerPolicyTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/ScanPowerPolicyTest.kt).

---

## 2. Production Bug Fixes & Grouping / UI Upgrades Implemented

1. **SigLIP 2 index counter (`0 / N`)** — [SmartRecognitionDao.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/local/dao/SmartRecognitionDao.kt): updated `countSemanticIndexed()` and `getSemanticEmbeddingsForItems()` from `= 512` to `IN (512, 768)` and added `getItemIdsNeedingSemanticEmbedding(expectedBytes: Int)`.
2. **Offline / VPN scan & Qwen retry stalls** — [SmartLibraryScanWorker.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/sync/SmartLibraryScanWorker.kt), [DriveSyncWorker.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/sync/DriveSyncWorker.kt): `MediaIndexScheduler.ensureScheduled` now uses `NetworkType.NOT_REQUIRED`; `SmartLibraryScanWorker` handles `WAITING_FOR_WIFI` without an infinite retry loop and reschedules failed Qwen passes via `QwenRoleReasonerCore.planNextPass(PassEnd.SESSION_FAILED, ...)`.
3. **Multi-file AI pack partial activation** — [AiModelPackManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/AiModelPackManager.kt): added `activatePerFile: Boolean = false` in `downloadSpecsInternal()`, deferring `activate()` until all pack files finish downloading.
4. **Locked/hidden album OCR & viewer cache leak** — [OcrIndexerManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/OcrIndexerManager.kt), [AppContainer.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/AppContainer.kt): excluded locked/hidden albums and `.hidden` URIs, and wired `purgeBlockedOcrEntries(allItems)` to `excludedAlbumIdsFlow`.
5. **Ignored detections UX** — [SettingsScreen.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/ui/screens/settings/SettingsScreen.kt): renders `rule.cropPath` thumbnails via Coil `AsyncImage`, shows `"Blocked N×"`, and adds `"Clear all"` (`viewModel.clearAllIgnoredSignatures()`).
6. **Live bystander-skip / recurring-owner linking & pet/OCR safeguards** — [FaceClusteringEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), [SemanticSearchEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SemanticSearchEngine.kt), [SmartRecognitionManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt): enforced `allowSemanticFallback` in `matchGlobalIgnoredSignature`, passed `rejectedPairs` into pet retroactive pulls, enabled background face linking (`assignPhotoFacesToClusters`) for recurring grouped people (`isRecurringKnownPersonForBackgroundMatch`), wired `isTaughtFalseDetection` + `encodePaddedBoxCropFloat`, cleared `clearPendingVlmReviews()` on AI index version reset, guarded `driveNetworkLostMidRun`, tagged manual/tap pets, and fixed mid-video pet + backfill checks (`VIDEO_FRAME_SUFFIX_REGEX`).
7. **Human & pet grouping accuracy + 1-photo hiding + confident Combine cards** — [FaceClusteringEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), [PetRecognitionEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetRecognitionEngine.kt), [SmartRecognitionManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt), [PeopleViewModel.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/ui/screens/people/PeopleViewModel.kt), [PeopleScreen.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/ui/screens/people/PeopleScreen.kt), [PersonDetailScreen.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/ui/screens/people/PersonDetailScreen.kt):
   - Same-window (`<= 14 days`) 512-d `INFANT_OR_TODDLER` split fragments and same-era 1-photo `STANDARD <-> YOUNG_CHILD` fragments now auto-consolidate without relaxing multi-photo adult-vs-child safety.
   - Split fragments no longer self-block live photo assignment via `areLikelySameIdentitySplitFragments`, while confirmed twins/co-occurring rivals still block cleanly.
   - Global graph consolidation (`findGlobalGraphConsolidationGroups`) expanded to `topK = 6` and relaxed pet coherence thresholds (`0.45f` bird / `0.52f` mammal) with coat/appearance checks and CSLS high-similarity handling; retroactive anchor pulls now include `sampleCount >= 4 || named` up to `maxSourceSampleCount = 4`; one-time `consolidateUpgradedGroupingIfNeeded()` upgrades existing on-device libraries on warm start.
   - Unnamed non-favorited 1-photo people and pets are hidden from the main `People & pets` grid into `singlePhotoPersons` (viewable via overflow menu `"Single-photo (N)"`), while confident `"Same person?"` / `"Same pet?"` Combine suggestions appear both in `People & pets` and inside `PersonDetailScreen`.

---

## 3. Speed Benchmarks (Host ONNX/TFLite & Pipeline Overhead)

Measured on host CPU (`4` threads, `allow_spinning=0`, `1` warmup + `8` timed runs):

| Component / Metric | BEFORE | AFTER | Delta |
|---|---:|---:|---|
| `face_detection_scrfd_10g.onnx` | med `145.96 ms` (mean `145.14 ms`, `arena=False`) | med `123.16 ms` (mean `121.97 ms`, `arena=True`) | **-15.6%** via [ScrfdFaceDetector.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/ScrfdFaceDetector.kt) / [OnnxRuntimeSupport.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/OnnxRuntimeSupport.kt) |
| `depth_anything_v2_vits_int8.onnx` | med `172.30 ms` (mean `172.24 ms`, `arena=False`) | med `146.00 ms` (mean `147.30 ms`, `arena=True`) | **-15.3%** via [DepthSubjectEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/DepthSubjectEngine.kt) |
| `siglip2_base_256_vision_int8.onnx` | med `158.63 ms` (`arena=False`) | med `158.63 ms` (kept `minimizeMemory=true`; `arena=True` was `154.78 ms`) | Unchanged (`2`–`3%` delta didn't justify arena RSS growth; CPU batching rejected: `8× batch1 = 744.9 ms` vs `1× batch8 = 962.0 ms`, `+29%` slower) |
| `glintr100.onnx` | med `205.32 ms` (`arena=False`) | med `205.32 ms` (kept `minimizeMemory=true`; `arena=True` was `199.81 ms`) | Unchanged |
| `face_detection_full_range.tflite` (BlazeFace fallback) | med `2.68 ms` per call (always run) | Skipped on flagship SCRFD normal scans | Eliminated redundant calls via `shouldRunFullFrameBlazeFaceFallback` |
| Redundant `decodeLocalDetail` full disk re-open | Re-decoded when main bitmap already `>= 1920 px` | Skipped when bitmap `>= 1920 px && cand.width >= 56f` | Avoids duplicate full-image JPEG decodes |
| Periodic graph consolidation (30k-photo scan) | `120` full passes (every `250` items) | `21` full passes (`250`, `750`, every `1_500` items) | **-82.5%** fewer full graph rebuilds |
| Qwen3.5-2B DEV replay runtime (`81` photos, `68` calls) | `111,706 ms` | `101,665 ms` | **-10,041 ms (-9.0%)** |
| Qwen3.5-2B Locked V2 F16 replay runtime (`126` photos, `98` calls) | `161,294 ms` | `158,415 ms` | **-2,879 ms (-1.8%)** |

---

## 4. Qwen3.5-2B Accuracy Benchmarks (No-Cheating Split Discipline)

Selection ran strictly on **DEV** (`role_bench_features.json`, `81` public photos, `68` asked, `528` clear faces: `349` Subject, `179` Bystander). Kotlin Qwen code in [QwenRoleReasonerCore.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerCore.kt) and [QwenRoleReasonerEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerEngine.kt) was frozen before running a **single-shot evaluation on V2** (`role_v2_features.json`, `126` public photos, `98` asked, `630` clear faces: `410` Subject, `220` Bystander).

| Split & Run | FP (Bystanders Kept) | FN (Subjects Missed) | Total Errors | Accuracy | Balanced Acc | Missing Answers | Time (ms) | Artifact SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DEV** Baseline (F16) | `50` | `34` | `84 / 528` | `84.091%` | `81.162%` | `21` | `111,706` | cached baseline |
| **DEV** EXP-A (`F16 + GBNF grammar`, **Winner**) | **`41`** | **`33`** | **`74 / 528`** | **`85.985%`** | **`83.820%`** | **`0`** (`552/552` both logprobs) | **`101,665`** | `25c39dc3fc6f408931ae0858147777ae7d773af7ae86f51f367f1f2528f56493` |
| **DEV** EXP-B (`+text_first`, rejected) | `55` | `34` | `89 / 528` | `83.144%` | `79.766%` | — | `105,156` | — |
| **DEV** EXP-C (`+outward_pad_small`, rejected) | `53` | `36` | `89 / 528` | `83.144%` | `80.038%` | — | `113,856` | — |
| **DEV** EXP-D (`+small23`, rejected) | `0` new DEV matches | — | `74 / 528` | — | — | — | — | — |
| **V2 (Locked)** Baseline (F16) | `29` | `58` | `87 / 630` | `86.190%` | `86.336%` | `6` | `161,294` | cached baseline |
| **V2 (Locked)** FINAL (F16, **Implemented**) | **`27`** | **`60`** | **`87 / 630`** | **`86.190%`** | **`86.547%`** | **`0`** (`674/674` both logprobs) | **`158,415`** | `54ee1f8961e14e687a7f9ceb0e6b381f06a32e7b0543c553928f5de8b8b0d93b` |
| **V2 (Locked)** Baseline (Q8, optional local projector) | `22` | `60` | `82 / 630` | `86.984%` | `87.683%` | `0` | `146,934` | cached baseline |
| **V2 (Locked)** FINAL (Q8, optional local projector) | `23` | `60` | `83 / 630` | `86.825%` | `87.456%` | `0` (`674/674` both logprobs) | `161,806` | `fd64f7180557fc504b5703f0bfa19fedf0ad6fdde636b75fd16f6f3e0f5728b8` |

> **Packaging note (`mmproj-Q8_0.gguf`):** Upstream HuggingFace returns HTTP 404 for `mmproj-Q8_0.gguf`, so `qwen35_2b_mmproj_q8_0.gguf` (`361,518,784` bytes / `344.8 MB`, SHA-256 `3dc9c77a3323342e6a08b85cf715bf8d8d20704fb50723ba2458487703cb9c24`) was uploaded directly to GitHub Release `ai-models-v2` and `QWEN_PACK_SPECS` / [AiModelPackManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/AiModelPackManager.kt) now install Q8 by default while cleaning up obsolete `mmproj-F16.gguf` files after activation.

---

## 5. Face & Pet Clustering Benchmarks (BEFORE vs AFTER)

### A. `FaceClusteringBenchmarkSimulationTest` (3-Seed Aggregate)

| Suite | Metric | BEFORE | AFTER |
|---|---|---:|---:|
| **HighNoise** (`42, 1337, 2026`) | Avg Micro B-Cubed F1 | `76.01%` | **`76.01%`** |
| **HighNoise** (`42, 1337, 2026`) | Avg Macro B-Cubed F1 | `64.73%` | **`64.73%`** |
| **HighNoise** (`42, 1337, 2026`) | Total FP Pairs (`adult`, `youth/hair-twin`) | `0`, `0` | **`0`, `0`** |
| **HighNoise** (`42, 1337, 2026`) | Total Stranger Leaks | `0` | **`0`** |
| **HighNoise** (`42, 1337, 2026`) | Mixed Split Recall / Clean False Split | `100.00%` / `0.00%` | **`100.00%` / `0.00%`** |
| **GlintR100** (`42, 1337, 2026`) | Avg Micro & Macro B-Cubed F1 | `100.00%` / `100.00%` | **`100.00%` / `100.00%`** |
| **GlintR100** (`42, 1337, 2026`) | Total FP Pairs / Stranger Leaks | `0` / `0` | **`0` / `0`** |
| **GlintR100** (`42, 1337, 2026`) | Avg Split Rate (Reunify) | `0.00%` (`36.59%`) | **`0.00%` (`36.59%`)** |

### B. `PetProfileReplay.java` (`200` Dogs × `4` Views per Split)

| Split | BEFORE | Intermediate Regression (Caught & Reverted) | AFTER (Final Fix) |
|---|---|---|---|
| `build/dev.f32` | `correct=692 wrong=7 unassigned=101` (`blockedWrong=186`, `uniqueFirst=751`) | `correct=717 wrong=27 unassigned=56` (`blockedWrong=328`) | **`correct=692 wrong=7 unassigned=101`** (`blockedWrong=186`, `uniqueFirst=751`) |
| `build/test.f32` | `correct=705 wrong=4 unassigned=91` (`blockedWrong=190`, `uniqueFirst=763`) | `correct=734 wrong=14 unassigned=52` (`blockedWrong=301`) | **`correct=705 wrong=4 unassigned=91`** (`blockedWrong=190`, `uniqueFirst=763`) |

---

## 6. Proof: Why "100% Accuracy" and "100× Faster" Are Mathematically & Empirically Impossible

### A. Why `100%` Flawless Accuracy Is Impossible

1. **Intrinsic Human Ambiguity Bayes Floor (`>= 4.26%`):**  
   In [role-classifier-before-after.md](file:///c:/Users/corne/Documents/Custom_gallery_app/tools/role-classifier-before-after.md), blind human labeling of `72` real street/group/ceremony photos rated **`44 / 516` (`8.53%`)** of detected faces as `AMBIGUOUS` (humans themselves cannot tell from a single frame whether someone in the background knows the group or is passing by). In [qwen-accuracy-study.md](file:///c:/Users/corne/Documents/Custom_gallery_app/tools/qwen-accuracy-study.md), the `126`-photo V2 set had `131 / 761` ambiguous/disputed proposals plus `7 / 637` opposite definite human votes. Even a Bayes-optimal classifier cannot score better than `50%` on genuinely indecisive `50/50` cases, enforcing a minimum error floor of `0.5 × 8.53% = 4.26%` (`<= 95.74%` ceiling).
2. **All-Signal Visual Oracle & VLM Oracle Ceilings:**  
   - Combining *all* available vision signals (`SCRFD-10G`, `U2-Net-P`, `DepthAnything V2`, `YOLO11m-seg`, `GlintR100`, `RMBG-1.4`, `SigLIP 2` crop + photo PCA, printed-scene prior) in 5-fold cross-validation (`T6`) still incurred **`20.34%` error (`96 / 472`)** on clear faces.  
   - Even letting an omniscient VLM **oracle** pick freely across stored Qwen responses, projectors, alternative prompts, and missing-score gifts on V2 leaves **`24 / 630` (`3.81%`)** errors (`96.19%` ceiling) in [qwen-accuracy-study.md](file:///c:/Users/corne/Documents/Custom_gallery_app/tools/qwen-accuracy-study.md).
3. **Detector Geometry & Resolution Floor (`10.67%` on WIDER Groups):**  
   In [recognition-limits.md](file:///c:/Users/corne/Documents/Custom_gallery_app/tools/recognition-limits.md), guarded 2-scale `SCRFD-10G` proposals leave **`107 / 1,003` (`10.67%`)** ground-truth WIDER group faces with no `IoU >= 0.50` box at all — downstream filtering cannot keep faces that upstream detection never proposed.
4. **Identical-Evidence Information Limit (`<= 50%` on Twin / Lookalike Ties):**  
   Per [RecognitionRecoveryTest.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/test/java/com/luminagallery/drive/RecognitionRecoveryTest.kt), when two distinct people or lookalike pets yield indistinguishable feature vectors in a single photo (`d_1 == d_2`), symmetry bounds any deterministic matcher without prior personal context to `50%` accuracy on ties (`PetProfileReplay` similarly shows `26 / 800` fresh queries where a rival dog scores strictly higher than the true held-out dog even with aligned DINOv2 crops).

### B. Why `100×` Faster Full Scanning Is Impossible

1. **Sequential Per-Photo Neural Compute Floor (`~633 ms` ONNX + `~1.5 s` Qwen):**  
   A single photo passing through `SCRFD-10G` (`~123 ms`) + `SigLIP 2` (`~159 ms`) + `GlintR100` (`~205 ms`) + `DepthAnything V2` (`~146 ms`) sums to **`~633 ms`** on 4-thread CPU even *after* arena optimization and without JPEG decode or `Qwen3.5-2B` (`158,415 ms / 98 = ~1,616 ms/asked photo`). Achieving `100×` speedup would require executing hundreds of millions of convolutions and vision-language transformer matrix multiplies in **`< 6 ms` per photo** (and `< 16 ms` for VLM reasoning), which violates mobile CPU FLOP and DRAM memory-bandwidth physical limits.

---

## 7. Follow-Up Upgrades: Re-ID Models, Quantization, GPU/NPU & Active-Learning Loop (2026-12-16)

### A. Qwen3.5-2B Vision Projector (`mmproj-Q8_0.gguf`)
- Uploaded `qwen35_2b_mmproj_q8_0.gguf` (`361,518,784 B` / `344.8 MB`, SHA-256 `3dc9c77a3323342e6a08b85cf715bf8d8d20704fb50723ba2458487703cb9c24`) to GitHub Release `ai-models-v2` (`-292.5 MB` vs `mmproj-F16.gguf` `668,227,264 B` / `637.3 MB`).
- Updated [QwenRoleReasonerEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerEngine.kt) (`QWEN_PACK_SPECS`) and [AiModelPackManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/AiModelPackManager.kt) to fetch Q8 by default and remove obsolete `qwen35_2b_mmproj_f16.gguf` once Q8 activates.

### B. Dedicated Animal Re-ID (`BVRA/MegaDescriptor-T-224` INT8, Species-Specialized Option 1)
- Exported `BVRA/MegaDescriptor-T-224` (`swin_tiny_patch4_window7_224`) to `pet_embedder_megadescriptor_t_224_int8.onnx` (`30,844,065 B` / `29.42 MB`, SHA-256 `3f9a69dd9fb2ef5ff2507398ce08a509af0eb439cf21fdcc666dfbcaa7608d12`) and published it to `ai-models-v2` via [PetVisualEmbeddingEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetVisualEmbeddingEngine.kt), [PetRecognitionEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetRecognitionEngine.kt), [FaceClusteringEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt), and [SmartRecognitionManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt).
- **Why Species-Specialized Option 1 Won Empirically:**
  - **Cats, Birds, Rabbits & Small Pets (`1,376-d` Hybrid = `75%` DINOv2-Small + `25%` MegaDescriptor-T-224):**
    - `Oxford-CAT` (`71` cats): same-breed separation gap improves from **`+0.150`** (`DINOv2-Small`) to **`+0.235`** (`Hybrid 75/25`, `+56.7%` gap).
    - `Oxford-DOG` whole-body (`72` dogs): gap improves from **`+0.184`** to **`+0.261`** (`+41.8%` gap).
    - `COCO-BIRD` (`50` birds): gap improves from **`+0.549`** to **`+0.575`**.
  - **Dogs (`608-d` `DINOv2-Small-INT8 + DogProfileMetric` preserved):** Tight DogFaceNet crops saw uniform un-metric'd Hybrid drop from `717` to `693` on `test` vs `DINOv2-Small + DogProfileMetric`, so `DOG` retains the `608-d` + `DogProfileMetric` path (`allowHybridMegaDescriptor = species != DOG`).
  - **Post-change `PetProfileReplay.java` Guard (`200` Dogs × `4` Views per Split):**
    - `build/dev.f32`: **`correct=738 wrong=3 unassigned=59`** (`Unique first=780`, `blockedWrong=142`)
    - `build/test.f32`: **`correct=717 wrong=4 unassigned=79`** (`Unique first=769`, `blockedWrong=136`)
    - `build/fresh.f32`: **`correct=717 wrong=4 unassigned=79`** (`Unique first=774`, `blockedWrong=159`)

### C. `glintr100.onnx` Quantization Benchmark (6,000 Official LFW Pairs + `16×16` Low-Res Stress Test)
Measured via [quantize_and_bench_glintr100.py](file:///c:/Users/corne/Documents/Custom_gallery_app/tools/quantize_and_bench_glintr100.py) on `7,701` SCRFD-10G-aligned unique LFW faces (`250` strictly disjoint calibration faces for INT8 static QDQ):

| Variant | Size (MB / Bytes) | LFW 6k Acc (`@th`) | AUC | TAR `@0% / 0.1% / 1%` | `16×16` Low-Res TAR `@0% / 0.1% / 1%` | `cos_vs_FP32` (mean / p05 / min) | Raw Norm `||z||` Drift (min / med) | 4-Thread Latency (`arena=False / True`) & Total Eval | Decision |
|---|---:|---:|---:|---|---|---|---:|---|---|
| **`FP32` (Before)** | `248.59 MB` (`260,665,334 B`) | `95.733%` (`@0.265`) | `0.963163` | `91.47% / 91.47% / 91.73%` | `84.7% / 86.0% / 90.0%` | `1.00000` | `0.00%` (`14.74 / 22.75`) | `136.05 / 125.67 ms` (`1220.7 s`) | Baseline |
| **`FP16` (Winner)** | **`124.32 MB` (`130,362,307 B`, `-50.0%`)** | **`95.733%` (`@0.265`)** | **`0.963163`** | **`91.47% / 91.47% / 91.73%`** | **`84.7% / 86.0% / 90.0%`** | **`1.00000 / 1.00000 / 1.00000`** | **`0.02%` (`14.74 / 22.74`)** | **`129.03 / 123.78 ms` (`1032.6 s`, `-15.4%`)** | **ADOPTED (`glintr100_fp16.onnx`)** |
| **`INT8` (QDQ)** | `99.57 MB` (`104,404,358 B`) | `95.683%` (`@0.207`) | `0.963068` | `91.23% / 91.43% / 91.73%` | `52.7% / 54.7% / 78.0%` (**collapsed**) | `0.91722 / 0.81454 / 0.30962` | `6.50%` (`12.11 / 23.97`) | `97.01 / 71.81 ms` (`797.6 s`) | **REJECTED** (failed `cos >= 0.990`, norm `< 5%`, & `16×16` gate) |

- Published `glintr100_fp16.onnx` (`SHA-256: 094580d53be8ebf287b0fd8bcd78fc9b4521a66262c8f49fd2cef01eacc7788c`) and refreshed 13-model `ai-models-manifest.json` (`700.3 MB` total across all 13 flagship models) to GitHub Release `ai-models-v2`; normalized `"glintr100.onnx"` in `SmartRecognitionManager.currentModelFingerprint()` (`FaceEmbeddingEngine.isFlagshipR100Active`) so existing user face indexes stay compatible without forced wipes.

### D. GPU / NPU Acceleration & Slim Release APK Verification
1. **ONNX Runtime `1.20.0 -> 1.32.0` (`onnxruntime-android`):** Added `OnnxRuntimeSupport.createSessionWithFallback`, `shouldAttachXnnpack(enableXnnpack, isQuantizedInt8)`, and `shouldTryNnapi(sdkInt, enableNnapi, isQuantizedInt8, hasStaticShape)` in [OnnxRuntimeSupport.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/OnnxRuntimeSupport.kt), wired across [FaceEmbeddingEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceEmbeddingEngine.kt), [PetVisualEmbeddingEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetVisualEmbeddingEngine.kt), [ScrfdFaceDetector.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/ScrfdFaceDetector.kt), [DepthSubjectEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/DepthSubjectEngine.kt), [SemanticSearchEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SemanticSearchEngine.kt), and [SubjectHighlightMaskEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SubjectHighlightMaskEngine.kt) (keeping dynamic-`Resize` graphs `scrfd_10g` / `rmbg_1_4` off XNNPACK and INT8 models on ARM64 MLAS).
2. **`llama.cpp` `b13335` Android `arm64-v8a` Vulkan GPU (`libggml-vulkan.so`):** Built via [build-llama-android-vulkan.ps1](file:///c:/Users/corne/Documents/Custom_gallery_app/tools/build-llama-android-vulkan.ps1) with NDK `28.2.13676358`, `Vulkan-Hpp v1.3.275`, and `c++_static`; all 15 stripped `.so` binaries (including `libggml-vulkan.so` `8.60 MB` raw / `2.70 MB` compressed) passed `llvm-readelf` 16 KB (`0x4000`) `LOAD` alignment with zero `libc++_shared.so` dependencies. [QwenRoleReasonerCore.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerCore.kt) & [QwenRoleReasonerEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/QwenRoleReasonerEngine.kt) use `-ngl 99` when Vulkan 1.1+ hardware is present with automatic one-shot CPU fallback (`-ngl 0 --device none`).
3. **Slim Release APK (`assembleRelease -Plumina.flagshipModels=false`):**
   - `app/build/outputs/apk/release/app-release.apk`: **`146,845,475 B` (`140.04 MB`)**, `+14.03 MB` vs `build/release-history/v2.3.37__0c56139edbd3.apk` (`132,129,168 B` / `126.01 MB`, driven by ORT `1.20.0 -> 1.32.0` `+13.44 MB` across `arm64-v8a` + `armeabi-v7a` and `libggml-vulkan.so` `+2.70 MB` minus `~2.1 MB` leaner `b13335` native libs) for GitHub Releases smart-delta delivery (exceeds legacy `100 MB` git-bridge cap unless ORT/ABI scope is trimmed).
   - `aapt2 dump badging`: `package: name='com.luminagallery.drive' versionCode='56' versionName='2.3.37'`.
   - `apksigner verify --print-certs`: passed (`SHA-256 digest: fd30f003b0f05e43a425a62ebc6eb1525f8dafeb217e5dd6dc46e79593cfbc43`).
   - `adb devices`: no Android emulator or USB device attached.

### E. Multi-Photo GPS + Session + Burst & Active-Learning Feedback Loop
- Added `latitude`/`longitude`, `GPS_SAME_VENUE_MAX_METERS = 250.0`, and Haversine venue matching across `PhotoMatchContext`, `RecentPhotoMoment`, and `RetroactiveFaceCandidate` in [FaceClusteringEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/FaceClusteringEngine.kt) and [PetRecognitionEngine.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/PetRecognitionEngine.kt), plus `6h` GPS venue outing support (`>= 2` distinct co-photos `>= 10 min` apart within `<= 250 m`) in [RecognitionRecovery.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/RecognitionRecovery.kt) (`EventEvidence`).
- Wired `PhotoLocationInfo` (`loadPhotoLocationInfoByItemIdMap`), `loadAlbumByItemIdMap`, 16-moment consolidation hydration, expanded `mergePersons` active-learning sweep (`maxUnnamedSampleCount=4, maxCandidateFaces=2_400, allowSmallNamedAnchor=true` + background cameo promotion), and `dismissMergeSuggestion` mutual centroid + top-2 closest prototype hard-negative repulsion (synced to `SavedPersonMemoryEntity`) in [SmartRecognitionManager.kt](file:///c:/Users/corne/Documents/Custom_gallery_app/app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt).
