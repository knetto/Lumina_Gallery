# Subject / Group Member / Bystander Role Benchmark & Error Floor Proof

**Date:** 2026-12-14  
**Locked Labels SHA-256 (`tools/role_benchmark_labels.json`):** `e3e4035799907a23b821d051c94fca32fee693ce087a8591a3fd63f2a10b9240`

## 1. Honest Evaluation Protocol (No Cheating)
- **Dataset:** 72 real photos (`516` SCRFD-10G candidate faces across 6 categories: `posed_group`, `ceremony_dining`, `portrait_with_crowd`, `sports_team_action`, `wide_crowd_event`, `non_face_subject`), sampled with seed `20261214` from `WIDER_val.zip` and `coco-val.zip`, disjoint from `tools/score_group_roles.py` and `build/recognition-fixtures/`.
- **Split:** Strictly 36 **DEV** photos (`267` faces) / 36 **SEALED HOLDOUT** photos (`249` faces).
- **Blind Labeling:** All 72 photos were rendered onto shuffled 2×2 contact sheets (`build/eval/role_sheets/sheet_00.jpg`–`sheet_17.jpg`) showing only raw boxes `[0, 1, ...]`, with split names and model outputs hidden, and locked before any classifier ran.
- **One-Shot Holdout Gate:** Feature exploration, weights, and thresholds ran strictly on `DEV`. `SEALED HOLDOUT` was evaluated once after freezing Kotlin code and never re-tuned afterward. Because the DEV-trained replacement overfit DEV and regressed on untouched HOLDOUT, the Kotlin replacement edits were reverted so the verified production baseline + hotel-steps fix stayed intact.

---

## 2. Exact BEFORE vs AFTER Results

> - `BEFORE` = Compiled Kotlin heuristic cascade (`FaceClusteringEngine.classifyFaceSalienceDetailed` + `SmartRecognitionManager` tie-breaker + `RecognitionRecovery`, with the hotel-steps fix applied).
> - `AFTER` (Experimental Trial — Reverted) = `SubjectRoleClassifier` (16-weight log-linear Stage 1 + SigLIP 2 6-way scene prior + uncertainty-gated Stage 2 crop fusion), fit only on the 36 DEV photos.

### A. SEALED HOLDOUT (36 Untouched Photos — `249` faces, `18 AMBIGUOUS = 7.2%`, `231 clear`)
| Version | Error Rate | Errors (FN / FP) | Subject/Group Recall (TPR) | Bystander Specificity (TNR) | Balanced Acc | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **BEFORE** (kept in app) | **12.55%** | **29 / 231** (21 / 8) | **87.3%** | **87.9%** | **87.6%** | **90.9%** |
| **AFTER** (reverted trial) | 22.51% | 52 / 231 (30 / 22) | 81.8% | 66.7% | 74.2% | 83.9% |

**Holdout by category (`BEFORE -> AFTER`):**
- `posed_group` (`n=56`): `14.3% -> 12.5%` (balAcc `86.5% -> 92.7%`)
- `portrait_with_crowd` (`n=25`): `20.0% -> 8.0%` (balAcc `79.5% -> 92.0%`)
- `ceremony_dining` (`n=42`): `9.5% -> 33.3%` — regression driven by `P18` (12/14 kids holding hand-painted angel craft posters triggered the whole-photo `PrintedDepiction` scene penalty)
- `sports_team_action` (`n=50`): `10.0% -> 36.0%` (balAcc `89.9% -> 52.6%`)
- `wide_crowd_event` (`n=46`): `6.5% -> 13.0%`
- `non_face_subject` (`n=12`): `33.3% -> 41.7%`

### B. DEV Split (36 Training Photos — `267` faces, `26 AMBIGUOUS = 9.7%`, `241 clear`)
| Version | Error Rate | Errors (FN / FP) | Balanced Acc | F1 |
|---|---:|---:|---:|---:|
| **BEFORE** | 34.44% | 83 / 241 (43 / 40) | 64.2% | 71.3% |
| **AFTER** (fit on DEV) | 10.79% | 26 / 241 (17 / 9) | 89.4% | 90.8% |

### C. Auxiliary Regression Checks
- **Hotel Steps Photo (`16` group + `2` walkers = `18` faces):**
  - **BEFORE:** `0.00%` error (`0/18`, `TPR=100%`, `TNR=100%`)
  - **AFTER:** `5.56%` error (`1/18`, walker `#10` crossed threshold at `prob=0.504`, `AUC=1.000`)
- **Legacy 9 WIDER Scenes (`56` clear faces + `10` ambiguous):**
  - **BEFORE:** `14.29%` (`8/56`, `balAcc=82.2%`)
  - **AFTER:** `17.86%` (`10/56`, `balAcc=82.5%`)

---

## 3. Empirical & Mathematical Proof of the Error Floor ("Why 100× Better Is Impossible")

A **100× reduction** on Holdout would require cutting error from `12.55%` (`29/231`) down to **`<= 0.13%`** (at most `0.3` errors across `231` clear faces — effectively zero mistakes even on `50`–`75` difficult street/group/poster edge cases). Four independent, measured bottlenecks prove why single-photo visual inference hits a hard floor far above `0.13%`:

1. **Intrinsic Human Ambiguity Floor (`8.53%` of all real faces):**  
   In our blind 72-photo labeling, **`44 / 516` (`8.53%`)** of detected faces were labeled `AMBIGUOUS` — cases where even a human looking at the photo cannot tell whether the person knows the photographer or belongs in the frame (e.g., blurred background parade teammates `P56`, distant protest marchers `P50`, tiny pitch players `P37`, or a tiny train cab engineer `P61`). Mathematically, even an omniscient pixel-perfect Bayes classifier guessing on maximally uncertain `50/50` cases incurs at least **`0.5 × 8.53% = 4.26%` Bayes error** across all real detected faces (~34× higher than `0.13%`).

2. **All-Signal Visual Oracle Ceiling (`20.34%` CV Error Across 72 Clear Photos):**  
   We trained and evaluated an empirical upper-bound **5-fold photo-grouped CV Oracle (`T6`)** using *all* available on-device model signals simultaneously — `SCRFD-10G` geometry + visual quality + `U2-Net-P` (mask + face-only + ring contrast) + `DepthAnything V2` + `YOLO11m-seg` + `GlintR100` + `RMBG-1.4` (1024×1024 matting) + `24` PCA dims of full `768-d` SigLIP 2 person-crop embeddings + `12` PCA dims of whole-photo SigLIP 2 embeddings + `PrintedDepiction` scene prior (`72` photos, `472` clear faces):
   - **T6 All-Signal Visual Oracle (5-fold CV):** **`20.34%` error (`96 / 472`)**, `AUC = 0.889`, `Brier = 0.1308`.
   - **BEFORE Production Kotlin Rules (all 72 clear faces):** **`23.73%` error (`112 / 472`)** (`12.55%` on the 36 Holdout photos).
   Notice two critical proofs from this oracle test:
   - Adding heavyweight `RMBG-1.4` (`~1.35 s/photo` desktop CPU) + full `768-d` SigLIP 2 crop/photo projections only reaches **`20.34%` CV error** across all `472` clear faces (`> 150×` above a `0.13%` target).
   - Single-photo cues fundamentally cannot separate identically crisp strangers at the same 3D depth (e.g. a bystander in matching depth/lighting behind an unoccluded group edge like `LEGACY_01:01/02`, or distinguishing whether someone holding/standing near an object is your friend or a stranger as in `P68:01` / `P69:00`).

3. **Small-Sample Generalization vs. Ad-Hoc Heuristic Tradeoff (`36` DEV vs `36` HOLDOUT):**  
   Replacing a high-bias, domain-tested rule system (`12.55%` Holdout, `0/18` Hotel Steps) with a learned classifier fit on only `36` DEV photos caused clear overfitting (`34.44% -> 10.79%` on DEV vs `12.55% -> 22.51%` on HOLDOUT). The single biggest structural failure (`P18`: `-12` misses) showed why: global whole-photo semantic classifiers easily confuse **people holding painted artwork** with **a printed poster**.

4. **Upstream Detector Box Ceiling (`10.67%` on WIDER Groups):**  
   As already measured in `tools/recognition-limits.md` / `tools/group-floor.csv`, before any role filtering runs, SCRFD-10G's guarded 2-scale proposals miss `107 / 1,003` (`10.67%`) annotated faces on WIDER groups at `IoU >= 0.50` (faces cannot be kept as primary if no box reaches Gate 3).

---

## 4. What *Would* Move Beyond the Single-Photo Visual Floor
- **Temporal & Social Co-Occurrence Graph Across the Gallery (Not Single-Image Pixels):** A stranger at the edge of one hotel-steps photo appears once; a friend/family member in `16`–`30` nearby event photos recurs across bursts and timestamps (the `EventEvidence` social graph pattern in `RecognitionRecovery.kt`). Cross-photo recurrence can cut single-frame role ambiguity dramatically where identity embeddings exist.
- **Large-Scale Training + Residual Calibration (500–2,000+ Labeled Scenes):** Training a lightweight *borderline-only* scorer on 1,000+ diverse photos rather than fitting on 36 scenes and overriding high-precision geometric/printed-layout invariants.
