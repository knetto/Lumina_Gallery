# Recognition replay results

These are local component checks. They do not measure an end-to-end phone scan. The baseline uses the same cached inputs and replay code with the preceding grouping implementation.

## Latest dog metric, household safeguard, and bystander updates

`DogProfileMetric` now uses a Rank-128 mean-centered regularized within-dog scatter projection trained on all 581 DogFaceNet identities (`2,762` images) strictly disjoint from `test`, `fresh`, `unseen`, `holdout`, and Android fixture exclusions (`tools/train_dog_metric.py`). `DogProfileMetric.Neighbours` also excludes eligible high-similarity fragments (`>= 0.75`) beyond the top three when a single dog forms at least 25% of the gallery so fragmented household pets do not inflate their own background density.

Each DogFaceNet cohort contains 200 distinct dogs with four images each, replayed in three sequential scan orders (600 dog trials / 2,400 photos / 3,600 true pairs per cohort). `Holdout` was strictly sealed during metric selection and evaluated once after locking weights.

| Cohort | Pair precision (prev → new) | Pair recall (prev → new) | Pair F1 (prev → new) | Photos in unmixed groups | Complete identities |
|---|---:|---:|---:|---:|---:|
| Test | 94.08% → 94.12% | 84.69% → 86.22% | 89.14% → 90.00% | 86.46% → 87.33% | 414 → 430 of 600 |
| Fresh | 97.55% → 95.41% | 86.42% → 88.42% | 91.65% → 91.78% | 90.75% → 89.12% | 456 → 468 of 600 |
| Unseen | 91.57% → 94.31% | 81.42% → 81.94% | 86.19% → 87.69% | 81.92% → 84.00% | 406 → 418 of 600 |
| Held out (sealed) | 94.66% → 96.73% | 86.72% → 85.42% | 90.52% → 90.72% | 87.58% → 89.17% | 454 → 451 of 600 |
| **All 4 pooled** | **94.46% → 95.15%** | **84.81% → 85.50%** | **89.37% → 90.07%** | **86.68% → 87.41%** | **1,730 → 1,767 of 2,400** |

On the sealed held-out cohort, wrong pairings dropped 40.9% (`176 → 104`; note `48` of the remaining `104` come from one duplicate identity pair `409 == 703` in the public DogFaceNet dataset itself). In the pre-split recovery test (`split211`), sealed holdout reached `97.39%` pair precision (`88` wrong pairs), `91.31%` recall (`3,287/3,600`), `93.25%` unmixed photos, and `505/600` complete identities (`+18` complete identities across `test`/`fresh`/`unseen`).

On bystander/role classification, recognizing standing full-body landscape subjects (`matchedPersonHeight >= 0.50`, `yolo >= 0.82`, `saliency >= 0.68`, `depth >= 0.44`) in `isAnonymousCrowdScene` / `intentionalForegroundInCrowd` restored the full-body group regression with zero bystander false positives:
- **Role holdout** (`231` clear faces): `185/231 (80.09%) → 201/231 (87.01%)` (`+15` group members, `+1` main subject, `60/66` bystanders unchanged).
- **Role auxiliary** (`74` clear faces): `57/74 (77.03%) → 62/74 (83.78%)` (`hotel_steps` stays `18/18 = 100%`, `legacy9` `39/56 → 44/56`).
- **Role dev** (`241` clear faces): `184/241 (76.35%)` unchanged (`107/135` group members, `11/11` main subjects, `66/95` bystanders).
- **Role sealed2 (`role_v2`, `630` clear faces)**: Pass-1 `483/630 (76.67%)` unchanged; adding the symmetric full-body signal-contradiction guard to `QwenRoleReasonerCore.classifyFaceGate` cut cached Qwen F16 replay errors from `90/630` to `86/630` (`FP=29, FN=57`, zero added false positives).

## First round of grouping changes

Each replay scans the same inputs in three shuffled orders, then runs up to four graph passes. Counts are pooled across those orders. The table uses sequential scans. The separate pre-split recovery scenario is excluded.

| Dataset | Pair precision before → after | Pair recall before → after | Photos grouped after | Photos in unmixed groups after | Complete identities after |
|---|---:|---:|---:|---:|---:|
| Difficult face views, AdaFace IR101 | 100% → 100% | 99.39% → 99.39% | 99.65% | 99.65% | 450/459 |
| Clean face views (`center`), AdaFace IR101 | — → 100% | — → 99.63% | 99.81% | 99.81% | 453/459 |
| Tiny 20px face probes (`small`), AdaFace IR101 | — → 100% | — → 98.18% | 99.18% | 99.18% | 431/459 |
| Diverse face views, AdaFace IR101 | — → 100% | — → 95.88% | 97.95% | 97.95% | 404/459 |
| DogFaceNet test, body only | 55.82% → 94.12% | 75.81% → 86.22% | 92.63% | 87.33% | 430/600 |
| Oxford cats, generated views | 30.05% → 96.43% | 99.88% → 100% | 100% | 97.22% | 420/432 |

Pair precision measures the share of grouped photo pairs that belong together. Pair recall measures the share of all true pairs the app grouped. Grouped photos belong to groups of at least two. The unmixed column excludes every photo in a group containing another identity. Complete identities require every view in one unmixed group. A wrong merge involving two large groups affects many pairs.

The face replay starts with 1,058 saved face embeddings for 153 people in two cohorts. The dog test uses 200 dogs with four views each, without head, coat or spatial features. The cat replay uses 144 source images with four edited variants each, so it cannot establish accuracy across different real photos of the same cat (multi-pose real cats with agreeing coat color and strong dual-head confirmation `>= 0.86` are verified separately by unit test).

## Detection and bystanders

On 400 shuffled WIDER validation photos, 119 qualified for the group detail pass. At IoU ≥ 0.5 and confidence ≥ 0.62, the old merge found 2,160 of 4,455 labeled faces with 36 false positives. The new merge found 2,365 with 50 false positives. Precision changed from 98.36% to 97.93% and recall from 48.48% to 53.09%. Restricting the denominator to faces at least 32 pixels tall gives 1,429/1,677 recall (85.21%, versus an 86.58% raw `@0.62` anchor ceiling before NMS). These figures cover the two SCRFD scales and their merge. Android retries, ML Kit and contour checks are outside the replay.

## Reproduction

Compile the Java replay tools against the debug Kotlin classes and Kotlin standard library. Include the compiled tools and app resources on the runtime classpath so the dog metric loads. Use the existing local benchmark inputs from the project root.

```powershell
python tools/train_dog_metric.py
java -cp $classpath FaceBackboneReplay build/backbones/hard ada101fp16@4 glint
java -cp $classpath PetConsolidationReplay dogs build/test.f32 false
java -cp $classpath PetConsolidationReplay dogs build/fresh.f32 false
python tools/benchmark_pet_views.py --unseen --export build/tmp/unseen.f32
python tools/benchmark_pet_views.py --holdout --export build/tmp/holdout.f32
java -cp $classpath PetConsolidationReplay dogs build/tmp/unseen.f32 false
java -cp $classpath PetConsolidationReplay dogs build/tmp/holdout.f32 false
java -cp $classpath PetConsolidationReplay cats build/eval/cache/oxford_cats_trackc.f32 12 true false
python tools/cache_scrfd_replay.py build/tmp/scrfd.bin
java -cp $classpath ScrfdReplay build/tmp/scrfd.bin
java -cp $classpath RoleClassifierReplay build/eval/role_replay_in.tsv build/tmp/roles_v1
java -cp $classpath RoleClassifierReplay build/eval/role_v2_replay_in.tsv build/tmp/roles
```

For each model or species, sum the output counts across seeds before dividing. Precision is `correct_pairs / (correct_pairs + wrong_pairs)`, recall is `correct_pairs / true_pairs`, and coverage is `grouped / photos`. The role replay writes the sealed2 split to `roles_aux.jsonl`.
