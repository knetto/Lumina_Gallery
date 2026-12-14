# Recognition recovery checks · 14 December 2026

The baseline was `e8f14dcc485dac3487ff4328412e11b936421897`. Both versions ran on the same x86_64 Android emulator with the same local model pack, including SCRFD, GlintR100, SigLIP 2, YOLO11m and DINOv2 Small. The photo comparisons use on-demand scans, a fresh in-memory Room database per run, and the same input order. No user photos were used. Tests and results are local. No phone update was published.

## Reviewed group scenes

The existing [role annotations](score_group_roles.py) identify wanted and unwanted faces in nine WIDER photos. Ambiguous people outside those lists have no role label. The matcher requires one-to-one overlap of at least 0.50 IoU. This set guided development. It is too small to estimate general accuracy.

| Metric | Baseline | First trial | Intermediate | Final |
|---|---:|---:|---:|---:|
| Wanted faces visible out of 38 | 35 | 35 | 36 | 37 |
| Wanted faces linked to a profile | 35 | 32 | 35 | 35 |
| Unwanted faces visible out of 26 | 1 | 1 | 0 | 0 |
| Unwanted faces linked to a profile | 1 | 1 | 0 | 0 |
| Visible boxes without an annotation match | 0 | 0 | 0 | 0 |

Three of the four original viewer errors were fixed. A distant guest in the dinner scene no longer appears. Two turned panel members in the award scene are now visible and await more evidence for identification. A profile link only means a profile exists. These annotations cannot establish whether the same person was identified across photos.

The candidate boxes covered all 38 wanted faces and 22 of the 26 unwanted faces before and after. The remaining miss in the panel trace is a roughly 16 by 25 pixel profile at 68° rejected at the geometry gate. Showing every candidate would also admit spectators and faces in printed images.

## First Android comparison

The [first paired run](recognition-recovery-intermediate.csv) used seed 614037. The intermediate version left one highly visible group face unlinked. It also missed eight of 24 individual dog portraits. These findings guided a further change to foreground checks and close-up pet verification. The [final paired run](recognition-recovery-final.csv) therefore measures progress on known cases.

| Metric | Baseline | Intermediate | Final |
|---|---:|---:|---:|
| WIDER group faces visible | 75/75 | 75/75 | 75/75 |
| WIDER group faces with a profile | 75/75 | 74/75 | 75/75 |
| COCO cats localized | 5/6 | 5/6 | 5/6 |
| COCO dogs localized | 4/6 | 4/6 | 4/6 |
| False detections in six negative images | 0 | 0 | 0 |
| Dog portraits assigned one dog profile | 16/24 | 16/24 | 17/24 |
| Same-dog pairs grouped | 16/36 | 16/36 | 19/36 |
| Same-dog pairs with both endpoints assigned | 19/36 | 19/36 | 22/36 |
| Different-dog pairs joined | 0/240 | 0/240 | 0/240 |

The three newly correct pairs all involve the same recovered photo, `paired-047.jpg`. The gain comes from getting a dog through detection. Among the 17 missed pairs, 14 had a missing dog and three had two dogs placed in different profiles.

## Independent check after the last changes

The [second Android sample](recognition-recovery-fresh.csv) used seed 614039. The six dog identities differ from the first six and the 200 used in the desktop comparison. Hash checks found three repeats from the first 54 images, one group, one cat, and one dog. The CSV keeps all rows. Excluding those repeats leaves 51 new photos. None of the reviewed scenes overlap.

| Metric on the 51 new photos | Baseline | Final |
|---|---:|---:|
| All annotated WIDER faces visible | 49/56 | 49/56 |
| Faces linked to a profile | 49/56 | 49/56 |
| Maximum possible matches using existing boxes | 52/56 | 52/56 |
| Correctly localized COCO cats | 4/5 | 4/5 |
| Correctly localized COCO dogs | 4/5 | 4/5 |
| Unmatched dog boxes | 1 | 1 |
| False detections in six negative images | 0 | 0 |
| Dog portraits assigned one dog profile | 22/24 | 22/24 |
| Same-dog pairs grouped | 23/36 | 23/36 |
| Different-dog pairs joined | 0/240 | 0/240 |

The independent check found no gain. Four of seven face misses have no matching proposal and three could in principle be recovered with the existing boxes. WIDER labels every valid face including possible bystanders. These labels cannot directly measure who belongs in the photo. The six missed dog pairs with an unassigned endpoint require a detection or assignment fix. Seven more pairs have both endpoints assigned but split between profiles. Pairs share photos, so they are not independent trials.

The full second run including repeats scored 52/59 group faces, 5/6 cats and 5/6 dogs on both builds. A species-correct box needs at least 0.50 IoU. The COCO columns count the target species only. The six negatives count every returned subject. The 24 dog portraits are interleaved by view. Missing or multiple dogs receive no cluster for pair scoring. A matching cluster counts as a true pair for identical labels and a false pair for different labels.

## Comparing visual features alone

The [desktop check](benchmark_pet_views.py) sampled 200 other DogFaceNet identities with four images each, using seed 801604. It used the local quantized DINOv2 Small model, aligned unmasked crops and their reflections. Each image retrieved its closest match among the other 799. This comparison omits segmentation, coat features, detection and the profile matcher.

| Input to the retrieval test | Correct first result | Same-dog pairs above the 99th percentile of different-dog similarity |
|---|---:|---:|
| Fixed upper crop weight of 38% | 733/800 | 1,026/1,200 |
| Adaptive upper crop weight | 735/800 | 1,029/1,200 |
| Whole crop alone | 730/800 | 1,015/1,200 |

Five queries improved and three regressed. The 0.25 percentage point difference in first results is small. The percentile uses all 318,400 different-dog pairs in this sample for each method and is descriptive. It is not a proposed app threshold.

## What the tests can establish

The reviewed baseline already showed 35/38 wanted faces. Even 38/38 would multiply that recall by only 38/35, or 1.086. Speed and error reduction are separate measurements. A sample with zero mistakes can still fail on the next photo.

The `identicalEvidenceCannotChooseBetweenTwoIdentities` unit test constructs two different profiles with the same visual evidence and verifies the matcher abstains. If two cases have identical observations but opposite correct answers, any deterministic forced choice must be wrong in at least one of the two cases. This bound applies only to that ambiguity. Another photo or a manual confirmation can resolve it. It says nothing about how often these cases occur in an actual library.

The candidate ceiling is a maximum one-to-one matching of the pre-filter boxes to the annotations at 0.50 IoU. No changes to the later gates alone can exceed it without adding or moving a box. For dog grouping, the analogous bound counts positive pairs where both images already have exactly one linked dog. Recovering a rejected detection can raise that bound.

## Timing

The original 54-image baseline spanned a host clock interruption. The second sample's baseline overlapped a Gradle build and desktop inference. Neither is used for speed claims. With the desktop benchmark and build finished, the dedicated eight-image run took 43.718 seconds on the baseline and 41.516 seconds on the final version. That is 5.0% less elapsed time, or 1.053× throughput, in one emulator comparison. Both runs found all ten group faces, two cats and two dogs with no extras on the negatives. This is too little data to predict phone performance.

Use `--timing` on each version with separate run labels and output files. This selects the first two photos each from groups, cats, dogs and backgrounds, and measures the instrumentation process including startup but excluding installation and input transfer.

## Repair and regression checks

The JVM suite passed 405 tests, including 13 new checks. Android instrumentation passed the recovery, confirmation, face scan migration, semantic cache and pet crop checks. The recovery test inserted an old ambiguous observation, then two later sightings with the same companion into an isolated Room database. It verified that the original face ID gained the right profile, the excluded box stayed excluded, the centroid stayed unchanged, the inferred match could not corroborate itself, and repeating recovery added nothing. These are controlled synthetic identity vectors. They test database behaviour. Field accuracy of event-assisted repairs remains unmeasured.

The photo runs used no timestamps or original image dimensions in the fixture metadata. They do not measure event history, the charging scheduler, or original-resolution crop decoding. The tests include landmark coordinate transforms and gap selection. The app revisits up to eight likely misses in a qualifying background pass while charging and cool. It also performs a one-time upgrade of eligible older scans. Newly visible faces can remain unlinked until later evidence is strong enough. Existing assignments are not all rebuilt, and user corrections remain protected.

## How to reproduce

Use the project JDK and Gradle settings. Build `assembleDebug assembleDebugAndroidTest -Plumina.debug.abi=x86_64` and install the two test APKs on the same test emulator for each revision. Run the scripts from the repo root with Python, NumPy, Pillow and PyArrow, using the current scorer for both revisions. The scripts use cached WIDER FACE validation and split archives, COCO 2017 images and annotations, FASSEG, and `build/eval/datasets/dogfacenet.parquet`. Set `$adb` to the SDK platform-tools executable and `$serial` to the test emulator serial. Set `$run` to `healingbefore` or `healingafter` to match the installed app.

```powershell
python tools/benchmark_android_recognition.py --adb $adb --serial $serial --population groups --seed 261213 --limit 24 --indices 1 5 7 9 10 15 17 18 19 --trace --skip-outlines --run-label $run
python tools/recognition_holdout.py --adb $adb --serial $serial --run $run --output "build/hold-$run.json"
```

After both runs use these commands. The comparison rejects missing, reordered or mismatched inputs. Use new output paths for repeat runs.

```powershell
$prefix = "build/android-recognition-groups-261213-0-24-subset-4c87fadb"
python tools/score_group_roles.py "$prefix-healingbefore.jsonl" "$prefix-healingafter.jsonl"
python tools/recognition_holdout.py --role-ceilings "$prefix-healingbefore.jsonl" "$prefix-healingafter.jsonl"
python tools/recognition_holdout.py --compare build/hold-healingbefore.json build/hold-healingafter.json --csv build/paired.csv
python tools/benchmark_pet_views.py
& $adb -s $serial shell am instrument -w -r -e mode recovery com.luminagallery.drive.debug.test/com.luminagallery.drive.RecognitionBenchmark
```

The locally saved final run used the suffix `healingfinal`, with `healingafter` reserved for the intermediate version. Repeat the holdout commands with `--seed 614039` and fresh filenames for the second sample. The desktop view benchmark additionally needs ONNX Runtime and the local flagship DINOv2 Small model. The recovery instrumentation mode runs on the revised app only. The CSV tables exclude source images and embeddings. Dog cluster numbers are local to each run and assigned in order of appearance.

| Tested debug APK | SHA-256 |
|---|---|
| Baseline | `94f6ef8929751608ad639527d4f47d2118c4466f77447441a4f2fd897e4cc318` |
| Final | `051577c91e450fb1aca40737708aa6a6831399b21264a6958d0f87657015a0f3` |
