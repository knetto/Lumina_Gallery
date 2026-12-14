# What would it take to reach 99%?

These December 14 checks count an abstention as a miss. Run `python tools/verify_recognition_limits.py` to recount the included CSVs without models or Android. The bounds apply to these inputs and fixed decisions only. They do not establish a universal limit.

## Dog identification

The compiled matcher compared four views of each of 200 dogs. Three views form each profile and one is held out, rotating through all four. The gallery always contains the correct identity in the main test. A separate stress test forbids the correct profile and counts assignments to any of the other 199. The four views per dog share evidence.

| Sample and matcher | Correct | Wrong | Skipped | Correct ranked first | Wrong with true profile blocked |
|---|---:|---:|---:|---:|---:|
| Comparison before | 705 | 4 | 91 | 763 | 190 |
| Comparison after | 717 | 4 | 79 | 769 | 136 |
| Fresh before | 719 | 4 | 77 | 766 | 181 |
| Fresh after | 717 | 4 | 79 | 774 | 159 |

In [the fresh audit](dog-fresh-audit.csv), 26 queries have a strictly higher-scoring rival. Check the correctScore and bestRival columns. With these scores, accepting or rejecting the first choice can achieve at most 774/800. Even a perfect accept/reject rule misses at least 26, versus eight permitted by 99%. The first two choices contained the answer 793 times. That measures shortlist coverage. Automatically choosing the correct entry is a separate problem.

The additional metric downweights 64 directions that varied between photos of the same training dog. It changes scores by at most 0.04, only on eligible dog profiles with three or more prototypes. Existing stored vectors are unchanged. The [comparison data](dog-comparison-audit.csv) influenced the choice of metric. The fresh sample was evaluated after the settings were chosen. The three samples contain 600 distinct dog identities and 2,400 distinct photo hashes. All used aligned dog crops and DINOv2 Small without coat or contextual information. This experiment excludes detection and grouping from scratch. Performance on cats, on household pets and on other photo types remains unknown.

## Group faces

The [per-face audit](group-floor.csv) records the best overlap for each annotation. A face requires intersection over union of at least 0.50. The 100 comparison images have 1,003 annotated faces. Reaching 99% requires 993 matches.

| Available boxes | Maximum reachable faces | Minimum misses |
|---|---:|---:|
| Previous guarded proposals | 890 | 113 |
| Revised guarded proposals | 896 | 107 |
| All raw boxes at 640 and 960 pixels | 997 | 6 |
| All raw boxes including 1280 pixels | 999 | 4 |

For each row, connect a face to every box meeting the overlap requirement. A maximum bipartite matching assigns each box to at most one face. The revised set has 107 faces with no qualifying box and the other 896 can all be matched simultaneously. Additional filtering cannot recover the missing boxes. This desktop comparison excludes Android tiling, other detectors and viewer filtering.

The raw experiment evaluated 12,180,000 boxes before confidence filtering or duplicate removal. Even using all three scales, only 939 faces have any matching box scoring at least 0.50. The 999 figure assumes perfect selection with access to the labels. Using all three scales at 0.50 with overlap suppression produced 937 matches and 26 unmatched boxes. The app keeps the guarded two-scale strategy.

New weak detections require similar faces on both sides and still need ML Kit or contour confirmation in Android. The 100 comparison images gained six matches with unmatched boxes steady at 11. The first 50 images gained one match and one unmatched box. On nine reviewed scenes both versions proposed 38 wanted and 18 unwanted faces before filtering. The reviewed scenes influenced the design. These measurements do not establish final bystander accuracy.

## Rerunning the experiments

Follow [the setup and dataset instructions](recognition-profile-results.md). Generate dev.f32 and test.f32 as described there. Use the same Python environment for these commands.

```powershell
python tools/benchmark_pet_views.py --fresh --export build/fresh.f32
python tools/benchmark_group_detail.py
python tools/recognition_floor.py
& "$env:JAVA_HOME\bin\java.exe" -cp $cp tools/PetProfileReplay.java build/test.f32 build/fresh.f32
& "$env:JAVA_HOME\bin\java.exe" -cp "$cp;app/src/main/resources" tools/PetProfileReplay.java build/test.f32 build/fresh.f32
```

The first Java run omits the learned resource to exercise the original score. The second includes it. Save the first run's .audit.csv files before running the second command because the replay writes beside each input. The first column of the group comparison is standard, followed by extra scale, guarded extra scale, and guarded plus interior rescue. The raw experiment writes build/group-floor.csv. The optional training command `python tools/train_dog_metric.py` regenerates the packaged weight file using only build/dev.f32.
