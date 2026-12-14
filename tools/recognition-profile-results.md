# Group detection and dog identification checks

These local checks on 14 December 2026 isolate two stages of recognition. They cannot establish accuracy for the complete Android gallery. No personal photos were used.

## Dog identification

Each of 200 DogFaceNet profiles has three known photos and one held-out query. Each photo takes a turn as the query. A wrong answer assigns another dog's profile. An abstention leaves the query unassigned.

| Compiled Kotlin matcher | Correct | Wrong | Unassigned |
|---|---:|---:|---:|
| Development, closest view | 680 | 10 | 110 |
| Development, adjusted by profile average | 692 | 7 | 101 |
| Separate dogs, closest view | 692 | 6 | 102 |
| Separate dogs, adjusted by profile average | 705 | 4 | 91 |

On the separate set, 705/800 queries were correctly assigned and 705/709 accepted answers were correct. Every query has a matching profile. The test cannot measure how often a new dog gets incorrectly assigned to a known dog. It also cannot measure grouping from an empty library. The four queries per identity share evidence.

Seeds 801604 and 903177 selected disjoint sets of 200 identities. All 1,600 encoded photos had distinct SHA-256 hashes. The Python experiment guided the choice of score adjustment. The table uses the compiled app matcher, including its ambiguity and compatibility checks. The change applies to dogs with at least three stored prototypes using the 608-dimensional embedding. It leaves the raw visual similarity intact.

The inputs are unmasked DINOv2 Small visual features from aligned dog portraits. The first 224 slots are zeroed. Real scans also use detection, segmentation, coat features, learned prototypes and context. Cats and other pets need separate evaluation.

## Group detection

The desktop test compares 640-pixel SCRFD-10G proposals with extra 960-pixel proposals. A one-to-one match needs at least 0.50 intersection over union. The final variant requires two nearby primary detections of similar height. The Android app also limits this extra pass to deep still-image group scans with the flagship detector, at least 960 pixels on the long edge and a heap limit of at least 384 MiB.

| WIDER group sample | Matched | Unmatched boxes | Missed |
|---|---:|---:|---:|
| First 50, standard | 434 | 3 | 67 |
| First 50, extra scale | 442 | 5 | 59 |
| First 50, extra scale with neighbours | 438 | 5 | 63 |
| Next 100, standard | 881 | 10 | 122 |
| Next 100, extra scale | 900 | 13 | 103 |
| Next 100, extra scale with neighbours | 890 | 11 | 113 |

Eight of the nine additional matches in the second sample were under 32 pixels tall. The second sample was also used to compare detector choices, so treat it as a comparison set. WIDER annotates people regardless of their role. Matched boxes can include bystanders.

On nine previously reviewed scenes, all variants proposed 38/38 wanted faces. The standard, extra-scale and neighbour-checked variants proposed 18, 19 and 18 of 26 unwanted faces respectively, plus 2, 3 and 3 unmatched boxes. These are candidates before Android filtering. The test excludes ML Kit, additional tiles, salience decisions and profile assignment. It cannot determine the final number of visible bystanders or the added latency on a phone.

## Reproduction

Run from the repository root with the cached WIDER and DogFaceNet data, model assets, NumPy, Pillow, ONNX Runtime, PyArrow and ai-edge-litert. The optional role comparison uses the saved healingfinal JSONL and its adjacent score file. Build the debug unit tests first for the Kotlin classes. The Python profile simulation prints a simplified result. Use the Java command for the compiled matcher.

```powershell
python tools/benchmark_group_detail.py
python tools/benchmark_pet_views.py --export build/dev.f32
python tools/benchmark_pet_views.py --validation --export build/test.f32
$lib = Get-ChildItem "$HOME\.gradle\caches\modules-2\files-2.1\org.jetbrains.kotlin\kotlin-stdlib" -Recurse -Filter 'kotlin-stdlib-*.jar' | Select-Object -Last 1
$cp = "app/build/intermediates/built_in_kotlinc/debug/compileDebugKotlin/classes;$($lib.FullName)"
& "$env:JAVA_HOME\bin\java.exe" -cp $cp tools/PetProfileReplay.java build/dev.f32 build/test.f32
```

The baseline replay used the same compiled matcher before adding the profile adjustment. To reproduce it in a separate checkout, set the dog profile adjustment to zero, rebuild and rerun the replay on the same features.
