# Lumina recognition and search audit · 13 December 2026

The starting point was 7c4f208 (2.3.20). Tests used public datasets on the Windows host and a local Android emulator with the downloaded model pack. All inference stayed local. The measurements below separate box detection, deciding who belongs in People, identity matching and search.

## Missing faces and group membership

The first on-device run used 24 WIDER FACE validation photos, alternating 2–6 and 7–24 labeled faces. At 0.50 intersection over union, Lumina saved 72 boxes that matched labels, with zero unmatched boxes. Of 107 missed annotations, 72 were under 32 pixels tall.

| Annotated height | Matched | Total |
|---|---:|---:|
| Under 32 px | 2 | 74 |
| 32–95 px | 48 | 80 |
| 96 px or taller | 22 | 25 |

The [WIDER FACE annotations](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/) count visible faces, including those on posters and spectators. They do not say who the photographer cared about. For example, two of the three missed large annotations are on a printed film poster. Two more poster faces were saved. Counting every box as a desirable People entry would reward the wrong behavior.

The [VIP study of group photographs](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Mathialagan_VIP_Finding_Important_2015_CVPR_paper.html) examines relative importance within a scene. In Lumina, proximity to another face could grant a sharp spectator the same protection as a posed teammate. The new check requires two larger, salient subjects closer to the camera, plus vertical separation or a much smaller body. It abstains for missing depth, young children and a similarly sized salient neighbor in the same row at comparable depth. A strongly supported distant stranger cannot start a profile or create an unlinked viewer box. Existing explicit assignments and strong known-person matches still take precedence.

Two narrower recovery paths address missed subjects. A low-contrast pair can reach the same detail and embedding checks as a larger group when both face detectors agree and body and foreground evidence are strong. A small turned face can pass the group profile check with sufficient detail, depth and human evidence. These paths preserve stricter identity matching and prevent the recovered sample from pulling an existing identity centroid toward it. A steeper profile next to a verified peer may be visible without starting a profile. A strong poster scene with multiple independently rejected crops and only weak remaining subjects gets the existing printed-layout protections.

### Group membership on the emulator

I reviewed nine of the 24 photos and marked 38 intended subjects, 22 bystanders and four faces on a poster. I left ambiguous faces out. The same images were used to tune the rules and measure changes. This is a regression check on subjective group membership. The counts do not estimate accuracy across a personal gallery.

The viewer count measures saved face boxes. The People count requires a saved link to a person as well. A link alone does not establish that the identity is correct.

| Decision on the same nine images | Before | After |
|---|---:|---:|
| Intended subjects shown in the viewer | 32/38 | 35/38 |
| Intended subjects linked in People | 31/38 | 33/38 |
| Bystanders or poster faces shown | 9/26 | 2/26 |
| Bystanders or poster faces linked in People | 6/26 | 1/26 |

Both builds kept all 14 people in the posed team portrait. The new build found the second player in a sports shot and two more people on an awards panel. Three small, turned faces on that panel were still missing. The two remaining unwanted faces were at the edges of a dining scene. One was linked in People. The app kept the protections for children and real back rows because tightening these rules further could also remove intended subjects.

In a separate replay of 26 previously recorded group layouts, the new distant-bystander rule flagged none of 133 candidates with age set to the standard adult category. This checks how often that rule fires on other layouts. These logs lack role labels. All 348 debug unit tests passed, including a simulated backlit class portrait where a stricter version of this rule hid a back-row member.

Older images become eligible for a fresh scan when opened. These automatic scans preserve existing boxes and links. To reconsider an old unwanted face, use the photo's manual Rescan action.

### Identity stress check

The local LFW cache contains vectors for 313 aligned GlintR100 face crops across 231 identities, with clean and simulated 16 px versions. Replaying all ordered comparisons at cosine 0.50 accepted 166/176 same-person pairs at full detail and 3/176 when one side was reduced to 16 px. Neither version accepted a different-person pair among 97,480 comparisons. The ordered pairs reuse photos and are correlated. These numbers measure sensitivity to lost detail.

The app's assignment code on 80 positive and 80 negative cached LFW pairs linked 75/80 clean positives to the one named candidate and accepted no negative pairs. It linked 3/80 reduced probes as foreground and 1/80 as background. The three-seed synthetic gallery simulation had perfect cluster purity on both settings but split 84.85% of identities under high noise. Purity alone would hide this fragmentation.

The [AdaFace study](https://openaccess.thecvf.com/content/CVPR2022/papers/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.pdf) also examines quality-dependent face recognition. Prioritize a higher-resolution source or another photo from the same burst before weakening the identity threshold. Use uncertain matches for review and keep the same-photo exclusion.

## Pets

The flagship YOLO11m full-frame run used 470 COCO validation photos with 847 non-crowd animal masks. Each predicted box needed 0.50 overlap with a unique reference of its species. Missing masks score zero. Extra boxes are counted only on photos containing that species.

| Species | Nonempty mask matches | Extra boxes | Mean mask overlap |
|---|---:|---:|---:|
| Cat | 183/202 | 11 | 0.801 |
| Dog | 184/218 | 13 | 0.738 |
| Bird | 210/427 | 69 | 0.377 |

On saved classifier outputs for localized Oxford-IIIT crops, the domestic-pet checks accepted the expected species for 24/24 cats and 30/30 dogs. A langur control was rejected. This subset excludes detector misses. COCO birds include wild birds and cannot measure whether a bird belongs in Pets.

On 500 DogFaceNet photos of 100 dogs, the flagship DINOv2-Small embedding retrieved the same dog first for 96.6% of images when searching the other 499. Verification accepted 81.52% of sampled same-dog pairs at a 1% false-accept rate and 51.30% at 0.1%. This used five images per dog, seed 2026, horizontal flip averaging and 5,000 sampled pairs of each type with replacement. It tests a model component. The app also uses coat, context and identity constraints. [PetFace](https://arxiv.org/abs/2407.13555) distinguishes retrieval from verifying unseen individuals. A useful next test would compare same-breed cats and lookalike dogs across days with shared backgrounds removed. Keep automatic pet merges conservative until that test is available.

## Search

The [SigLIP 2 paper](https://arxiv.org/abs/2502.14786) evaluates image-text retrieval. A retrieval score alone does not establish that a specific animal is present. The benchmark below uses 5,000 [COCO validation images](https://cocodataset.org/#detection-2017), the local quantized SigLIP 2 encoders, the app tokenizer, static concept probes and Kotlin ranker. It uses Pillow bilinear resizing and host ONNX Runtime. The scores exclude OCR, tags, names, filenames and other lexical matches. COCO labels may omit small objects.

The baseline visual results included 106/184 cats with 14 extra photos, 66/177 dogs with 10 extras, and 28/125 birds with no extras. Those figures are much lower than localized detection in some categories. Retaining good object labels alongside visual results matters for recall.

For “bear” both the 49 wildlife and 94 teddy bear photos are relevant. The four unrelated hits showed dogs, elephants, a giraffe with a zebra, and a pony. The new ranking keeps the broad prompt, computes the adaptive cutoff on the original distribution, then applies a 0.092 minimum. Applying it earlier caused the adaptive algorithm to discard the toy matches. The same prompt and cutoff now apply to “bears”. The lexical matcher also rejects “beard”, “bearskin” and similar partial matches for complete animal words.

| Visual query | Relevant before | Unrelated before | Relevant after | Unrelated after |
|---|---:|---:|---:|---:|
| bear | 71 | 4 | 70 | 1 |
| bears | 70 | 5 | 70 | 1 |
| bear after removing both kinds | 0 | 32 | 0 | 1 |
| bears after removing both kinds | 0 | 39 | 0 | 1 |

For “bear”, all 33 previously returned wildlife photos remained. Teddy bear matches went from 38 to 37. The remaining false positive shows a large black dog. The no-bear control uses 4,857 photos. These are calibration measurements on the same images used to choose the cutoff. Search can still return unrelated results via incorrect object labels, metadata or OCR.

## Reproduction

Run from the repository root with JDK 21, a compiled debug app, the downloaded flagship models, the archives listed in [the recognition benchmark](recognition-benchmark.md) and a running debug emulator with a warmed SigLIP 2 concept bank. The bank contains static model prompts. Substitute the current emulator serial. Use a fresh run label for each Android build.

```powershell
$env:JAVA_HOME = 'C:\Users\corne\.jdks\jdk-21.0.13.1+2'
$adb = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
$serial = 'emulator-5564'
$py = '.\build\bench-python\python.exe'
& $py tools/benchmark_android_recognition.py --adb $adb --serial $serial --population groups --seed 261213 --limit 24 --trace --skip-outlines --run-label before
# After installing the comparison build
& $py tools/benchmark_android_recognition.py --adb $adb --serial $serial --population groups --seed 261213 --limit 24 --indices 1 5 7 9 10 15 17 18 19 --trace --skip-outlines --run-label after
& $py tools/score_group_roles.py build/android-recognition-groups-261213-0-24-before.jsonl build/android-recognition-groups-261213-0-24-subset-4c87fadb-after.jsonl
& $py tools/benchmark_subject_outlines.py pet --flagship
```

The role scorer checks image hashes and matches boxes one-to-one. The hand-reviewed labels are in `tools/score_group_roles.py`. Use the baseline build for the first command. Both builds require the matching debug instrumentation APK.

```powershell
$java = Join-Path $env:JAVA_HOME 'bin\java.exe'
$classes = 'app/build/intermediates/built_in_kotlinc/debug/compileDebugKotlin/classes'
$stdlib = (Get-ChildItem "$env:USERPROFILE/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/kotlin-stdlib" -Filter 'kotlin-stdlib-*.jar' -Recurse | Where-Object Name -Match '^kotlin-stdlib-[0-9.]+\.jar$' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
$cp = "$classes;$stdlib"
& $py -c "import subprocess,pathlib,sys; pathlib.Path('build/search-bank.bin').write_bytes(subprocess.check_output([sys.argv[1],'-s',sys.argv[2],'exec-out','run-as','com.luminagallery.drive.debug','cat','no_backup/models/semantic_concept_bank_v1.bin']))" $adb $serial
& $java -cp $cp tools/AnimalSearchAudit.java prompts
& $py tools/benchmark_animal_search.py --text-only
& $py tools/benchmark_animal_search.py
& $java -cp $cp tools/AnimalSearchAudit.java baseline
& $java -cp $cp tools/AnimalSearchAudit.java
```

The identity checks used existing local evaluation assets under `build/recognition-results` and `build/eval`. The repository does not distribute those private caches or datasets.
