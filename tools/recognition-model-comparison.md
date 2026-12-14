# Second-model comparison

These are local CPU component tests. No new model was enabled on the phone.

## Face verification

The local LFW evaluation used 313 aligned crops from the existing reliability sample. Of 48,828 distinct image pairs, 88 had the same identity. For each column and scorer, the cutoff was the highest observed different-person score, with a strict greater-than test. This is a retrospective comparison at zero observed false accepts. It does not estimate a safe production threshold.

| Same-person pairs recovered | Clean | Second crop resized to 16×16 and back |
|---|---:|---:|
| GlintR100 | 83 | 38 |
| AdaFace IR50 | 83 | 60 |
| Equal average of cosine scores | 83 | 53 |

Both use aligned crops and their reflections. AdaFace uses BGR and GlintR100 uses RGB. At the 99.9th percentile of different-person similarity, the low-resolution counts were 63, 77 and 75 respectively. Resizing already aligned faces omits detection failures, occlusion and poor landmarks. Identity verification also does not determine who belongs in the picture.

The local AdaFace weights add 174.4 MB. A selective second matcher would need AdaFace reference features for known people as well as a query crop. Its feature space is separate from GlintR100. Before deployment, test genuine small faces, unknown people and lookalikes with cutoffs fixed on a separate set.

## Dog identification

The [previously tested cohort](recognition-limits.md) contains 200 dogs with four images each. Each query has three reference views of the correct dog. The stress test blocks the correct profile. The simulated extra pass uses a single whole-crop Base view for each photo. Small uses its existing dual-crop, reflected features and trained metric. The comparison measures these configurations and does not establish a general model ranking.

| Rule | Correct | Wrong | Unassigned | Wrong with true profile blocked |
|---|---:|---:|---:|---:|
| Small | 717 | 4 | 79 | 159 |
| Base single view | 321 | 0 | 479 | 6 |
| Require both to accept the same profile | 319 | 0 | 481 | 4 |
| Retry skipped photos if Base accepts Small's first choice | 719 | 4 | 77 | 161 |

Small ranked the correct dog first 774 times, Base 566 and the equal average of the two match scores 766. The Base file adds 91.0 MB. On this desktop CPU, a single 224-pixel inference took a median 61 ms for Small and 154 ms for Base (three threads, ten timed runs after three warmups). Device timing and full pipeline costs remain unmeasured.

### Reproduction

Use the [existing setup](recognition-profile-results.md) and compiled matcher with the packaged metric on its classpath. The face comparison needs the local reliability cache and evaluation helpers in build/eval. The dog comparison needs build/eval/models/dinov2_base_int8.onnx.

```powershell
python tools/benchmark_face_second.py
python tools/benchmark_pet_views.py --fresh --export build/fresh.f32
python tools/benchmark_dog_ensemble.py
& "$env:JAVA_HOME\bin\java.exe" -cp "$cp;app/src/main/resources" tools/PetProfileReplay.java build/fresh.f32
& "$env:JAVA_HOME\bin\java.exe" '-Dlumina.features=768' -cp "$cp;app/src/main/resources" tools/PetProfileReplay.java build/dog-base.f32
python tools/benchmark_dog_ensemble.py --compare
```
