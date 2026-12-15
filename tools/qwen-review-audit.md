# Qwen review and recognition audit

## What the two screenshots establish

The viewer shows two unnamed faces while rescanning. It does not expose their cluster counts, the saved review row, the saliency map, or Qwen's reply. Before this change a confident group member could be protected even on a reviewed image. An uncertain kept face with saliency at least 0.35 could also fail to trigger a review. Library catch-up previously required a stored background face.

The new path targets automatically linked, unnamed, visible, unfavorited singletons without saved memory. A face must be at least 2.8% and less than 9.5% of the image width. Fresh scans require at least two faces in this size range or at least four people in the scene. The charging catch-up looks for two eligible small faces in an indexed photo without a review row. Existing review rows are left alone. A full viewer rescan can enqueue a new review. Qwen still runs separately from detection.

For these additional decisions the maximum subject score for removal is 0.15. An ordinary review keeps its previous threshold of 0.50. The score is a model signal, not a calibrated probability. The existing parser substitutes 0.05 for an explicit B when paired token scores are unavailable. A missing role has no score. The owner is checked again before an additional removal, and the existing user and correction safeguards still apply.

## Matched replay

The baseline was the working tree with existing uncommitted changes on top of 3797433. The pre-edit Kotlin run and the baseline branch in QwenReplayTest yielded the same counts. Both use the same archived initial decisions, features and Qwen 768 px replies. The test assumes every identity is eligible for the new path because the fixtures do not have identity histories. The archived holdout was used in earlier development and is not a new independent sample. No decision threshold was adjusted after inspecting the comparison.

| Split | Photos | Clear faces | Requests before → after | Bystanders kept | Subjects missed |
|---|---:|---:|---:|---:|---:|
| Development | 36 | 241 | 22 → 31 | 50 → 48 | 13 → 13 |
| Prior holdout | 36 | 231 | 27 → 29 | 8 → 8 | 20 → 20 |
| Auxiliary | 10 | 74 | 7 → 9 | 4 → 4 | 2 → 2 |
| All | 82 | 546 | 56 → 69 | 62 → 60 | 35 → 35 |

54 ambiguous labels were excluded from scoring and retained as context. No requested photo lacked a cached reply. Two replies lacked 21 marks, including 20 review targets. Missing answers retain the initial decision in both columns. The app now preserves answered scores and retries outstanding targets with compact numbering using the delayed retry queue. There are no cached retry outputs. The replay gives no credit for retries and omits their cost. It also excludes device eligibility, Room writes, burst propagation, user overrides and downstream grouping.

The sum of archived host inference times rose from 94.826 s to 114.822 s. This increase could outweigh the preprocessing savings. No end-to-end speed or energy gain has been demonstrated.

## What routing alone can achieve

The first pass made 120 errors. Even if an oracle knew every label, 35 errors remain when the only choices are keeping that pass or applying the available cached Qwen action at the original 0.50 veto and 0.70 rescue thresholds. The new stricter veto cannot improve this optimistic bound. Of the 35, seven are on the prior holdout. The oracle grants all 12 missing answers on initially wrong faces a free correct prediction. Under these assumptions the most optimistic error reduction factor relative to 97 errors is 97 / 35 = 2.77.

For a timing bound, grant the oracle the same free corrections and let it ignore every harmful action. To match 97 errors it must obtain at least 11 more correct changes. Dynamic programming over whole-photo costs gives a minimum of 1.7057 s of archived serial inference. A 100× reduction from 94.826 s would allow 0.94826 s. This rules out that target by routing alone under these fixed costs. New inputs, hardware, parallelism, model changes and different thresholds fall outside the bound.

## Work avoided

- For 60 existing background candidates the queue originally made 121 per-batch data reads after candidate selection. It now makes three bulk projection reads without embedding blobs. Additional singleton selection can require two more queries.
- If Qwen requests no changes, the application avoids two face-table reads. Veto-only reviews skip the background read.
- Human and pet memory ID sets are built once each per saved memory snapshot when needed.
- Mirrored face batches reuse each normalized RGB triplet. A masked 257-token, 768-component DINO pair previously allocated 2,368,512 bytes of float array payload for both views and a copy. The new scratch array holds 789,504 bytes and can be reused. These counts exclude runtime tensors and pooling outputs.
- A JVM microbenchmark with 64 sorted, unrelated candidates 20 seconds apart measured 0.902 ms before and 0.045 ms after expiration of old burst candidates. The 4,096-item stress case measured 51.19 ms and 2.54 ms. These are single-run medians after five warmups, with ten timed iterations. The normal worker defaults to 60 photos. The isolated timings do not measure scanning.

## Reproduction

Run the project JDK 21 testDebugUnitTest command and inspect QwenReplayTest in the XML test results. The replay requires the local build/eval cache and skips when the archived replies are absent. Run tools/measure-role-routing-floor.ps1 for the oracle calculation. The test images and model files remain local.

| Input | SHA-256 |
|---|---|
| role_bench_features.json | 02F18A9C34B76820789B0E42A9C5F9479C82E2811CC26926269FCB03E498A6D4 |
| replay_before_dev.jsonl | 35154D037D0F811F7939094025072FF39B39423DEE4D9F1FE75761D64A10DF77 |
| replay_before_holdout.jsonl | 495BF83A0BE9F6A993E37E828BA4066DA23E38704C7CE69A0AF3F5EECE64C605 |
| replay_before_aux.jsonl | 092461D1CC851A170B4B3B816459A98D8184B0CD60F76E6E324AD75D73CFD6A0 |
| results_qwen35_2b_q40_f16mm_v1json_768.jsonl | E9B4D9B09A38B4E3FE0A702347026C84241A7CA47247D146F12A2AA5DAB09D02 |
