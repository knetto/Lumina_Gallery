# How far can Lumina's Qwen role checks go?

## Result

On 126 WIDER FACE and COCO photos, two stored label sets agreed on 410 subjects and 220 bystanders. Another 131 proposals were ambiguous or disputed. Both sets of labels matched the hashes recorded before the prior v2 experiment. Of 637 faces with two definite votes, seven had opposite votes. This measures disagreement, not a universal error floor. The gallery owner's intent can differ from either vote.

| Method | Kept bystanders | Missed subjects | Correct out of 630 | Accuracy |
|---|---:|---:|---:|---:|
| Archived first pass | 49 | 80 | 501 | 79.52% |
| Existing F16 review | 29 | 58 | 543 | 86.19% |
| Whole-scene alternative prompt | 17 | 84 | 529 | 83.97% |
| Geometry and foreground checks | 35 | 58 | 537 | 85.24% |
| F16 with focused group confirmation, implemented | 29 | 57 | 544 | 86.35% |
| Existing Q8 review, retained | 22 | 60 | 548 | 86.98% |
| Experimental Q8 with focused confirmation | 22 | 59 | 549 | 87.14% |

The three extra F16 requests took 5.41 seconds total on the host. One photo benefited. The difference is too small to establish a general accuracy gain. The Q8 experiment added a bystander on the development data. It remains disabled. The app already prefers Q8 if installed and otherwise uses F16. These experiments didn't change model downloads.

## Selection and limitations

Development used 81 public photos with 528 clear labels, excluding the previous personal upload. The 126 comparison photos had no matching source paths in that set. They had been used for earlier project experiments. This study did not use a SigLIP proxy for the app's print flag because Android print labels are unavailable. This changes the baseline relative to the earlier 82-photo study. All automatic identities are treated as eligible singletons. Cached first-pass calls retain their original mark ordering, which can differ from Android's left-to-right numbering. Projection, face linkage, manual corrections and retries on a phone are outside this test.

- Development included eight-fold photo-grouped logistic models and prompt comparisons. The original prompt remained stronger. The action-focused alternative reduced bystanders but missed many group members.
- The geometry candidate lowered development errors from 84 to 78. Its code was fixed before scoring the 126 photos. It increased errors there from 87 to 93. It was rejected. Threshold sweeps and the subsequent focused experiment are exploratory. The 126 photos are no longer an untouched holdout.
- The local Qwen3.5-2B Q4_0 model ran 207 full-scene alternative prompts, 30 F16 focused prompts and 35 Q8 focused prompts. These runs examined a broader set of disputed faces than the app now requests. Conditional request counts in the comparison include only photos the proposed rule would revisit.
- The second prompt shows the whole frame with marks only on disputed background faces. The first Qwen answer must reach 0.70. At least one third of the original faces must have been kept. A restored face must be at least 35% as wide as the widest face and score at least 0.90 on the focused check. These are decision scores rather than calibrated probabilities. Printed scenes, library seeds, missing responses, warm devices and unplugged runs keep the existing behavior.
- Development F16 errors fell from 84 to 82 with no extra bystanders. Q8 stayed at 82 with one more bystander and one fewer missed subject. No new identity grouping claims follow from these role scores.

## Limits with fixed evidence

99% on 630 faces requires at least 624 right, or at most six errors.

**Changing three thresholds only.** Fix the original routing, model replies and eligibility rules. Enumerate every distinct score plus the two constant predictions separately for rescues, ordinary vetoes and small-face vetoes. A monotone threshold cannot create any other prediction pattern. These groups are disjoint, so the sum of their individual minima plus the errors outside the gates is the exact minimum. F16 gives 38 + 15 + 20 + 3 = 76 errors. Q8 gives 38 + 13 + 17 + 4 = 72. These translate to 87.94% and 88.57%. They use test labels to compute an optimistic ceiling, never to claim validation.

**Perfect selection between recorded actions.** Let an oracle choose the initial classification, either projector's standard action, the alternative prompt, or an available focused rescue. It may ignore routing and protections. It even gets free correct predictions for missing full-scene scores. For each wrong initial decision, check whether any stored response could correct it at 0.50 veto, 0.70 rescue or 0.90 focused rescue. On 24 faces none could. That gives an upper bound of 606/630 or 96.19% under this second, different set of assumptions. It is not a result an app reached and does not limit newly trained models, different thresholds together with new routing, or new evidence about intent.

## Reproduction

Use the repository's local build/bench-python/python.exe from the project root. The local build/eval model, image, helper and output caches are required. No photos are sent off device by the scripts.

- Run tools/run_role_rechecks.py with intent, focused, or focused_q8 to fill missing experiment rows.
- Run tools/role_decision_audit.py for the label verification, paired comparison and threshold calculation.
- Run tools/role_focused_audit.py to check both projectors and the broader selection bound.
- Run testDebugUnitTest with JDK 21. QwenReplayTest.focusedReviewReplay exercises the application decision code with the F16 comparison cache.

| Replay file | SHA-256 |
|---|---|
| v2_qwen_f16.jsonl | 6727440c785187ec35b96d4d501d2ddedb470a8719a1e7bb2ba1245fb353855f |
| v2_qwen_q8.jsonl | 6400a501dd13032c78e53ed18c7a31eb27028eb1faa0f211a9d73a74a671d24b |
| v2_qwen_intent.jsonl | 7fbc9a71d7061127409e8f0f0d696c79eba5270ee0b08df9763efc5228db6273 |
| v2_qwen_focused.jsonl | 6239a1904d397b6cdab36c4fe6ea01aef397e8539d331abfbb15ba4f86d5e1f9 |
| v2_qwen_focused_q8.jsonl | cf573f084d1d2081e31fb530b0c9c672f6ad5d0b3711c280cede52c6c14ea967 |
