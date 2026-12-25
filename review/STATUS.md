# Evidence and limitations

The matched study contains 551 evaluation reports. There are 243 validation results, 66 selected edits, three source evaluations, 140 additional-class runs, nine component edits and 90 loss ablations. Logs retain three unsuccessful Tiny ImageNet Bad Teacher launches. Successful runs supplied all required results. Those retries are not independent replicates.

| Question | Status | Evidence |
|---|---|---|
| A. Common search | Resolved | [Grid](../evidence/statistics/grid.csv) and [batch definitions](PROTOCOL.md). Equal search counts do not equalise compute or data access. |
| B. Additional classes | Resolved for eligible methods | [Draw](plan.json), [summary](../evidence/statistics/class_summary.csv), [paired intervals](../evidence/statistics/paired.csv). SCAR failed the Tiny ImageNet bound and has no additional results there. |
| C. Prediction fidelity, retained prediction, object and component tests | Measurements complete | [Output means](../evidence/statistics/means.csv), [box coverage](../evidence/runs/coverage.json), [components](../evidence/statistics/components.csv). Only two of 27 hidden goldfish are recognised by the source. |
| D. Fixed and deployed | Resolved | [Per-seed reports](../evidence/statistics/seeds.csv) distinguish fixed, deployed and fresh readers. |
| E. Ten loss variants | Resolved | [Paired contrasts](../evidence/statistics/ablation_effects.csv). Same-fold and frozen-target losses survive Holm correction. Gap alone slightly exceeds the full mean. |
| F. SURE and LEACE | Resolved as adaptations | [SURE](baselines.py) and [LEACE](leace.py). LEACE has no encoder update and leads the outdoor church comparison by 0.62 ERB. |
| G. Recovery | Resolved for eligible edits | [All outputs](../evidence/statistics/recovery.csv). Rapid recovery limits claims about persistence. |
| H. Wider probe grid | Partly resolved | [Source checks](evidence/source) and [fixed checkpoints](../evidence/statistics/sensitivity.csv). All matched runs use the wider grid. Separate mask, sequence and source controls retain their own grid. |
| Additional work | Outside this study | No sequential SalUn or SCRUB comparison, guaranteed non-overlap dataset or video experiment. |

The additional-class comparison covers only the four named baseline families. Three seeds were used on the initial requests and one per extra class. No image-level deduplication was made against ImageNet. Holdout retention can differ from the validation bound. Two Food-101 NegGrad+ runs exceed three points on holdout. The fixed-budget cost controls and the matched candidate timings have different schedules and cache policies. Do not infer a speedup over pretraining. The repository supplies no checkpoints or datasets.
