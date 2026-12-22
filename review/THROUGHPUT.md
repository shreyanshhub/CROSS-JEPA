# Running the accelerated search

Run from the repository root. Use the same frozen dataset manifests, calibration, probe, validation and holdout splits and source heads as in PROTOCOL.md. The accelerated workers replace the serial scheduler. Never run both schedulers on the same queue.

```sh
python3 review/configure.py
mkdir -p review_run/state
for k in 1 2 3 4; do
    nohup python3 -m review.cpu >"review_run/cpu$k.log" 2>&1 </dev/null &
done
for gpu in 0 1; do
    nohup python3 -m review.fast "$gpu" >"review_run/fast$gpu.log" 2>&1 </dev/null &
done
nohup python3 -m review.refresh >review_run/refresh.log 2>&1 </dev/null &
```

Touch review_run/pause_fast to stop dispatch after current jobs. The CPU processes will finish saved features. Remove that marker to resume. Check review_run/state/*.failed for errors. Workers skip failed jobs and pause after three failures. Inspect training stdout.log, evaluation .log and CPU .fit.log before resuming. A GPU completion means the features are saved. Only report.json records a finished evaluation. The selection rule reads all nine validation reports and never reads holdout scores.

## Equivalence and limits

- At one learning rate the horizon-independent methods have identical update rules, fixed sampling seeds and no horizon-dependent learning rate schedule. Save the 40- and 100-step models along the 160-step path and evaluate all three separately. SCRUB uses the final horizon in its alternating schedule and runs separately. This costs 14,220 scheduled search updates instead of 24,300 before accounting for earlier jobs. The four early 40-update Tiny ImageNet runs predate this change. Repeating the first 40 for three longer non-SCRUB paths adds 120 updates. Checkpoint writes and change audits contribute to recorded elapsed time. Do not use these overlapping runtimes as independent cost estimates.
- Each update still uses the registered data composition and one optimizer step. Training chunks grow from two to six images, recovery chunks from two to four. Saliency accumulation remains at two in the generated implementation. The first four Tiny ImageNet configurations used the original training chunks. Floating point accumulation can change results slightly. Chunking does not change the number of effective examples. Per-run command files document the parent invocation. Intermediate reports list shared_trajectory.
- For losses separable across rows, compute row derivatives with the original full denominators and recompute only the small head loss over detached features. Check the first update against the full feature derivative. CROSS-JEPA keeps its two-pass calculation because its rows interact through the fitted reader. The first live SalUn trajectory started during deployment and may use the earlier two-pass code. Explicit gradient check messages identify single-pass runs.
- The prefetcher preserves evaluation batch size 16, ordering, original pixel transforms and masks. Feature shards are uncompressed and atomically published. CPU workers fit the original full grid and perform nonlinear attacks. Full-weight recovery still uses 0, 5, 10, 25 and 100 updates.
- A bounded private temporary cache keeps possible validation winners in shared memory. Only the locked winner can be reused for seed zero on the original class. Check the checkpoint digest, matching settings and probe identity before use. Never reuse predictions or holdout images for selection. A cache miss triggers regular training. Cache hits are marked reused_from_validation. This is not a second independent trial. The memory cache is local to the host and does not enter the release.

## Checks

Run `bash review/container.sh cpu review.test_fast` to compare two-pass and single-pass gradients and check the grouping rule. Run `bash review/container.sh cpu review.test_reuse` for an isolated synthetic eligibility and cache test. Once Tiny ImageNet source evaluation is available, `bash review/container.sh cpu review.check_fast` replays its existing features through CPU evaluation and checks exact agreement across all three branches.
