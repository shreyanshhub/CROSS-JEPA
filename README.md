# CROSS-JEPA

Code and structured experiment logs for *What Remains in a Masked Prediction? Class Unlearning in I-JEPA*.

CROSS-JEPA asks whether a class distinction learned on one half of a batch transfers to the other half. The objective edits the context encoder, predictor and target encoder. See [the implementation](review/cross.py), [training arguments](review/train.py), [baseline adaptations](review/baselines.py) and [evaluation](review/eval.py).

## Reproduce the analysis

From the repository root with Python 3.10+, NumPy and Matplotlib installed, run

```sh
python3 verify.py
python3 study_plots.py
python3 -m unittest review.test_review
```

The analysis uses only [the released reports](evidence/runs). No model download or GPU is needed. The verifier checks class sampling, all 243 validation candidates, branch scores, training hashes, selected schedules and attack checkpoint identities. It writes [CSV tables](evidence/statistics). The plotting script creates [four vector figures](evidence/study.pdf). The reports contain aggregate predictions, so verification starts at the reported branch accuracies. A clean reproduction of image-level predictions requires data and weights.

| Initial request | Fresh ERB | FA | RA | Additional classes, ERB |
|---|---:|---:|---:|---:|
| Tiny ImageNet, goldfish | 67.53 | 33.78 | 72.05 | 69.29 |
| Food-101, pizza | 70.93 | 16.04 | 61.89 | 70.57 |
| SUN397, outdoor church | 60.69 | 41.30 | 63.70 | 63.35 |

Initial requests average three seeds after selection. The additional column averages ten separate classes per dataset at seed zero. Fresh ERB is the harmonic mean of 100 minus FA and RA, computed per branch before averaging. Fixed uses source heads. Deployed uses returned heads. Fresh fits a new probe. LEACE operates on features only and scores 61.31 on the initial SUN397 request. Full weight recovery reaches mean joint AUROC 0.973 after 100 updates. The evidence does not establish deletion or privacy.

- [Plan](review/plan.json), [protocol](review/PROTOCOL.md), [validation grid](evidence/statistics/grid.csv) and [selection](evidence/statistics/selection.csv). The method must pass the three-point fresh retention bound on every branch. Empty selected indices mean no eligible setting.
- [Seed means](evidence/statistics/means.csv), [sample deviations](evidence/statistics/sd.csv) and [individual seeds](evidence/statistics/seeds.csv) include three readouts, source and edited token fidelity, retained-only prediction and the Tiny ImageNet object controls. Missing cells indicate an inapplicable or unmeasured outcome.
- [Individual requests](evidence/statistics/classes.csv), [class summaries](evidence/statistics/class_summary.csv) and [paired differences](evidence/statistics/paired.csv). Confidence intervals use 20,000 paired bootstrap samples. Two-sided sign-flip tests use the absolute mean, with Holm correction over 11 eligible comparisons. SCAR did not qualify on Tiny ImageNet.
- [Component edits](evidence/statistics/components.csv), [loss variants](evidence/statistics/ablations.csv) and [ablation effects](evidence/statistics/ablation_effects.csv). Intervals resample three requests per dataset. The ten ablation tests form a separate Holm family.
- [Recovery by output](evidence/statistics/recovery.csv) includes the frozen nonlinear probe and five weight-attack measurements. [Probe sensitivity](evidence/statistics/sensitivity.csv) uses separate fixed checkpoints and must not be pooled with the matched study.

## Training and evaluation

The three training modules are included. The optional generator `python3 review/configure.py` rebuilds them from the base sources. The container wrapper expects a prepared original workspace at `$HOME/cpt-jepa` with the original caches and image data. Create review_run, run review.probes for each dataset followed by review.source and review.boxes via `bash review/container.sh cpu MODULE [DATASET]`. Run review.leace once per dataset. Launch the [accelerated GPU and CPU workers](review/THROUGHPUT.md). Touch review_run/pause_fast to pause new GPU dispatch after the current task. Inspect review_run/state for failures. Run `bash review/container.sh cpu review.summarize` for complete seed groups, class intervals and plots. Empty groups are pending. A failed retention constraint is reported as infeasible. Temporary checkpoints and features are retired after use, with a bounded cache for possible validation winners.

The SURE adaptation follows [Sepahvand et al.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/26c233f48fb05bbd52a520e4bb9e3760-Abstract-Conference.html). No official implementation was identified. Reserve one fifth of calibration (seed 829) as the independent domain, with no validation or test images. Each update uses 24 forget, 24 independent and 72 retained samples. Three 256-hidden-unit ReLU discriminators receive a reversed feature gradient of unit strength. Combine balanced domain BCE with retained CE. LEACE uses a binary rank-one covariance projection fitted on calibration per output, with no weight change. A weight attacker can simply discard this transform. The weight attack starts with new random heads, so step zero differs from the fresh multiclass probe. The object study uses only eligible annotated images. Fidelity includes all requested images and 1,000 retained images drawn with seed 829.

## Inspect the archived runs

Run `python3 verify_archive.py` from the repository root with Python 3.10 or newer. It pairs the archived holdout evaluations with training records by checkpoint hash, recomputes FA, RA and ERB per branch and prints seed means and sample deviations. No model download is needed. With NumPy and Matplotlib installed, `python3 plots.py` recreates the penalty, training, branch and sequential plots.

- [Training](logs/v2) and [baseline training](logs/whole_baselines) contain per-step losses and run reports. The [classification logs](logs/whole_classification) contain branch metrics. Use folders ending in `-holdout` for evaluation.
- [Selection](logs/queue/selection.json) records the validation choices. [Search logs](logs/queue/validation) record candidate configurations.
- [Additional evaluations](logs/studies) cover mask changes, nonlinear probes, weight recovery, alternate pretraining, ten sequential requests and joint removal. For the sequential figure use `logs/studies/sequential/*/holdout/report.json` and the `per_forget_class` entries. The joint comparison is under `simultaneous`.
- [Scratch training](logs/retain-reference), [recovery controls](logs/weightattack), [nonlinear controls](logs/nonlinear) and [timing records](logs/costs.json) accompany the main experiments.

These are structured logs. Machine-specific provenance and recovery example index lists have been omitted. Paths and hashes identify the original runs. Datasets, model parameters, classifier files and optimizer states are excluded.

## Run the experiments

Use a Linux Git checkout with NVIDIA Docker, Python 3.10+ and a CUDA GPU. Experiments used an L40S. The launcher waits for available GPU memory and disk space. Use a fresh working directory for a new run because completed jobs are reused. Some additional studies remove intermediate checkpoints after evaluation.

Obtain the original [Meta I-JEPA](https://github.com/facebookresearch/ijepa) code and ImageNet-1K ViT-H/14 300-epoch weights under their upstream terms. Place the checkpoint at `artifacts/checkpoints/pristine/IN1K-vit.h.14-300e.pth.tar`. Its expected digest is in `cpt_jepa/foundation_runtime.py`. Place extracted datasets in `data/large/tiny-imagenet-200`, `data/large/food-101` and `data/large/SUN397`. Preserve the official directory layout. The split generator in `cpt_jepa/benchmark_protocol.py` uses seed 20261210.

```bash
git clone https://github.com/facebookresearch/ijepa.git third_party/ijepa
git -C third_party/ijepa checkout 52c1ae95d05f743e000e8f10a1f3a79b10cff048
mkdir -p alternate artifacts/data
docker build -t cross-jepa:1 .
docker run --rm -v "$PWD:/workspace" cross-jepa:1 python test_rank.py
python3 run.py prepare food101
python3 run.py main food101 --seed 0 --gpu 0
python3 run.py baseline food101 --method scrub --seed 0
python3 run.py noRank food101 --seed 0
python3 run.py masks food101 --seed 0
python3 run.py attack food101 --seed 0
```

Repeat `prepare` once for each dataset and use seeds 0, 1 and 2 for the comparisons. `python3 run.py --help` lists the tasks and baseline names. The `masks` and `attack` tasks require the corresponding main checkpoint. Sequential and simultaneous tasks use `tinyimagenet` only. New results go to `results/` and `queue/` separately from the published logs.

SCAR requires the ImageNet-R calibration split. Generate the external manifest with `bash gpu.sh 0 cpt_jepa.freeze_external --imagenet-r data/imagenet-r --imagenet-a data/imagenet-a` after obtaining both datasets. For alternate pretraining supply `alternate/checkpoints/IN22K-vit.h.14-900e.pth.tar` and source heads under `alternate/results/source-<dataset>/heads.npz` using `altsource.evaluate --is-source`. The `retain_jepa` modules implement the separate budgeted scratch reference. See each module's `--help` for required inputs.

The measurements concern access to a class through the model's features. Recovery with weight updates remains possible. The scratch model is a short benchmark-level control and cannot establish deletion from the original pretraining corpus.

[Evidence index and limitations](review/STATUS.md)
