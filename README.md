# CROSS-JEPA

Code and structured experiment logs for *What Remains in a Masked Prediction? Class Unlearning in I-JEPA*.

The training entry point is [score_v2.py](cpt_jepa/score_v2.py). The function `crossfit` fits a reader on one fold and scores the other. `score_v2` combines its loss with the retention and forgetting terms. The original logs identify CROSS-JEPA as `SCORE_JEPA_v2_rank`. The `noRank` ablation sets the rank weight to zero. The [baseline module](cpt_jepa/whole_baselines.py) adapts seven objectives to I-JEPA.

## Inspect the published runs

Run `python3 verify.py` from the repository root with Python 3.10 or newer. It pairs 72 holdout evaluations with training records by checkpoint hash, recomputes FA, RA and ERB per branch and prints seed means and sample deviations. No model download is needed. With NumPy and Matplotlib installed, `python3 plots.py` recreates the penalty, training, branch and sequential plots.

- [Training](logs/v2) and [baseline training](logs/whole_baselines) contain per-step losses and run reports. The [classification logs](logs/whole_classification) contain branch metrics. Use folders ending in `-holdout` for evaluation.
- [Selection](logs/queue/selection.json) records the validation choices. [Search logs](logs/queue/validation) record candidate configurations.
- [Additional evaluations](logs/studies) cover mask changes, nonlinear probes, weight recovery, alternate pretraining, ten sequential requests and joint removal. For Figure 7 use `logs/studies/sequential/*/holdout/report.json` and the `per_forget_class` entries. The joint comparison is under `simultaneous`.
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
