# SAC_2

This repository is a cleaned-up experiment root for the SAC clustering project.

The current root layout is:

```text
SAC_2/
├── configs/
│   ├── experiments/
│   └── validation/
├── runs/
└── src/
```

## Directory overview

- `src/`: source code
  - `train.py`: training entrypoint
  - `evaluate_unseen.py`: evaluate one checkpoint on unseen environments
  - `evaluate_unseen_selectbest.py`: rank checkpoints within one run
  - `clustering_env.py`: environment and reward logic
  - `experiment_config.py`: config loading and defaults
  - `run_context.py`: run directory creation and manifest handling
- `configs/experiments/`: full experiment configs
- `configs/validation/`: smoke-test configs for quick verification
- `runs/`: generated outputs, checkpoints, manifests, and evaluation results

## Config structure

Each config is a JSON file with these top-level keys:

- `exp_name`: experiment name used in `runs/<exp_name>/<run_id>/...`
- `legacy_naming`: provenance for old filename-based experiment naming
- `env`: environment settings
- `agent`: SAC and encoder settings
- `train`: training loop and curriculum settings
- `eval`: evaluation settings

Example experiment config:

- `configs/experiments/baseline.json`

Example smoke config:

- `configs/validation/mask_offper_reset_std_smoke.json`

## Training

Run training from the repository root:

```bash
python src/train.py --config configs/experiments/baseline.json
```

To force a specific run ID:

```bash
python src/train.py --config configs/experiments/baseline.json --run-id my_run
```

To run on a specific GPU, use `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=2 python src/train.py --config configs/experiments/baseline.json
```

For a quick smoke check:

```bash
CUDA_VISIBLE_DEVICES=2 python src/train.py --config configs/validation/mask_offper_reset_std_smoke.json --run-id smoke_check
```

## Training outputs

Each run is written to:

```text
runs/<exp_name>/<run_id>/
```

Typical contents:

- `run_manifest.json`: resolved config and run metadata
- `curriculum_snapshots/`
  - `actor_ep*.pth`
  - `critic_ep*.pth`
  - `critic_target_ep*.pth`
  - `sac_snapshot_ep*_[s|f].pth`
- `eval_results/`
- `used_seeds.txt`
- `sac_log.csv`
- `training_results.png`
- `polygon_env*.npz`
- `polygon_feat_env*.npy`

## Evaluate one checkpoint

Run unseen-environment evaluation for one actor checkpoint:

```bash
python src/evaluate_unseen.py \
  --config configs/experiments/baseline.json \
  --model-path runs/<exp_name>/<run_id>/curriculum_snapshots/actor_ep<N>.pth
```

Example:

```bash
python src/evaluate_unseen.py \
  --config configs/validation/mask_offper_reset_std_smoke.json \
  --model-path runs/mask_offper_reset_std_smoke/smoke_check/curriculum_snapshots/actor_ep1.pth
```

This script will:

- load the actor checkpoint
- find the matching critic and snapshot
- read `run_manifest.json` when available
- write outputs under that run's `eval_results/`

## Rank checkpoints in one run

Evaluate all actor checkpoints in one run and rank them:

```bash
python src/evaluate_unseen_selectbest.py \
  --config configs/experiments/baseline.json \
  --run-dir runs/<exp_name>/<run_id>
```

Example:

```bash
python src/evaluate_unseen_selectbest.py \
  --config configs/validation/mask_offper_reset_std_smoke.json \
  --run-dir runs/mask_offper_reset_std_smoke/smoke_check
```

The ranking CSV is written to that run's `eval_results/.../checkpoint_ranking.csv`.

## Reproducing an experiment

The intended workflow is:

1. choose a config in `configs/experiments/`
2. run training
3. use the generated `run_manifest.json` as the exact record of what ran
4. evaluate checkpoints from the corresponding run directory

If you want a new experiment variant, create a new JSON config instead of changing source filenames.

## Historical naming

Older experiments encoded metadata in filenames such as:

- `train260309_mask_offper_reset_std.py`
- `evaluate_unseen_260316.py`
- `evaluate_unseen_selectbest_260316.py`

That naming has been replaced by:

- stable source filenames in `src/`
- explicit experiment metadata in config files via `exp_name` and `legacy_naming`

## Current limitation

Only the `mask_offper_reset_std` experiment family could be reconstructed confidently from the surviving files. If older deleted experiment directories need to be restored as configs, their original parameter files or backups are required.
