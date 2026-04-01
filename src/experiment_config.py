import copy
import json
import os


DEFAULT_CONFIG = {
    "exp_name": "std_reward_baseline",
    "env": {
        "x_min": -100,
        "y_min": -100,
        "x_max": 100,
        "y_max": 100,
        "num_vertices": 3,
        "random_switch_on_number": 30,
        "desired_edge_length": 150,
        "anchor_radius": 3,
    },
    "agent": {
        "pointnet_feat_dim": 32,
        "gamma": 0.95,
        "batch_size": 128,
        "replay_buffer_capacity": 30000,
        "update_target_steps": 300,
        "actor_lr": 1e-4,
        "critic_lr": 1e-4,
        "alpha_lr": 5e-5,
        "weight_decay": 1e-4,
        "target_entropy_scale": 0.4,
    },
    "train": {
        "num_episodes": 3000,
        "max_steps": 3000,
        "global_seed": None,
        "collect_k": None,
        "replay_quarantine_on_forced_timeout": False,
        "min_episodes_before_timeout": 50,
        "timeout_patience": 40,
        "min_sil_improve": 0.01,
        "min_imbalance_improve": 0.02,
        "sil_threshold_start": 0.15,
        "sil_threshold_end": 0.30,
        "switches_to_reach_max": 30,
        "std_threshold_start": 7.5,
        "std_threshold_end": 3.5,
        "imbalance_threshold_start": 0.45,
        "imbalance_threshold_end": 0.15,
        "min_ratio_multiplier": 0.50,
    },
    "eval": {
        "model_rel_path": "",
        "run_rel_dir": "",
        "num_vals": 20,
        "max_steps": 3000,
        "backoff_edge_lengths": [150, 140, 130, 110],
        "max_points_for_pc": 1000,
        "fixed_val_spec_seed": 20260316,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_experiment_config(base_dir: str, config_path: str | None = None) -> dict:
    if not config_path:
        return copy.deepcopy(DEFAULT_CONFIG)

    resolved_path = config_path if os.path.isabs(config_path) else os.path.join(base_dir, config_path)
    with open(resolved_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return _deep_merge(DEFAULT_CONFIG, raw)
