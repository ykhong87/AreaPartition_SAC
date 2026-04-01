import json
import os
import re
from datetime import datetime


def _sanitize_path_part(value: str, fallback: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raw = fallback
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return sanitized or fallback


def default_experiment_name(base_dir: str) -> str:
    return _sanitize_path_part(os.path.basename(os.path.abspath(base_dir)), "default_experiment")


def make_run_id(suffix: str | None = None) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if suffix:
        return _sanitize_path_part(f"{timestamp}_{suffix}", timestamp)
    return timestamp


def get_training_run_context(base_dir: str, experiment_name: str | None = None, run_id: str | None = None):
    exp_name = _sanitize_path_part(
        experiment_name or os.environ.get("SAC_EXP_NAME"),
        default_experiment_name(base_dir),
    )
    resolved_run_id = _sanitize_path_part(
        run_id or os.environ.get("SAC_RUN_ID"),
        make_run_id(),
    )

    run_dir = os.path.join(base_dir, "runs", exp_name, resolved_run_id)
    curriculum_dir = os.path.join(run_dir, "curriculum_snapshots")
    eval_results_dir = os.path.join(run_dir, "eval_results")

    os.makedirs(curriculum_dir, exist_ok=True)
    os.makedirs(eval_results_dir, exist_ok=True)

    return {
        "base_dir": base_dir,
        "experiment_name": exp_name,
        "run_id": resolved_run_id,
        "run_dir": run_dir,
        "curriculum_dir": curriculum_dir,
        "eval_results_dir": eval_results_dir,
    }


def create_eval_save_dir(target_run_dir: str, suffix: str) -> str:
    eval_root = os.path.join(target_run_dir, "eval_results")
    os.makedirs(eval_root, exist_ok=True)
    save_dir = os.path.join(eval_root, make_run_id(suffix=suffix))
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def resolve_path(base_dir: str, ref_path: str) -> str:
    if os.path.isabs(ref_path):
        return ref_path
    return os.path.normpath(os.path.join(base_dir, ref_path))


def resolve_run_dir_from_artifact(path: str) -> str:
    norm_path = os.path.abspath(path)
    artifact_dir = os.path.dirname(norm_path)
    if os.path.basename(artifact_dir) == "curriculum_snapshots":
        return os.path.dirname(artifact_dir)
    if os.path.basename(os.path.dirname(artifact_dir)) == "train_results":
        return artifact_dir
    return artifact_dir


def resolve_checkpoint_dir(base_dir: str, run_ref: str) -> str:
    candidate = resolve_path(base_dir, run_ref)
    if os.path.basename(candidate) == "curriculum_snapshots":
        return candidate
    if os.path.isdir(os.path.join(candidate, "curriculum_snapshots")):
        return os.path.join(candidate, "curriculum_snapshots")
    return candidate


def write_run_manifest(run_dir: str, payload: dict):
    manifest_path = os.path.join(run_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return manifest_path


def write_run_note(run_dir: str, payload: dict):
    note_path = os.path.join(run_dir, "ykhongnote.txt")
    today = datetime.now().strftime("%Y-%m-%d")
    config = payload.get("config", {})
    env_cfg = payload.get("env", {})
    agent_cfg = payload.get("agent", {})
    train_cfg = payload.get("curriculum", {})

    lines = [
        today,
        "",
        "런 기록",
        "",
        f"실험 이름: {payload.get('experiment_name', '')}",
        f"런 ID: {payload.get('run_id', '')}",
        f"런 경로: {payload.get('run_dir', '')}",
        f"커리큘럼 스냅샷 경로: {payload.get('curriculum_dir', '')}",
        "",
        "기본 정보",
        f"- num_episodes: {payload.get('num_episodes', '')}",
        f"- max_steps: {payload.get('max_steps', '')}",
        f"- global_seed: {train_cfg.get('global_seed', None)}",
        "",
        "환경 설정",
        f"- x range: {env_cfg.get('x_min', '')} ~ {env_cfg.get('x_max', '')}",
        f"- y range: {env_cfg.get('y_min', '')} ~ {env_cfg.get('y_max', '')}",
        f"- num_vertices: {env_cfg.get('num_vertices', '')}",
        f"- desired_edge_length: {env_cfg.get('desired_edge_length', '')}",
        f"- random_switch_on_number: {env_cfg.get('random_switch_on_number', '')}",
        f"- anchor_radius: {env_cfg.get('anchor_radius', '')}",
        "",
        "에이전트 설정",
        f"- pointnet_feat_dim: {agent_cfg.get('pointnet_feat_dim', '')}",
        f"- batch_size: {agent_cfg.get('batch_size', '')}",
        f"- replay_buffer_capacity: {agent_cfg.get('replay_buffer_capacity', '')}",
        f"- gamma: {agent_cfg.get('gamma', '')}",
        f"- actor_lr: {agent_cfg.get('actor_lr', '')}",
        f"- critic_lr: {agent_cfg.get('critic_lr', '')}",
        f"- alpha_lr: {agent_cfg.get('alpha_lr', '')}",
        f"- target_entropy_scale: {agent_cfg.get('target_entropy_scale', '')}",
        "",
        "학습 설정",
        f"- collect_k: {train_cfg.get('collect_k', '')}",
        f"- replay_quarantine_on_forced_timeout: {train_cfg.get('replay_quarantine_on_forced_timeout', False)}",
        f"- min_episodes_before_timeout: {train_cfg.get('min_episodes_before_timeout', '')}",
        f"- timeout_patience: {train_cfg.get('timeout_patience', '')}",
        f"- min_sil_improve: {train_cfg.get('min_sil_improve', '')}",
        f"- min_imbalance_improve: {train_cfg.get('min_imbalance_improve', '')}",
        f"- sil_threshold_start/end: {train_cfg.get('sil_threshold_start', '')} / {train_cfg.get('sil_threshold_end', '')}",
        f"- std_threshold_start/end: {train_cfg.get('std_threshold_start', '')} / {train_cfg.get('std_threshold_end', '')}",
        f"- imbalance_threshold_start/end: {train_cfg.get('imbalance_threshold_start', '')} / {train_cfg.get('imbalance_threshold_end', '')}",
        f"- min_ratio_multiplier: {train_cfg.get('min_ratio_multiplier', '')}",
        "",
        "메모",
        "- 이 파일은 새로운 학습 run이 시작될 때 자동으로 생성됩니다.",
        "- 필요한 실험 메모는 아래에 이어서 직접 추가하면 됩니다.",
        "",
    ]

    with open(note_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return note_path


def load_run_manifest(run_dir: str) -> dict | None:
    manifest_path = os.path.join(run_dir, "run_manifest.json")
    if not os.path.exists(manifest_path):
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)
