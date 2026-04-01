import os
import re
import glob
import random
import argparse

import numpy as np
import torch

from clustering_env import ClusteringEnv
from plots import plot_clusters
from fast_silhouette import fast_silhouette_score
from experiment_config import load_experiment_config

from train import (
    ActorMLP,
    CriticQWithPointNet,
    sample_and_pad_points,
)
from run_context import create_eval_save_dir, load_run_manifest, resolve_path, resolve_run_dir_from_artifact


def norm_xy(t, x_min=-100, y_min=-100, x_max=100, y_max=100):
    t = t.clone()
    t[:, 0] = (t[:, 0] - x_min) / (x_max - x_min + 1e-8)
    t[:, 1] = (t[:, 1] - y_min) / (y_max - y_min + 1e-8)
    return t


def extract_episode_num(path_or_name):
    name = os.path.basename(path_or_name)

    m = re.search(r"actor_ep(\d+)\.pth$", name)
    if m:
        return int(m.group(1))

    m = re.search(r"critic_ep(\d+)\.pth$", name)
    if m:
        return int(m.group(1))

    m = re.search(r"sac_snapshot_ep(\d+)_[sf]\.pth$", name)
    if m:
        return int(m.group(1))

    return None


def load_eval_context(actor_pth, device):
    actor_dir = os.path.dirname(actor_pth)
    actor_ep = extract_episode_num(actor_pth)
    if actor_ep is None:
        raise ValueError(f"actor episode를 파싱할 수 없습니다: {actor_pth}")

    exact_candidates = []
    exact_candidates += glob.glob(os.path.join(actor_dir, f"sac_snapshot_ep{actor_ep}_s.pth"))
    exact_candidates += glob.glob(os.path.join(actor_dir, f"sac_snapshot_ep{actor_ep}_f.pth"))

    if exact_candidates:
        snapshot_path = exact_candidates[0]
    else:
        all_snaps = glob.glob(os.path.join(actor_dir, "sac_snapshot_ep*_*.pth"))
        if not all_snaps:
            raise FileNotFoundError(
                f"{actor_dir} 에서 sac_snapshot_ep*_*.pth 를 찾지 못했습니다."
            )

        valid_snaps = []
        for p in all_snaps:
            ep = extract_episode_num(p)
            if ep is not None:
                valid_snaps.append((abs(ep - actor_ep), ep, p))

        if not valid_snaps:
            raise FileNotFoundError("episode 번호를 읽을 수 있는 snapshot이 없습니다.")

        valid_snaps.sort(key=lambda x: (x[0], x[1]))
        snapshot_path = valid_snaps[0][2]

    try:
        snap = torch.load(snapshot_path, map_location=device, weights_only=True)
    except TypeError:
        snap = torch.load(snapshot_path, map_location=device)

    if "total_env_switches" not in snap:
        raise KeyError(f"{snapshot_path} 안에 total_env_switches가 없습니다.")

    return {
        "snapshot_path": snapshot_path,
        "total_env_switches": int(snap["total_env_switches"]),
        "episode": int(snap.get("episode", actor_ep - 1)),
    }


def find_matching_critic(actor_pth):
    dirname = os.path.dirname(actor_pth)
    basename = os.path.basename(actor_pth)

    actor_ep = extract_episode_num(basename)
    if actor_ep is None:
        raise ValueError(f"actor episode를 파싱할 수 없습니다: {basename}")

    exact = os.path.join(dirname, f"critic_ep{actor_ep}.pth")
    if os.path.exists(exact):
        return exact

    candidates = []
    search_dirs = [dirname, os.path.dirname(dirname)]

    for search_dir in search_dirs:
        if not os.path.isdir(search_dir):
            continue

        for f in os.listdir(search_dir):
            m = re.match(r"critic_ep(\d+)\.pth$", f)
            if m:
                ep = int(m.group(1))
                candidates.append((abs(ep - actor_ep), ep, os.path.join(search_dir, f)))

    if not candidates:
        raise FileNotFoundError("매칭되는 critic 스냅샷(critic_ep*.pth)을 찾지 못했습니다.")

    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def reset_eval_assignment_state(env):
    """
    평가 직전 assignment 관련 상태를 깨끗하게 초기화한다.
    fixed_assignments는 유지한다.
    """
    K = env.num_clusters

    # env 내부 기본 초기화
    env.reset()

    inside_flat = (env.grid_matrix.ravel() == 1)

    fixed_mask = np.zeros(env.states.shape[0], dtype=bool)
    if getattr(env, "fixed_assignments", None):
        fixed_keys = list(env.fixed_assignments.keys())
        if len(fixed_keys) > 0:
            fixed_mask[fixed_keys] = True

    # non-fixed 셀만 초기화
    env.states[~fixed_mask, 3:3 + K] = 0.0
    env.states[~fixed_mask, 3 + K] = 0.0

    # inside는 미할당 표시
    env.states[inside_flat, 2] = -1.0

    # fixed assignments 복구
    if getattr(env, "fixed_assignments", None):
        for grid_idx, cluster_id in env.fixed_assignments.items():
            grid_idx = int(grid_idx)
            cluster_id = int(cluster_id)
            env.states[grid_idx, 3:3 + K] = 0.0
            env.states[grid_idx, 3 + cluster_id] = 1.0
            env.states[grid_idx, 3 + K] = 1.0
            env.states[grid_idx, 2] = 1.0

    # reset 때 하던 bookkeeping도 맞춰줌
    env.steps = 0
    env.prev_cohesion = None
    env.prev_max_cohesion = None
    env.prev_separation = None
    env.prev_min_separation = None
    env.prev_std = None
    env.prev_imbalance_l1 = None
    env.prev_size_gap = None
    env.prev_boundary_consistency = None


def compute_eval_metrics(env):
    K = env.num_clusters
    inside_mask = (env.grid_matrix.ravel() == 1)

    cluster_one_hot = env.states[:, 3:3 + K]
    assigned_mask = np.any(cluster_one_hot == 1, axis=1)

    labels = np.full(env.states.shape[0], -1, dtype=np.int64)
    labels[assigned_mask] = np.argmax(cluster_one_hot[assigned_mask], axis=1)

    eval_mask = inside_mask & assigned_mask

    if eval_mask.any():
        eval_points = env.states[eval_mask, :2]
        eval_labels = labels[eval_mask]
    else:
        eval_points = np.empty((0, 2), dtype=np.float32)
        eval_labels = np.empty((0,), dtype=np.int64)

    try:
        if len(eval_labels) > 0 and len(np.unique(eval_labels)) >= 2:
            sil_score = float(fast_silhouette_score(eval_points, eval_labels))
        else:
            sil_score = -1.0
    except Exception:
        sil_score = -1.0

    if len(eval_labels) > 0:
        cluster_sizes = np.bincount(eval_labels, minlength=K)
        cluster_std = float(np.std(cluster_sizes))
    else:
        cluster_sizes = np.zeros(K, dtype=np.int64)
        cluster_std = float("inf")

    num_inside = int(inside_mask.sum())
    num_assigned_inside = int((inside_mask & assigned_mask).sum())
    num_unassigned_inside = num_inside - num_assigned_inside
    unassigned_ratio = num_unassigned_inside / max(1, num_inside)

    return {
        "silhouette": sil_score,
        "cluster_sizes": cluster_sizes,
        "cluster_std": cluster_std,
        "num_inside": num_inside,
        "num_assigned_inside": num_assigned_inside,
        "num_unassigned_inside": num_unassigned_inside,
        "unassigned_ratio": unassigned_ratio,
        "labels": labels,
        "assigned_mask": assigned_mask,
        "inside_mask": inside_mask,
    }


def make_validation_envs(dummy_env, eval_total_env_switches, num_vals, backoff_edge_lengths, env_cfg):
    seeds = random.sample(range(1000, 999999), num_vals)
    val_env_list = []

    for sd in seeds:
        env = None
        n_vertices = 3

        for L in backoff_edge_lengths:
            try:
                env = ClusteringEnv(
                    seed=sd,
                    x_min=dummy_env.x_min,
                    y_min=dummy_env.y_min,
                    x_max=dummy_env.x_max,
                    y_max=dummy_env.y_max,
                    num_vertices=n_vertices,
                    random_switch_on_number=env_cfg["random_switch_on_number"],
                    desired_edge_length=L,
                    total_env_switches=eval_total_env_switches,
                    polygon_save_dir=None,
                    anchor_radius=env_cfg["anchor_radius"],
                )
                env.reset()

                inside_flat = env.grid_matrix.ravel() == 1
                env.states[inside_flat, 2] = -1.0
                break

            except ValueError:
                env = None

        if env is None:
            print(f"[WARN] seed={sd}에서 유효 폴리곤 생성 실패 → 건너뜀")
            continue

        val_env_list.append((sd, n_vertices, env))

    return val_env_list


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("configs", "experiments", "baseline.json"))
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()

    config = load_experiment_config(BASE_DIR, args.config)
    eval_cfg = config["eval"]
    model_ref = args.model_path or eval_cfg["model_rel_path"]
    if not model_ref:
        raise ValueError("model path is required via --model-path or eval.model_rel_path in config")

    model_path = resolve_path(BASE_DIR, model_ref)
    target_run_dir = resolve_run_dir_from_artifact(model_path)
    SAVE_DIR = create_eval_save_dir(target_run_dir, suffix="unseen")
    run_manifest = load_run_manifest(target_run_dir) or {}
    runtime_config = run_manifest.get("config", config)
    env_cfg = runtime_config["env"]
    runtime_agent_cfg = runtime_config["agent"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_env = ClusteringEnv(
        x_min=env_cfg["x_min"],
        y_min=env_cfg["y_min"],
        x_max=env_cfg["x_max"],
        y_max=env_cfg["y_max"],
        num_vertices=env_cfg["num_vertices"],
        random_switch_on_number=env_cfg["random_switch_on_number"],
        desired_edge_length=env_cfg["desired_edge_length"],
        total_env_switches=0,
        polygon_save_dir=None,
        anchor_radius=env_cfg["anchor_radius"],
    )

    action_dim = dummy_env.num_clusters
    state_dim = 4 + 2 * action_dim
    pointnet_feat_dim = runtime_agent_cfg["pointnet_feat_dim"]
    input_dim = state_dim + pointnet_feat_dim

    # ===== Actor 로드 =====
    actor = ActorMLP(input_dim=input_dim, action_dim=action_dim).to(device)
    try:
        actor_sd = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        actor_sd = torch.load(model_path, map_location=device)
    actor.load_state_dict(actor_sd)
    actor.eval()

    # ===== Snapshot context 로드 =====
    eval_ctx = load_eval_context(model_path, device)
    eval_total_env_switches = eval_ctx["total_env_switches"]

    # ===== Critic 로드 (PointNet 인코더용) =====
    critic_path = find_matching_critic(model_path)
    enc_pc = CriticQWithPointNet(
        state_dim=state_dim,
        action_dim=action_dim,
        pointnet_feat_dim=pointnet_feat_dim,
        x_min=dummy_env.x_min,
        x_max=dummy_env.x_max,
        y_min=dummy_env.y_min,
        y_max=dummy_env.y_max,
    ).to(device)

    try:
        critic_sd = torch.load(critic_path, map_location=device, weights_only=True)
    except TypeError:
        critic_sd = torch.load(critic_path, map_location=device)
    enc_pc.load_state_dict(critic_sd, strict=False)
    enc_pc.eval()

    print(f"[LOAD] actor:    {model_path}")
    print(f"[LOAD] critic:   {critic_path}")
    print(f"[LOAD] snapshot: {eval_ctx['snapshot_path']}")
    print(f"[INFO] eval output dir = {SAVE_DIR}")
    print(f"[INFO] config exp_name = {runtime_config['exp_name']}")
    print(f"[INFO] actor_ep ~= {extract_episode_num(model_path)}")
    print(f"[INFO] snapshot episode field = {eval_ctx['episode']}")
    print(f"[INFO] using total_env_switches = {eval_total_env_switches}")

    # ===== Validation env 생성 =====
    val_env_list = make_validation_envs(
        dummy_env=dummy_env,
        eval_total_env_switches=eval_total_env_switches,
        num_vals=eval_cfg["num_vals"],
        backoff_edge_lengths=eval_cfg["backoff_edge_lengths"],
        env_cfg=env_cfg,
    )

    if not val_env_list:
        print("[ERROR] 평가할 랜덤 폴리곤 생성에 모두 실패했습니다.")
        raise SystemExit(1)

    # ===== Evaluation =====
    all_sil_scores = []
    all_cluster_stds = []
    all_unassigned_ratios = []
    num_hit_cap = 0
    num_done = 0

    for idx, (seed, n_vertices, env) in enumerate(val_env_list):
        # polygon feature는 polygon shape에만 의존하므로 env 하나당 1회 계산
        inside_mask = (env.grid_matrix.ravel() == 1)
        points = env.states[inside_mask, :2].astype(np.float32)
        sampled_pc, sampled_mask = sample_and_pad_points(points, max_points=eval_cfg["max_points_for_pc"])

        with torch.no_grad():
            pc_tensor = torch.from_numpy(sampled_pc).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(sampled_mask).unsqueeze(0).to(device)
            polygon_feat = enc_pc.encode_pc(pc_tensor, pc_mask=(mask_tensor > 0.5))

        # 평가 상태 초기화
        reset_eval_assignment_state(env)

        total_reward = 0.0
        terminated_by_env = False
        terminated_by_cap = False

        with torch.no_grad():
            for step in range(eval_cfg["max_steps"]):
                # 현재 state가 없으면 사실상 종료
                if env.current_state_idx is None or int(env.current_state_idx) < 0:
                    terminated_by_env = True
                    break

                # inside가 전부 할당되었으면 종료
                oh = env.states[:, 3:3 + env.num_clusters]
                assigned_mask_rt = np.any(oh == 1, axis=1)
                if assigned_mask_rt[inside_mask].all():
                    terminated_by_env = True
                    break

                current_state = env.states[int(env.current_state_idx)].reshape(1, -1).astype(np.float32)
                s = torch.from_numpy(current_state).to(device)
                s = norm_xy(
                    s,
                    x_min=env.x_min,
                    y_min=env.y_min,
                    x_max=env.x_max,
                    y_max=env.y_max,
                )

                x = torch.cat([s, polygon_feat.expand(s.size(0), -1)], dim=-1)
                probs, _, _ = actor(x)

                # greedy evaluation
                action = int(probs.argmax(dim=1).item())

                _, reward, _, done = env.step(action)
                total_reward += float(reward)

                if done:
                    terminated_by_env = True
                    break
            else:
                terminated_by_cap = True

        metrics = compute_eval_metrics(env)

        all_sil_scores.append(metrics["silhouette"])
        all_cluster_stds.append(metrics["cluster_std"])
        all_unassigned_ratios.append(metrics["unassigned_ratio"])

        if terminated_by_cap:
            num_hit_cap += 1
            print(f"[Val {idx}] WARNING: hit MAX_STEPS={eval_cfg['max_steps']} before env done")

        if terminated_by_env:
            num_done += 1

        print(
            f"[Val {idx}] Seed={seed}, V={n_vertices}, "
            f"Silhouette={metrics['silhouette']:.3f}, Reward={total_reward:.2f}, "
            f"ClusterSizes={metrics['cluster_sizes']}, ClusterSTD={metrics['cluster_std']:.2f}, "
            f"AssignedInside={metrics['num_assigned_inside']}/{metrics['num_inside']}, "
            f"UnassignedInside={metrics['num_unassigned_inside']} ({metrics['unassigned_ratio']:.2%}), "
            f"Done={terminated_by_env}, HitCap={terminated_by_cap}"
        )

        plot_clusters(
            env.states,
            episode="eval",
            mission_area=env.mission_area,
            anchor_indices=env.anchor_indices,
            title=f"Validation {idx} (Seed: {seed})",
            save_name=f"Val_{idx}_SIL{metrics['silhouette']:.3f}_seed{seed}",
            save_dir=SAVE_DIR,
        )

    mean_sil = float(np.mean(all_sil_scores)) if all_sil_scores else float("nan")
    std_sil = float(np.std(all_sil_scores)) if all_sil_scores else float("nan")

    mean_cluster_std = float(np.mean(all_cluster_stds)) if all_cluster_stds else float("nan")
    std_cluster_std = float(np.std(all_cluster_stds)) if all_cluster_stds else float("nan")

    mean_unassigned_ratio = float(np.mean(all_unassigned_ratios)) if all_unassigned_ratios else float("nan")
    std_unassigned_ratio = float(np.std(all_unassigned_ratios)) if all_unassigned_ratios else float("nan")

    print("\n===== Evaluation Result =====")
    print(f"Num eval envs       : {len(val_env_list)}")
    print(f"Env done count      : {num_done}")
    print(f"Hit MAX_STEPS count : {num_hit_cap}")
    print(f"Silhouette Score    : {mean_sil:.4f} ± {std_sil:.4f}")
    print(f"Cluster Size STD    : {mean_cluster_std:.4f} ± {std_cluster_std:.4f}")
    print(f"Unassigned Ratio    : {mean_unassigned_ratio:.4%} ± {std_unassigned_ratio:.4%}")
