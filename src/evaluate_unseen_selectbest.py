import os
import re
import glob
import csv
import random
import argparse

import numpy as np
import torch

from clustering_env import ClusteringEnv
from fast_silhouette import fast_silhouette_score
from experiment_config import load_experiment_config
from train import (
    ActorMLP,
    CriticQWithPointNet,
    sample_and_pad_points,
)
from run_context import create_eval_save_dir, load_run_manifest, resolve_checkpoint_dir, resolve_path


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


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reset_eval_assignment_state(env):
    K = env.num_clusters
    env.reset()

    inside_flat = (env.grid_matrix.ravel() == 1)

    fixed_mask = np.zeros(env.states.shape[0], dtype=bool)
    if getattr(env, "fixed_assignments", None):
        fixed_keys = list(env.fixed_assignments.keys())
        if len(fixed_keys) > 0:
            fixed_mask[fixed_keys] = True

    env.states[~fixed_mask, 3:3 + K] = 0.0
    env.states[~fixed_mask, 3 + K] = 0.0
    env.states[inside_flat, 2] = -1.0

    if getattr(env, "fixed_assignments", None):
        for grid_idx, cluster_id in env.fixed_assignments.items():
            grid_idx = int(grid_idx)
            cluster_id = int(cluster_id)
            env.states[grid_idx, 3:3 + K] = 0.0
            env.states[grid_idx, 3 + cluster_id] = 1.0
            env.states[grid_idx, 3 + K] = 1.0
            env.states[grid_idx, 2] = 1.0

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
    }


def make_validation_env_specs(num_vals=20, seed_base=20260316):
    rng = random.Random(seed_base)
    seeds = rng.sample(range(1000, 999999), num_vals)
    return [{"seed": s, "n_vertices": 3} for s in seeds]


def build_dummy_env(env_cfg):
    return ClusteringEnv(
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


def build_env_from_spec(dummy_env, spec, total_env_switches, backoff_edge_lengths, env_cfg):
    sd = spec["seed"]
    n_vertices = spec["n_vertices"]

    env = None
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
                total_env_switches=total_env_switches,
                polygon_save_dir=None,
                anchor_radius=env_cfg["anchor_radius"],
            )
            env.reset()
            inside_flat = env.grid_matrix.ravel() == 1
            env.states[inside_flat, 2] = -1.0
            return env
        except ValueError:
            env = None

    return None


def evaluate_single_checkpoint(
    actor_path,
    val_specs,
    device,
    env_cfg,
    pointnet_feat_dim,
    max_steps=3000,
    backoff_edge_lengths=(150, 140, 130, 110),
    max_points_for_pc=1000,
):
    dummy_env = build_dummy_env(env_cfg)

    action_dim = dummy_env.num_clusters
    state_dim = 4 + 2 * action_dim
    input_dim = state_dim + pointnet_feat_dim

    actor = ActorMLP(input_dim=input_dim, action_dim=action_dim).to(device)
    try:
        actor_sd = torch.load(actor_path, map_location=device, weights_only=True)
    except TypeError:
        actor_sd = torch.load(actor_path, map_location=device)
    actor.load_state_dict(actor_sd)
    actor.eval()

    eval_ctx = load_eval_context(actor_path, device)
    total_env_switches = eval_ctx["total_env_switches"]

    critic_path = find_matching_critic(actor_path)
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

    sil_scores = []
    cluster_stds = []
    unassigned_ratios = []
    done_count = 0
    hit_cap_count = 0
    fail_count = 0

    for spec in val_specs:
        env = build_env_from_spec(
            dummy_env=dummy_env,
            spec=spec,
            total_env_switches=total_env_switches,
            backoff_edge_lengths=backoff_edge_lengths,
            env_cfg=env_cfg,
        )

        if env is None:
            fail_count += 1
            continue

        inside_mask = (env.grid_matrix.ravel() == 1)
        points = env.states[inside_mask, :2].astype(np.float32)
        sampled_pc, sampled_mask = sample_and_pad_points(points, max_points=max_points_for_pc)

        with torch.no_grad():
            pc_tensor = torch.from_numpy(sampled_pc).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(sampled_mask).unsqueeze(0).to(device)
            polygon_feat = enc_pc.encode_pc(pc_tensor, pc_mask=(mask_tensor > 0.5))

        reset_eval_assignment_state(env)

        terminated_by_env = False
        terminated_by_cap = False

        with torch.no_grad():
            for _step in range(max_steps):
                if env.current_state_idx is None or int(env.current_state_idx) < 0:
                    terminated_by_env = True
                    break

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
                action = int(probs.argmax(dim=1).item())

                _, _, _, done = env.step(action)
                if done:
                    terminated_by_env = True
                    break
            else:
                terminated_by_cap = True

        metrics = compute_eval_metrics(env)
        sil_scores.append(metrics["silhouette"])
        cluster_stds.append(metrics["cluster_std"])
        unassigned_ratios.append(metrics["unassigned_ratio"])

        if terminated_by_env:
            done_count += 1
        if terminated_by_cap:
            hit_cap_count += 1

    mean_sil = float(np.mean(sil_scores)) if sil_scores else float("nan")
    std_sil = float(np.std(sil_scores)) if sil_scores else float("nan")
    mean_cluster_std = float(np.mean(cluster_stds)) if cluster_stds else float("inf")
    std_cluster_std = float(np.std(cluster_stds)) if cluster_stds else float("inf")
    mean_unassigned_ratio = float(np.mean(unassigned_ratios)) if unassigned_ratios else float("nan")

    return {
        "actor_path": actor_path,
        "critic_path": critic_path,
        "snapshot_path": eval_ctx["snapshot_path"],
        "actor_ep": extract_episode_num(actor_path),
        "snapshot_episode": eval_ctx["episode"],
        "total_env_switches": total_env_switches,
        "num_cases": len(sil_scores),
        "num_fail_env_build": fail_count,
        "done_count": done_count,
        "hit_cap_count": hit_cap_count,
        "mean_silhouette": mean_sil,
        "std_silhouette": std_sil,
        "mean_cluster_std": mean_cluster_std,
        "std_cluster_std": std_cluster_std,
        "mean_unassigned_ratio": mean_unassigned_ratio,
    }


def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("configs", "experiments", "baseline.json"))
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()

    config = load_experiment_config(BASE_DIR, args.config)
    eval_cfg = config["eval"]
    run_ref = args.run_dir or eval_cfg["run_rel_dir"]
    if not run_ref:
        raise ValueError("run dir is required via --run-dir or eval.run_rel_dir in config")

    run_dir = resolve_path(BASE_DIR, run_ref)
    checkpoint_dir = resolve_checkpoint_dir(BASE_DIR, run_ref)
    save_dir = create_eval_save_dir(run_dir, suffix="bestckpt")
    run_manifest = load_run_manifest(run_dir) or {}
    runtime_config = run_manifest.get("config", config)
    env_cfg = runtime_config["env"]
    agent_cfg = runtime_config["agent"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actor_glob = os.path.join(checkpoint_dir, "actor_ep*.pth")
    actor_paths = sorted(
        glob.glob(actor_glob),
        key=lambda p: extract_episode_num(p) if extract_episode_num(p) is not None else 10**18
    )

    if not actor_paths:
        raise FileNotFoundError(f"체크포인트를 찾지 못했습니다: {actor_glob}")

    val_specs = make_validation_env_specs(
        num_vals=eval_cfg["num_vals"],
        seed_base=eval_cfg["fixed_val_spec_seed"],
    )

    results = []
    print(f"[INFO] total actor checkpoints: {len(actor_paths)}")
    print(f"[INFO] fixed validation seed base: {eval_cfg['fixed_val_spec_seed']}")
    print(f"[INFO] num validation envs: {len(val_specs)}")
    print(f"[INFO] config exp_name = {runtime_config['exp_name']}")

    for i, actor_path in enumerate(actor_paths, 1):
        print("\n" + "=" * 80)
        print(f"[{i}/{len(actor_paths)}] evaluating: {actor_path}")

        try:
            result = evaluate_single_checkpoint(
                actor_path=actor_path,
                val_specs=val_specs,
                device=device,
                env_cfg=env_cfg,
                pointnet_feat_dim=agent_cfg["pointnet_feat_dim"],
                max_steps=eval_cfg["max_steps"],
                backoff_edge_lengths=eval_cfg["backoff_edge_lengths"],
                max_points_for_pc=eval_cfg["max_points_for_pc"],
            )
            results.append(result)

            print(
                f"[RESULT] ep={result['actor_ep']}, "
                f"sil={result['mean_silhouette']:.4f} ± {result['std_silhouette']:.4f}, "
                f"std={result['mean_cluster_std']:.4f} ± {result['std_cluster_std']:.4f}, "
                f"unassigned={result['mean_unassigned_ratio']:.4%}, "
                f"done={result['done_count']}/{result['num_cases']}, "
                f"hit_cap={result['hit_cap_count']}/{result['num_cases']}"
            )

        except Exception as e:
            print(f"[ERROR] {actor_path}: {e}")

    if not results:
        raise RuntimeError("유효한 평가 결과가 없습니다.")

    # 기본 정렬: std 최소 -> silhouette 최대 -> unassigned 최소
    results_sorted = sorted(
        results,
        key=lambda r: (
            r["mean_cluster_std"],
            -r["mean_silhouette"],
            r["mean_unassigned_ratio"],
            r["hit_cap_count"],
        )
    )

    csv_path = os.path.join(save_dir, "checkpoint_ranking.csv")
    fieldnames = list(results_sorted[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_sorted)

    best = results_sorted[0]

    print("\n" + "#" * 80)
    print("BEST CHECKPOINT")
    print("#" * 80)
    print(f"actor_path           : {best['actor_path']}")
    print(f"critic_path          : {best['critic_path']}")
    print(f"snapshot_path        : {best['snapshot_path']}")
    print(f"actor_ep             : {best['actor_ep']}")
    print(f"total_env_switches   : {best['total_env_switches']}")
    print(f"mean_silhouette      : {best['mean_silhouette']:.4f} ± {best['std_silhouette']:.4f}")
    print(f"mean_cluster_std     : {best['mean_cluster_std']:.4f} ± {best['std_cluster_std']:.4f}")
    print(f"mean_unassigned_ratio: {best['mean_unassigned_ratio']:.4%}")
    print(f"done_count           : {best['done_count']}/{best['num_cases']}")
    print(f"hit_cap_count        : {best['hit_cap_count']}/{best['num_cases']}")
    print(f"csv ranking saved to : {csv_path}")

    print("\nTOP 10")
    for rank, r in enumerate(results_sorted[:10], 1):
        print(
            f"{rank:2d}. ep={r['actor_ep']:5d} | "
            f"std={r['mean_cluster_std']:.4f} | "
            f"sil={r['mean_silhouette']:.4f} | "
            f"unassigned={r['mean_unassigned_ratio']:.4%} | "
            f"done={r['done_count']}/{r['num_cases']} | "
            f"hit_cap={r['hit_cap_count']}/{r['num_cases']}"
        )


if __name__ == "__main__":
    main()
    
    
'''

TOP 10
 1. ep= 6445 | std=23.8228 | sil=0.3777 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 2. ep= 3376 | std=24.4150 | sil=0.3887 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 3. ep= 2318 | std=27.3710 | sil=0.3943 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 4. ep= 1514 | std=28.2019 | sil=0.4064 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 5. ep= 3762 | std=28.6985 | sil=0.3830 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 6. ep= 3976 | std=29.3544 | sil=0.3854 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 7. ep= 1509 | std=29.4990 | sil=0.3973 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 8. ep= 4700 | std=29.5803 | sil=0.3930 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
 9. ep= 1139 | std=29.7688 | sil=0.4049 | unassigned=0.0000% | done=20/20 | hit_cap=0/20
10. ep= 5406 | std=30.0747 | sil=0.3875 | unassigned=0.0000% | done=20/20 | hit_cap=0/20

'''
