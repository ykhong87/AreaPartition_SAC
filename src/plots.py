import os
import numpy as np
import matplotlib.pyplot as plt

def plot_clusters(states, episode=-1, mission_area=None, title="Clustering Result",
                  save_name=None, save_dir=".", anchor_indices=None):
    """
    states: (N, D)
      - [0]=x, [1]=y, [2]=boundary_dist
      - [3:3+K] = cluster one-hot (K개)
      - 그 뒤 feature가 더 있어도 무시함 (is_fixed, dist_to_anchor 등)
    anchor_indices: (K,) or list of flat indices (grid_points의 flat index)
    mission_area: (M,2) polygon boundary (optional)
    """

    x = states[:, 0]
    y = states[:, 1]

    # ---- K 추정: anchor_indices가 있으면 그 길이를 우선 사용 ----
    if anchor_indices is not None:
        K = int(len(anchor_indices))
    else:
        D = states.shape[1]
        K_guess = (D - 4) / 2.0
        K = int(round(K_guess)) if K_guess > 0 else 0
        K = max(K, 1)

    # ---- one-hot ONLY ----
    cluster_one_hot = states[:, 3:3+K]
    labels = np.argmax(cluster_one_hot, axis=1)

    assigned_mask = np.any(cluster_one_hot == 1.0, axis=1)
    labels[~assigned_mask] = -1

    # ---- 바깥점(폴리곤 밖)은 무조건 -1로 강제 ----
    if mission_area is not None:
        from matplotlib.path import Path as MplPath
        poly_path = MplPath(mission_area)
        inside_mask = poly_path.contains_points(np.column_stack([x, y]))
        labels[~inside_mask] = -1
    else:
        inside_mask = None

    plt.figure(figsize=(8, 8))

    # 폴리곤 경계
    if mission_area is not None:
        poly = np.vstack([mission_area, mission_area[0]])
        plt.plot(poly[:, 0], poly[:, 1], 'k--', linewidth=2)

    # ---- 클러스터별 산점도 + 범례 ----
    handles = []
    for k in range(K):
        pts_k = (labels == k)
        if np.any(pts_k):
            scatter = plt.scatter(x[pts_k], y[pts_k], alpha=0.6, s=40)
            color = scatter.get_facecolor()[0]
            count = int(np.sum(pts_k))

            handles.append(
                plt.Line2D([0], [0], marker='o', color='w',
                           label=f"Cluster {k} ({count})",
                           markerfacecolor=color, markersize=8)
            )

    # ---- 미할당(inside만) ----
    unassigned = (labels == -1)
    if inside_mask is not None:
        unassigned = unassigned & inside_mask
    if np.any(unassigned):
        plt.scatter(x[unassigned], y[unassigned], c='gray', marker='x', s=40, alpha=0.8)
        handles.append(
            plt.Line2D([0], [0], marker='x', color='gray',
                       label=f"Unassigned ({int(np.sum(unassigned))})",
                       linestyle='None', markersize=8)
        )

    # ---- 앵커 표시(범례 제외): 클러스터 색과 동일한 별표 ----
    if anchor_indices is not None:
        anchor_indices = np.array(anchor_indices, dtype=int)
        for k in range(min(K, len(anchor_indices))):
            aidx = int(anchor_indices[k])
            if aidx < 0 or aidx >= len(states):
                continue

            color = None
            pts_k = np.where(labels == k)[0]
            if len(pts_k) > 0:
                tmp = plt.scatter([x[pts_k[0]]], [y[pts_k[0]]], alpha=0.0, s=1)
                color = tmp.get_facecolor()[0]
                tmp.remove()

            if color is None:
                plt.scatter([x[aidx]], [y[aidx]], marker='*', s=260,
                            linewidths=1.5, edgecolors='k')
            else:
                plt.scatter([x[aidx]], [y[aidx]], marker='*', s=260,
                            c=[color], linewidths=1.5, edgecolors='k')

    # ---- 범례 표시(오른쪽 바깥) ----
    if len(handles) > 0:
        plt.legend(handles=handles, loc='upper left',
                   bbox_to_anchor=(1.01, 1.0), borderaxespad=0.)

    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.axis("equal")
    plt.tight_layout()

    # 저장
    if save_name is None:
        filename = f"cluster_episode_{episode + 1}.png"
    else:
        filename = f"{save_name}.png"

    os.makedirs(save_dir, exist_ok=True)
    full_path = os.path.join(save_dir, filename)
    plt.savefig(full_path, bbox_inches='tight')
    plt.close()

 

def plot_learning_curve(rewards, silhouettes, losses, save_dir, env_switch_indices=None):
    
    episodes = np.arange(len(rewards))

    if losses is None:
        losses = [0.0] * len(rewards)

    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # 첫 번째 subplot: reward + silhouette
    ax1 = axs[0]
    color1 = 'tab:blue'
    color2 = 'tab:orange'
    ax1.set_ylabel('Reward', color=color1)
    ax1.plot(episodes, rewards, color=color1, label='Reward')
    ax1.tick_params(axis='y', labelcolor=color1)

    ax1b = ax1.twinx()
    ax1b.set_ylabel('Silhouette Score', color=color2)
    ax1b.plot(episodes, silhouettes, color=color2, linestyle='--', label='Silhouette')
    ax1b.tick_params(axis='y', labelcolor=color2)

    ax1.set_title('Learning Progress: Reward & Silhouette Score')

    # 두 번째 subplot: loss
    ax2 = axs[1]
    ax2.plot(episodes, losses, color='tab:red', label='Loss')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Loss', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    ax2.grid(True)
    ax2.set_title('Loss over Episodes')
    
    # ✅ 환경 전환 시점 표시
    if env_switch_indices:
        for idx in env_switch_indices:
            for ax in axs:
                ax.axvline(x=idx+1, color='red', linestyle='--', alpha=0.4)
        # Legend 설명 추가
        axs[0].legend(['Reward', 'Env Switch'], loc='upper left')
        ax2.legend(['Silhouette'], loc='upper right')
        axs[1].legend(['Loss', 'Env Switch'], loc='upper right')

    plt.tight_layout()
 
    plt.savefig(os.path.join(save_dir, "training_results.png"))
    plt.show()
