import numpy as np
import random
from matplotlib.path import Path
import math
import os

# --- Optional dependency ---
try:
    from fast_silhouette import fast_silhouette_score, fast_cohesion_separation
except Exception:
    from sklearn.metrics import silhouette_score
    def fast_silhouette_score(X, labels):
        X, labels = np.asarray(X, dtype=np.float32), np.asarray(labels, dtype=np.int32)
        if len(X) < 3 or len(np.unique(labels)) < 2: return 0.0
        return float(silhouette_score(X, labels))

    def fast_cohesion_separation(X, labels, return_max_min=True):
        X, labels = np.asarray(X, dtype=np.float32), np.asarray(labels, dtype=np.int32)
        unique_labels = np.unique(labels)
        if len(unique_labels) < 1: return (0,0,0,0) if return_max_min else (0,0)
        
        centroids = np.array([X[labels == k].mean(axis=0) for k in unique_labels if np.any(labels==k)])
        cohesions = [np.mean(np.linalg.norm(X[labels == k] - centroids[i], axis=1)) for i, k in enumerate(unique_labels) if np.any(labels==k)]
        
        sep_vals = [np.linalg.norm(centroids[i] - centroids[j]) for i in range(len(centroids)) for j in range(i + 1, len(centroids))]
        
        cohesion = np.mean(cohesions) if cohesions else 0.0
        separation = np.mean(sep_vals) if sep_vals else 0.0
        max_cohesion = np.max(cohesions) if cohesions else 0.0
        min_separation = np.min(sep_vals) if sep_vals else 0.0

        return (cohesion, separation, max_cohesion, min_separation) if return_max_min else (cohesion, separation)

from shapely.geometry import Point, Polygon



def calculate_boundary_distances(states, mission_area):
    coords = states[:, :2]
    polygon = Polygon(mission_area)
    distances = np.array([Point(p).distance(polygon.boundary) if polygon.contains(Point(p)) else -1.0 for p in coords], dtype=np.float32)
    valid_mask = distances >= 0
    if np.any(valid_mask):
        vmin, vmax = distances[valid_mask].min(), distances[valid_mask].max()
        if vmax - vmin > 1e-6:
            distances[valid_mask] = (distances[valid_mask] - vmin) / (vmax - vmin)
    states[:, 2] = distances
    return states

class ClusteringEnv:
    def __init__(
        self,
        seed=None, num_clusters=3, grid_size=5.0,
        x_min=-100, y_min=-100, x_max=100, y_max=100,
        num_vertices=4, random_switch_on_number=30, desired_edge_length=100,
        total_env_switches=0, polygon_save_dir=None, anchor_radius=3
    ):
        if seed is not None:
            np.random.seed(seed); random.seed(seed)
        
        self.num_clusters, self.grid_size = int(num_clusters), float(grid_size)
        self.x_min, self.x_max, self.y_min, self.y_max = float(x_min), float(x_max), float(y_min), float(y_max)
        
        self.x_coords = np.arange(self.x_min, self.x_max + self.grid_size, self.grid_size)
        self.y_coords = np.arange(self.y_min, self.y_max + self.grid_size, self.grid_size)
        
        # ✅ ValueError 해결: grid_points 생성 로직을 올바르게 수정
        self.X, self.Y = np.meshgrid(self.x_coords, self.y_coords)
        self.grid_points = np.column_stack((self.X.ravel(), self.Y.ravel())).astype(np.float32)

        # --- mission area 생성 ---
        self.mission_area = self._generate_polygon_with_perturbation(
            total_env_switches, num_vertices, desired_edge_length, random_switch_on_number
        )

        # --- polygon 마스크 / grid ---
        mask = Path(self.mission_area).contains_points(self.grid_points)
        self.grid_matrix = mask.reshape(len(self.y_coords), len(self.x_coords)).astype(np.int32)
        self.inside_indices = np.where(mask)[0].astype(int)

        # --- anchor / fixed assignment 초기화 ---
        self.fixed_assignments = {}
        self.anchor_indices = np.full((self.num_clusters,), -1, dtype=int)

        # --- anchor placement ---
        if len(self.inside_indices) >= self.num_clusters:
            boundary_candidates = self._find_boundary_cells()
            print(f"[Anchor Placement] Found {len(boundary_candidates)} boundary cells as candidates.")
            candidate_pool = boundary_candidates if len(boundary_candidates) >= self.num_clusters else self.inside_indices.tolist()

            fixed_indices = np.array(
                self._pick_spread_anchors(candidate_pool, min_sep_cells=15, neighbor8=True),
                dtype=int
            )

            for k, grid_idx in enumerate(fixed_indices):
                self.anchor_indices[k] = int(grid_idx)
                self.fixed_assignments[int(grid_idx)] = k

            inside_mask_flat = mask
            for k, aidx in enumerate(fixed_indices):
                for nidx in self._get_neighbors_in_radius(int(aidx), anchor_radius, neighbor8=True):
                    if inside_mask_flat[int(nidx)] and int(nidx) not in self.fixed_assignments:
                        self.fixed_assignments[int(nidx)] = k

        # ✅ --- 여기서 저장: anchor_indices / fixed_assignments가 "존재 + 채워진 후" ---
        if polygon_save_dir:
            os.makedirs(polygon_save_dir, exist_ok=True)
            save_path = os.path.join(polygon_save_dir, f"polygon_env{total_env_switches}.npz")

            # (추천) 동일 파일 중복 저장 방지
            if not os.path.exists(save_path):
                np.savez(
                    save_path,
                    mission_area=np.array(self.mission_area, dtype=np.float32),
                    anchor_indices=np.array(self.anchor_indices, dtype=np.int32),
                    fixed_keys=np.array(list(self.fixed_assignments.keys()), dtype=np.int32),
                    fixed_vals=np.array(list(self.fixed_assignments.values()), dtype=np.int32),
                    num_clusters=np.int32(self.num_clusters),
                    grid_size=np.float32(self.grid_size),
                    x_min=np.float32(self.x_min), x_max=np.float32(self.x_max),
                    y_min=np.float32(self.y_min), y_max=np.float32(self.y_max),
                    anchor_radius=np.int32(anchor_radius),
                )

        # --- states 구성 ---
        K = self.num_clusters
        self.state_dim = 4 + 2 * K
        self.states = np.zeros((len(self.grid_points), self.state_dim), dtype=np.float32)
        self.states[:, :2] = self.grid_points
        self.states[:, 2] = float("inf")
        self.states = calculate_boundary_distances(self.states, self.mission_area)

        self.max_steps = len(self.inside_indices)
        self.reset()

    def _compute_polygon_angles(self, vertices):
        angles = []
        n = len(vertices)

        for i in range(n):
            p_prev = np.array(vertices[(i - 1) % n])
            p_curr = np.array(vertices[i])
            p_next = np.array(vertices[(i + 1) % n])

            v1 = p_prev - p_curr
            v2 = p_next - p_curr

            dot = np.dot(v1, v2)
            norm = np.linalg.norm(v1) * np.linalg.norm(v2)

            if norm == 0:
                angle = 0
            else:
                angle = np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0)))

            angles.append(angle)

        return angles

    def _find_boundary_cells(self):
        H, W = len(self.y_coords), len(self.x_coords)
        boundary_cells = []
        inside_set = set(self.inside_indices)
        for cell_idx in self.inside_indices:
            r, c = self._flat_to_rc(cell_idx)
            is_boundary = any(
                not (0 <= r + dr < H and 0 <= c + dc < W) or (self._rc_to_flat(r + dr, c + dc) not in inside_set)
                for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]
            )
            if is_boundary:
                boundary_cells.append(cell_idx)
        return boundary_cells

    def _get_neighbors_in_radius(self, flat_idx, radius, neighbor8=True):
        H, W = len(self.y_coords), len(self.x_coords)
        r0, c0 = self._flat_to_rc(flat_idx)
        neighbors = set()
        for r_offset in range(-radius, radius + 1):
            for c_offset in range(-radius, radius + 1):
                if (neighbor8 and max(abs(r_offset), abs(c_offset)) > radius) or \
                   (not neighbor8 and abs(r_offset) + abs(c_offset) > radius):
                    continue
                rr, cc = r0 + r_offset, c0 + c_offset
                if 0 <= rr < H and 0 <= cc < W: neighbors.add(self._rc_to_flat(rr, cc))
        return list(neighbors)

    def _flat_to_rc(self, flat_idx): return flat_idx // len(self.x_coords), flat_idx % len(self.x_coords)
    def _rc_to_flat(self, r, c): return r * len(self.x_coords) + c
  

    def _pick_spread_anchors(self, candidates, min_sep_cells=6, neighbor8=True, max_tries=2000):
        
        # --- 수정된 부분 시작 ---
        # min_sep_cells 값을 1씩 줄여가며 시도
        for current_sep in range(min_sep_cells, 0, -1):
            if len(candidates) < self.num_clusters:
                candidates = self.inside_indices.tolist()
                if len(candidates) < self.num_clusters: return []

            shuffled_candidates, anchors, tries = list(map(int, candidates)), [], 0
            random.shuffle(shuffled_candidates)
            
            def too_close(a, b, sep):
                ra, ca = self._flat_to_rc(a); rb, cb = self._flat_to_rc(b)
                return max(abs(ra - rb), abs(ca - cb)) < sep
                
            while tries < max_tries and len(anchors) < self.num_clusters:
                tries += 1
                if not shuffled_candidates:
                    shuffled_candidates = list(candidates); random.shuffle(shuffled_candidates)
                idx = shuffled_candidates.pop()
                if all(not too_close(idx, a, current_sep) for a in anchors):
                    anchors.append(idx)

            # 현재 sep 값으로 앵커를 모두 찾았다면 성공! 즉시 반환
            if len(anchors) == self.num_clusters:
                print(f"[Anchor Placement] Succeeded with min_sep={current_sep}.")
                return anchors
        # --- 수정된 부분 끝 ---

        # 모든 시도가 실패하면 최후의 수단으로 랜덤 배치
        print(f"[WARN] Failed to find any spread anchors. Filling randomly.")
        remain = [c for c in candidates if c not in anchors]
        random.shuffle(remain)
        anchors.extend(remain[:self.num_clusters - len(anchors)])
        return anchors[:self.num_clusters]


    def _update_anchor_features(self):
        K = self.num_clusters; anchor_start = 4 + K
        if not np.all(self.anchor_indices >= 0):
            self.states[:, anchor_start:anchor_start+K] = 0.0; return
        anchor_xy = self.grid_points[self.anchor_indices]
        d = np.linalg.norm(self.grid_points[:, None, :] - anchor_xy[None, :, :], axis=-1)
        dmax = (d[self.inside_indices].max() if len(self.inside_indices) > 0 else d.max()) + 1e-6
        self.states[:, anchor_start:anchor_start+K] = d / dmax

    def _pick_next_state(self, rewards_dict):
        unassigned = np.all(self.states[:, 3:3+self.num_clusters] == 0, axis=1)
        remaining = np.where(unassigned & (self.grid_matrix.ravel() == 1))[0]
        
        early_stop = ('silhouette' in rewards_dict and rewards_dict['silhouette'] > 0.4 and 
                      'std' in rewards_dict and rewards_dict['std'] < 1.0 and len(remaining) == 0)
        done = (self.steps >= self.max_steps or len(remaining) == 0 or early_stop)
        
        if len(remaining) > 0:
            self.current_state_idx = int(random.choice(remaining))
            return self.states[self.current_state_idx], done

        self.current_state_idx = -1
        return np.zeros(self.state_dim, dtype=np.float32), True

    def reset(self):
        K = self.num_clusters
        self.states[:, 3:3+K].fill(0.0); self.states[:, 3+K].fill(0.0)
        for grid_idx, cluster_id in self.fixed_assignments.items():
            self.states[int(grid_idx), 3 + int(cluster_id)] = 1.0
            self.states[int(grid_idx), 3+K] = 1.0
        self._update_anchor_features()
        
        self.states = calculate_boundary_distances(self.states, self.mission_area)
        self._update_anchor_features()
        
        self.steps = 0
        #self.prev_cohesion, self.prev_max_cohesion, self.prev_separation, self.prev_min_separation, self.prev_std = None, None, None, None, None
        self.prev_cohesion = None
        self.prev_max_cohesion = None
        self.prev_separation = None
        self.prev_min_separation = None
        self.prev_std = None
        self.prev_imbalance_l1 = None
        self.prev_size_gap = None
        self.prev_boundary_consistency = None
        
        unassigned = np.all(self.states[:, 3:3+K] == 0, axis=1)
        remaining = np.where(unassigned & (self.grid_matrix.ravel() == 1))[0]
        self.current_state_idx = int(random.choice(remaining)) if len(remaining) > 0 else -1

        return self.states[self.current_state_idx] if self.current_state_idx != -1 else np.zeros(self.state_dim)

    def step(self, action, episode=0):
        if self.current_state_idx == -1 or np.any(self.states[self.current_state_idx, 3:3+self.num_clusters]):
            next_state, done = self._pick_next_state({})
            if done:
                reward, rewards_dict = self.calculate_reward(episode=episode)
                return next_state, reward, rewards_dict, True

        idx = self.current_state_idx
        self.states[idx, 3 + int(action)] = 1.0
        self.steps += 1
        reward, rewards_dict = self.calculate_reward(episode=episode)
        next_state, done = self._pick_next_state(rewards_dict)
        return next_state, reward, rewards_dict, done

    def _generate_polygon_with_perturbation(self, total_env_switches, num_vertices, desired_edge_length, random_switch_on_number):
        center = ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)
        base_radius = desired_edge_length / (2 * math.sin(math.pi / num_vertices))
        perturb_radius = float(total_env_switches)
        rflag = total_env_switches >= random_switch_on_number

        for _ in range(1000):
            angles = np.linspace(0, 2 * np.pi, num_vertices, endpoint=False)
            base_vertices = [(center[0] + base_radius * np.cos(a), center[1] + base_radius * np.sin(a)) for a in angles]

            perturbed_vertices = []
            for x, y in base_vertices:
                angle = random.uniform(0, 2 * np.pi)
                r = random.uniform(0, perturb_radius) if rflag else perturb_radius
                perturbed_vertices.append((x + r * math.cos(angle), y + r * math.sin(angle)))

            xs, ys = zip(*perturbed_vertices)

            # 영역 내부 검사
            if not (self.x_min <= min(xs) and max(xs) <= self.x_max and self.y_min <= min(ys) and max(ys) <= self.y_max):
                continue

            # 🔹 각도 검사
            poly_angles = self._compute_polygon_angles(perturbed_vertices)

            if min(poly_angles) >= 20:
                return perturbed_vertices

        raise ValueError("유효한 폴리곤 생성 실패")

   
    def calculate_reward(self, episode=0):
        K = self.num_clusters
        mask = np.any(self.states[:, 3:3+K] == 1, axis=1)

        if np.sum(mask) < K:
            return 0.0, {
                'cohesion': -1.0,
                'separation': -1.0,
                'std': -1.0,
                'silhouette': -1.0,
                'imbalance_l1': 0.0,
                'size_gap': 0.0,
                'balance_score_l1': 0.0,
                'balance_score_gap': 0.0,
                'absolute_reward': 0.0
            }

        points = self.states[mask, :2]
        labels = np.argmax(self.states[mask, 3:3+K], axis=1)

        current_cohesion, current_separation, max_cohesion, min_separation = \
            fast_cohesion_separation(points, labels, return_max_min=True)

        cluster_counts = np.bincount(labels, minlength=K).astype(np.float32)
        total_assigned = float(np.sum(cluster_counts))
        target_size = total_assigned / K

        # 로그용 유지
        current_std = float(np.std(cluster_counts))

        # 핵심 1: 목표 크기 대비 평균 절대 오차
        imbalance_l1 = float(
            np.mean(np.abs(cluster_counts - target_size) / (target_size + 1e-8))
        )

        # 핵심 2: 최대-최소 클러스터 차이
        size_gap = float(
            (np.max(cluster_counts) - np.min(cluster_counts)) / (target_size + 1e-8)
        )

        try:
            current_silhouette = float(fast_silhouette_score(points, labels))
        except:
            current_silhouette = -1.0

        # 2026-03-25 OpenCode start: added boundary-consistency reward term to encourage clearer cluster borders.
        assigned_labels = np.full(self.states.shape[0], -1, dtype=np.int32)
        assigned_labels[mask] = np.argmax(self.states[mask, 3:3+K], axis=1)
        same_edges = 0
        total_edges = 0
        for flat_idx in np.where(mask & (self.grid_matrix.ravel() == 1))[0]:
            r, c = self._flat_to_rc(int(flat_idx))
            for rr, cc in ((r + 1, c), (r, c + 1)):
                if 0 <= rr < self.grid_matrix.shape[0] and 0 <= cc < self.grid_matrix.shape[1]:
                    nidx = self._rc_to_flat(rr, cc)
                    if self.grid_matrix.ravel()[nidx] != 1 or not mask[nidx]:
                        continue
                    total_edges += 1
                    if assigned_labels[flat_idx] == assigned_labels[nidx]:
                        same_edges += 1
        boundary_consistency = float(same_edges / total_edges) if total_edges > 0 else 0.0
        # 2026-03-25 OpenCode end: boundary-consistency reward term.

        reward = 0.0

        # -----------------------------
        # 1) 상대 보상
        # -----------------------------
        if self.prev_cohesion is not None:
            reward += 2.0 if current_cohesion < self.prev_cohesion else -2.0
            reward += 2.0 if max_cohesion < self.prev_max_cohesion else -2.0
            reward += 1.0 if current_separation > self.prev_separation else -1.0
            reward += 1.0 if min_separation > self.prev_min_separation else -1.0

            # std보다 직접적인 균형 지표 사용
            reward += 8.0 if imbalance_l1 < self.prev_imbalance_l1 else -8.0
            reward += 4.0 if size_gap < self.prev_size_gap else -4.0
            reward += 1.0 if boundary_consistency > self.prev_boundary_consistency else -1.0

        # -----------------------------
        # 2) 절대 보상
        # -----------------------------
        balance_score_l1 = 1.0 / (1.0 + imbalance_l1)
        balance_score_gap = 1.0 / (1.0 + size_gap)

        w_sil = 4.0
        w_balance_l1 = 12.0
        w_balance_gap = 8.0
        w_boundary = 1.5

        absolute_reward = (
            w_sil * current_silhouette
            + w_balance_l1 * balance_score_l1
            + w_balance_gap * balance_score_gap
            + w_boundary * boundary_consistency
        )

        total_reward = reward + 0.25 * absolute_reward

        # 이전값 업데이트
        self.prev_cohesion = current_cohesion
        self.prev_max_cohesion = max_cohesion
        self.prev_separation = current_separation
        self.prev_min_separation = min_separation
        self.prev_std = current_std
        self.prev_imbalance_l1 = imbalance_l1
        self.prev_size_gap = size_gap
        self.prev_boundary_consistency = boundary_consistency

        return total_reward, {
            'cohesion': current_cohesion,
            'separation': current_separation,
            'std': current_std,
            'silhouette': current_silhouette,
            'imbalance_l1': imbalance_l1,
            'size_gap': size_gap,
            'balance_score_l1': balance_score_l1,
            'balance_score_gap': balance_score_gap,
            'boundary_consistency': boundary_consistency,
            'absolute_reward': absolute_reward
        }
