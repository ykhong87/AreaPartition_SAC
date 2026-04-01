# train.py
# 2026.01.20 특정 환경에서 stuck 될 경우 빼내는 로직 추가 >> 포기 >> 이 코드에서 아예 없앴음 
# 2026.01.23 alpha_loss 수정
# 2026.01.26 리워드 수정 (하이브리드 리워드 : 절대 보상 + 상대 보상, 예전까지는 상대보상만 있었다)
#            & 조건 충족환경전환 3에서 1로
# 2026.01.27 실루엣 엄청 안높아도 연결만 되면 스위칭 되게 하는 조건 추가... 하지만 이게 결코 해결책은 아니다 
# 2026.01.29 앵커포인트 주면 3개까지는 함께 고정하는 방식으로 문제를 보다 쉽게 해봄 
#            & 이미 쉬운 문제라 실루엣 스코어가 높기 때문에 기존의 실루엣 계수의 값만 가지고 환경을 전환하는 방식은 사용하지 않음
#            & 스위칭 조건을 2가지 중 하나만 만족하면 되도록 변경 (아주 높은 실루엣 계수 or 실루엣계수는 낮아도 모두 connect라면)
#            $ min_sep_cells 값을 15 셀로 최대한 벌림 
# 2026.01.30 앵커 포인트는 도형의 경계에서만 생기도록 수정 
#            & 너무 많은 경우가 std는 엉망인데 통과되서 std를 맞출수 있는지 체크해보자. 이때 connectivity 도 요구하면 너무 무리일것 같아 일단 패스 

# TODO : 같은 에피소드에 100 에피소드 이상 머물러 있었으면 패스
# TODO : 리워드에서 std를 좀더 크게 해보자 

# TODO : 시간 기반 환경 전환 강제 (목적 : 최대한 많이 보게 하려고, 단점 : 하지만 실패한 환경에서 얻은 경험은 어떻게? HER를 적용할수도 없고...)
# CHECK : start pos가 추가 되면서 connectivity도 추가해야하나? 
# CHECK : 쉽게가려면 고정 셀의 크기를 늘렸어야?
# TODO : 점점 어려워 지는 커리큘럼에 min_sep_cells도 가까워지는 경우를 넣어야 

# TODO : 0으로 패딩하는것에 주의해야. 

# DISCUSSION : SAC는 DQN에 비해 무섭도록 빨리 수렴하는데 탐험이 오히려 덜하다 
# DISCUSSION : PointNET의 성능 문제 인가?
# DISCUSSION : 리플레이버퍼의 크기를 늘려야 하나? 혹은 커리큘럼 러닝에서 복습이 반드시 필요한가?
# DISCUSSION : anchor 포인트에 대한 정보를 전혀 모르는것 같다
# DISCUSSION : 랜덤한 순서 결정이 문제인걸까?

import os
import sys
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
from collections import deque
from clustering_env import ClusteringEnv, calculate_boundary_distances
from sklearn.cluster import KMeans
from plots import plot_clusters, plot_learning_curve
from fast_silhouette import fast_silhouette_score
from utils import count_connected_components
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import connected_components
from itertools import count
import pandas as pd
from scipy.ndimage import binary_erosion

import glob 
from matplotlib.path import Path

import re
from experiment_config import load_experiment_config
from run_context import get_training_run_context, write_run_manifest, write_run_note
 
def compute_cluster_size_std(states, num_clusters):
    cluster_one_hot = states[:, 3 : 3 + num_clusters]  # (N, K)
    labels = np.argmax(cluster_one_hot, axis=1)

    assigned_mask = np.any(cluster_one_hot == 1, axis=1)
    labels[~assigned_mask] = -1
    mask = labels != -1

    if np.sum(mask) < num_clusters:
        return None

    cluster_sizes = []
    for k in range(num_clusters):
        cluster_sizes.append(np.sum(labels[mask] == k))

    return float(np.std(cluster_sizes))
 

 

def sample_and_pad_points(points, max_points=1000):
    """
    points: (N, 2) numpy array
    return:
      padded: (max_points, 2)
      mask:   (max_points,)  1=valid, 0=pad
    """
    N = len(points)
    padded = np.zeros((max_points, 2), dtype=np.float32)
    mask   = np.zeros((max_points,), dtype=np.float32)

    if N >= max_points:
        idx = np.random.choice(N, max_points, replace=False)
        padded[:] = points[idx]
        mask[:] = 1.0
    else:
        padded[:N] = points
        mask[:N] = 1.0

    return padded, mask

# 🔸 Input Transform Net (KxK matrix)
class InputTransformNet(nn.Module):
    def __init__(self, K=2):
        super().__init__()
        self.K = K
        self.mlp = nn.Sequential(
            nn.Conv1d(K, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1),
            nn.ReLU(),
            nn.Conv1d(128, 1024, 1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, K * K)
        )
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.eye(K).view(-1))

    def forward(self, x, mask=None):   # ✅ mask 추가
        B = x.size(0)
        x = self.mlp(x)  # (B,1024,N)

        if mask is not None:
            m = mask.unsqueeze(1).to(device=x.device, dtype=torch.bool)  # (B,1,N)
            x = x.masked_fill(~m, float("-inf"))

        x = torch.max(x, 2)[0]
        x = self.fc(x)
        return x.view(B, self.K, self.K)

# 🔸 Feature Transform Net (64x64 matrix)
class FeatureTransformNet(nn.Module):
    def __init__(self, K=64):
        super().__init__()
        self.K = K
        self.mlp = nn.Sequential(
            nn.Conv1d(K, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1),
            nn.ReLU(),
            nn.Conv1d(128, 1024, 1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, K * K)
        )
        self.fc[-1].weight.data.zero_()
        self.fc[-1].bias.data.copy_(torch.eye(K).view(-1))

    def forward(self, x, mask=None):   # ✅ mask 추가
        B = x.size(0)
        x = self.mlp(x)  # (B,1024,N)

        if mask is not None:
            m = mask.unsqueeze(1).to(device=x.device, dtype=torch.bool)
            x = x.masked_fill(~m, float("-inf"))

        x = torch.max(x, 2)[0]
        x = self.fc(x)
        return x.view(B, self.K, self.K)

# 🔸 Full PointNet Feature Extractor
class PointNetFeatureExtractor(nn.Module):
    def __init__(self, input_dim=2, global_feat_dim=1024, with_transform=True):
        super().__init__()
        self.with_transform = with_transform
        self.input_transform = InputTransformNet(K=input_dim)
        self.feature_transform = FeatureTransformNet(K=64)

        self.mlp1 = nn.Sequential(
            nn.Conv1d(input_dim, 64, 1),
            nn.ReLU()
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.ReLU(),
            nn.Conv1d(128, global_feat_dim, 1),
            nn.ReLU()
        )

    def forward(self, point_cloud, mask=None):
        x = point_cloud.transpose(1, 2)  # (B,2,N)

        if self.with_transform:
            transform = self.input_transform(x, mask=mask)   # ✅
            x = torch.bmm(transform, x)

        x = self.mlp1(x)

        if self.with_transform:
            f_transform = self.feature_transform(x, mask=mask)  # ✅
            x = torch.bmm(f_transform, x)

        x = self.mlp2(x)

        if mask is not None:
            m = mask.unsqueeze(1).to(device=x.device, dtype=torch.bool)
            x = x.masked_fill(~m, float("-inf"))

        global_feat = torch.max(x, 2)[0]
        return global_feat
    
'''
class PrioritizedReplayBuffer:
    def __init__(self, capacity=10000, alpha=0.6):
        self.capacity = capacity
        self.buffer = []
        self.priorities = []
        self.alpha = alpha
        self.pos = 0

    def push(self, state, action, reward, next_state, done, point_cloud, point_mask):
        max_priority = max(self.priorities, default=1.0)
        data = (state, action, reward, next_state, done, point_cloud, point_mask)

        if len(self.buffer) < self.capacity:
            self.buffer.append(data)
            self.priorities.append(max_priority)
        else:
            self.buffer[self.pos] = data
            self.priorities[self.pos] = max_priority
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) == 0:
            return [], [], [], [], [], [], [], [], []

        priorities = np.array(self.priorities)
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)

        states, actions, rewards, next_states, dones, point_clouds, point_masks = zip(*samples)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            list(point_clouds),    # list 유지
            list(point_masks),     # ✅ list 유지
            indices,
            weights
        )



    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6  # 0 방지

    def __len__(self):
        return len(self.buffer)
'''
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.buffer = []
        self.env_ids = []
        self.quarantined = []
        self.pos = 0

    def push(self, state, action, reward, next_state, done, point_cloud, point_mask, env_id):
        data = (state, action, reward, next_state, done, point_cloud, point_mask)

        if len(self.buffer) < self.capacity:
            self.buffer.append(data)
            self.env_ids.append(env_id)
            self.quarantined.append(False)
        else:
            self.buffer[self.pos] = data
            self.env_ids[self.pos] = env_id
            self.quarantined[self.pos] = False
        self.pos = (self.pos + 1) % self.capacity

    def quarantine_env(self, env_id):
        quarantined_count = 0
        for idx, stored_env_id in enumerate(self.env_ids):
            if stored_env_id == env_id and not self.quarantined[idx]:
                self.quarantined[idx] = True
                quarantined_count += 1
        return quarantined_count

    def active_size(self):
        return sum(1 for flag in self.quarantined if not flag)

    def sample(self, batch_size):
        eligible_indices = [idx for idx, is_quarantined in enumerate(self.quarantined) if not is_quarantined]
        if len(eligible_indices) == 0:
            return [], [], [], [], [], [], []

        batch_size = min(batch_size, len(eligible_indices))
        indices = np.random.choice(eligible_indices, batch_size, replace=False)
        samples = [self.buffer[idx] for idx in indices]

        states, actions, rewards, next_states, dones, point_clouds, point_masks = zip(*samples)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            list(point_clouds),
            list(point_masks)
        )

    def __len__(self):
        return len(self.buffer)

# === Discrete SAC: Actor/ Critic (외부 PointNet 특징을 concat) ===
class ActorMLP(nn.Module):
    def __init__(self, input_dim, action_dim): # input = state + pointnet_feature
        super().__init__()
        self.ln_in = nn.LayerNorm(input_dim) # 입력 정규화 
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        x = self.ln_in(x)
        logits = self.net(x)                 
        log_probs = F.log_softmax(logits, dim=-1)  # SAC 사용을 위한 로그 소프트맥스
        probs = torch.exp(log_probs)               # 소프트맥스결과, 확률계산, 합=1 
        return probs, log_probs, logits

class CriticQWithPointNet(nn.Module):
    def __init__(self, state_dim, action_dim, pointnet_feat_dim=32, x_min=-100, x_max=100, y_min=-100, y_max=100):
        super().__init__()
        self.pointnet = PointNetFeatureExtractor(input_dim=2, global_feat_dim=pointnet_feat_dim)
        self.pointnet_feat_dim = pointnet_feat_dim

        input_dim = state_dim + pointnet_feat_dim
        self.q1 = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

    def q_from_concat(self, x):  # 액터 업데이트시 사용 
        # x: (B, state_dim + pointnet_feat_dim)
        return self.q1(x), self.q2(x)

    @staticmethod
    def _feat_norm(feat):
        return F.normalize(feat, p=2, dim=1)

    def encode_pc(self, pc, pc_mask=None):
        if pc_mask is not None:
            valid_rows = pc_mask.reshape(pc_mask.shape[0], -1).any(dim=1)
            if not torch.all(valid_rows):
                feat = torch.zeros((pc.shape[0], self.pointnet_feat_dim), device=pc.device, dtype=pc.dtype)
                if torch.any(valid_rows):
                    pc_valid = pc[valid_rows].clone()
                    pc_valid[:, :, 0] = (pc_valid[:, :, 0] - self.x_min) / (self.x_max - self.x_min + 1e-8)
                    pc_valid[:, :, 1] = (pc_valid[:, :, 1] - self.y_min) / (self.y_max - self.y_min + 1e-8)
                    feat_valid = self.pointnet(pc_valid, mask=pc_mask[valid_rows])
                    feat[valid_rows] = self._feat_norm(feat_valid)
                return feat

        pc = pc.clone()
        pc[:, :, 0] = (pc[:, :, 0] - self.x_min) / (self.x_max - self.x_min + 1e-8)
        pc[:, :, 1] = (pc[:, :, 1] - self.y_min) / (self.y_max - self.y_min + 1e-8)

        feat = self.pointnet(pc, mask=pc_mask)  # ✅ mask 전달
        return self._feat_norm(feat)

    def forward(self, states, pc, pc_mask=None):
        feat = self.encode_pc(pc, pc_mask=pc_mask)
        x = torch.cat([states, feat], dim=-1)
        return self.q1(x), self.q2(x)


# ----- SAC Agent (외부 PointNet 사용) -----
class GlobalSACAgent:
    def __init__(self, state_dim, action_dim, x_min=-100, y_min=-100, x_max=100, y_max=100,
                 num_episodes=2000, use_pointnet=True, pointnet_feat_dim=32,
                 gamma=0.95, batch_size=128, replay_buffer_capacity=10000,
                 update_target_steps=300, actor_lr=1e-4, critic_lr=1e-4,
                 alpha_lr=5e-5, weight_decay=1e-4, target_entropy_scale=0.4):
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 좌표 정규화용 범위
        self.x_min, self.y_min, self.x_max, self.y_max = x_min, y_min, x_max, y_max

        self.pointnet_feat_dim = pointnet_feat_dim

        # Actor는 그대로 (입력 = state_dim + pointnet_feat_dim)
        input_dim = state_dim + self.pointnet_feat_dim
        self.actor = ActorMLP(input_dim, action_dim).to(self.device)

        # ✅ Q에 PointNet 내장된 크리틱으로 교체
        self.critic        = CriticQWithPointNet(state_dim, action_dim, self.pointnet_feat_dim,
                                x_min=self.x_min,
                                x_max=self.x_max,
                                y_min=self.y_min,
                                y_max=self.y_max).to(self.device)
        self.critic_target = CriticQWithPointNet(state_dim, action_dim, self.pointnet_feat_dim,
                                x_min=self.x_min,
                                x_max=self.x_max,
                                y_min=self.y_min,
                                y_max=self.y_max).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval()

        # 옵티마이저 정리 (PointNet용 옵티마이저 삭제)
        self.actor_opt  = optim.AdamW(self.actor.parameters(),  lr=actor_lr, amsgrad=True, weight_decay=weight_decay)
        self.critic_opt = optim.AdamW(self.critic.parameters(), lr=critic_lr, amsgrad=True, weight_decay=weight_decay)

        # 엔트로피 타깃(반드시 음수)
        # ===== Entropy / Alpha (Discrete SAC) =====
        self.log_alpha = torch.tensor(0.0, requires_grad=True, device=self.device)
        # 2026-03-25 OpenCode start: stabilized alpha optimization during long training.
        self.alpha_opt = optim.Adam([self.log_alpha], lr=alpha_lr)

        # target_entropy는 logπ 기반(alpha loss)에 넣을 값이라 "음수(-H_target)"로 두는 게 정석
        # (action_dim=K 일 때 H_target ≈ 0.1*log(K) 정도로 유도)
        self.target_entropy = -target_entropy_scale * math.log(action_dim)
        # 2026-03-25 OpenCode end: stabilized alpha optimization during long training.



        # 기타
        self.gamma = gamma
        self.batch_size = batch_size
        self.replay_buffer = ReplayBuffer(replay_buffer_capacity)
        self.buffer_capacity = self.replay_buffer.capacity   # ★ 추가
        self.update_target_steps = update_target_steps
        self.step_count = 0

        # 로깅 (이름 유지)
        self.ddqn_log = []

    '''
    def remember(self, states, actions, rewards, next_states, dones, point_clouds):
        for i in range(len(states)):
            self.replay_buffer.push(states[i], actions[i], rewards[i], next_states[i], dones[i], point_clouds[i])
    '''
    def remember_many(self, states, actions, rewards, next_states, dones, point_clouds, point_masks, env_id):
        for i in range(len(states)):
            self.replay_buffer.push(
                states[i], actions[i], rewards[i], next_states[i], dones[i],
                point_clouds[i], point_masks[i], env_id
            )

    @property
    def alpha(self): return self.log_alpha.exp()

    def _norm_xy(self, s):
        s = s.clone()
        s[:, 0] = (s[:, 0]-self.x_min)/(self.x_max-self.x_min+1e-8)
        s[:, 1] = (s[:, 1]-self.y_min)/(self.y_max-self.y_min+1e-8)
        return s

    # 실행 시: precomputed polygon_feat(DETACH) 받아 concat → 샘플/greedy
    def select_actions(self, states, polygon_feat=None, point_clouds=None, point_masks=None, eval_mode=False):
        s = torch.FloatTensor(states).to(self.device)
        s = self._norm_xy(s)

        if polygon_feat is not None:
            polygon_feat = polygon_feat if isinstance(polygon_feat, torch.Tensor) else torch.FloatTensor(polygon_feat)
            polygon_feat = polygon_feat.to(self.device)

        if polygon_feat is None and point_clouds is not None:
            pc = point_clouds if isinstance(point_clouds, torch.Tensor) else torch.FloatTensor(point_clouds)
            pc = pc.to(self.device)

            if point_masks is not None:
                pm = point_masks if isinstance(point_masks, torch.Tensor) else torch.FloatTensor(point_masks)
                pm = pm.to(self.device)
                pm = (pm > 0.5)
            else:
                pm = None

            with torch.no_grad():
                polygon_feat = self.critic.encode_pc(pc, pc_mask=pm)

        if polygon_feat.dim() == 2 and polygon_feat.size(0) == 1:
            polygon_feat = polygon_feat.expand(s.size(0), -1)

        x_new = torch.cat([s, polygon_feat], dim=-1)  # CONCAT

        with torch.no_grad():
            probs, log_probs, logits = self.actor(x_new)  # 액터 실행 

        if eval_mode:
            return probs.argmax(dim=1).cpu().numpy()  # 평가시 행동을 가장 확률이 큰 값으로 그리디하게 선택
        
        probs_np = probs.cpu().numpy()
        return np.array([np.random.choice(self.action_dim, p=p) for p in probs_np])  # 학습시 행동을 확률적으로 샘플링하여 선택 

    def train_step(self, log_analysis=False):
        min_size = int(self.buffer_capacity * 0.05)
        if self.replay_buffer.active_size() < min_size:
            return None
        states, actions, rewards, next_states, dones, point_clouds, point_masks = \
            self.replay_buffer.sample(self.batch_size)

        states      = torch.FloatTensor(states).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        actions     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        dones       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # 좌표 정규화
        states      = self._norm_xy(states)
        next_states = self._norm_xy(next_states)

        assert torch.isfinite(states).all(), "states contained non-finite values"
        assert torch.isfinite(next_states).all(), "next_states contained non-finite values"

        # pc 배치 텐서
        pc_tensor = torch.stack([torch.FloatTensor(pc).to(self.device) for pc in point_clouds])   # (B,N,2)
        mask_tensor = torch.stack([torch.FloatTensor(m).to(self.device) for m in point_masks])    # (B,N)
        mask_tensor = (mask_tensor > 0.5)

        # --------- ① 현재 상태 Q(s,a) ---------
        q1, q2 = self.critic(states, pc_tensor, pc_mask=mask_tensor)
        q1_a, q2_a = q1.gather(1, actions), q2.gather(1, actions)

        # --------- ② 타깃 계산 ---------
        with torch.no_grad():
            q1_t, q2_t = self.critic_target(next_states, pc_tensor, pc_mask=mask_tensor)
            q_min_t = torch.min(q1_t, q2_t)

            feat_next = self.critic_target.encode_pc(pc_tensor, pc_mask=mask_tensor)
            x_next    = torch.cat([next_states, feat_next], dim=-1)
            next_probs, next_log_probs, _ = self.actor(x_next)

            v_next  = (next_probs * (q_min_t - self.alpha * next_log_probs)).sum(dim=1, keepdim=True)
            targets = rewards + self.gamma * (1 - dones) * v_next

        # --------- ③ 크리틱 로스 ---------
        loss_q1 = F.mse_loss(q1_a, targets)
        loss_q2 = F.mse_loss(q2_a, targets)
        critic_loss = 0.5 * (loss_q1 + loss_q2)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_value_(self.critic.parameters(), 100)
        self.critic_opt.step()

        # --------- ④ 액터 업데이트 ---------
        with torch.no_grad():
            feat_a = self.critic.encode_pc(pc_tensor, pc_mask=mask_tensor)
        x_a = torch.cat([states, feat_a], dim=-1)

        probs, log_probs, _ = self.actor(x_a)
        with torch.no_grad():
            q1_pi, q2_pi = self.critic.q_from_concat(x_a)
            q_min = torch.min(q1_pi, q2_pi)
        actor_loss = (probs * (self.alpha * log_probs - q_min)).sum(dim=1).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_value_(self.actor.parameters(), 100)
        self.actor_opt.step()

        # --------- ⑤ 알파 업데이트 ---------
        entropy_term = -(probs * log_probs).sum(dim=1).detach()
        H_target = -self.target_entropy
        alpha_loss = -(self.log_alpha * (H_target - entropy_term)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        # 2026-03-25 OpenCode start: clamp alpha range to reduce late-training instability.
        with torch.no_grad():
            self.log_alpha.clamp_(min=-5.0, max=0.5)
        # 2026-03-25 OpenCode end: clamp alpha range to reduce late-training instability.

        E_logp = (probs * log_probs).sum(dim=1).detach()

        # --------- ⑥ 타깃 네트워크 EMA ---------
        self.step_count += 1
        if self.step_count % self.update_target_steps == 0:
            TAU = 0.005
            with torch.no_grad():
                for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
                    tp.data.mul_(1 - TAU).add_(p.data, alpha=TAU)

        if log_analysis:
            with torch.no_grad():
                self.ddqn_log.append({
                    "critic_loss": float(critic_loss.item()),
                    "actor_loss": float(actor_loss.item()),
                    "alpha": float(self.alpha.item())
                })

        return {
            "loss": (critic_loss.item() + actor_loss.item()) / 2.0,
            "E_logp_mean": E_logp.mean().item(),
            "alpha": self.alpha.item()
        }

    def save_log(self, filepath="sac_log.csv"):
        if self.ddqn_log:
            df = pd.DataFrame(self.ddqn_log)
            df.to_csv(filepath, index=False)
            print(f"SAC 로그 저장 완료: {filepath}")




# ----- Main Training Loop -----
if __name__ == '__main__':
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("configs", "experiments", "baseline.json"))
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    config = load_experiment_config(BASE_DIR, args.config)
    env_cfg = config["env"]
    agent_cfg = config["agent"]
    train_cfg = config["train"]

    global_seed = train_cfg.get("global_seed")
    if global_seed is not None:
        random.seed(global_seed)
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(global_seed)

    RUN_CTX = get_training_run_context(BASE_DIR, experiment_name=config["exp_name"], run_id=args.run_id)
    SAVE_DIR = RUN_CTX["run_dir"]
    CURRI_DIR = RUN_CTX["curriculum_dir"]
 
    num_episodes = train_cfg["num_episodes"]
    max_steps = train_cfg["max_steps"]

    train_env = ClusteringEnv(x_min=env_cfg["x_min"], y_min=env_cfg["y_min"], x_max=env_cfg["x_max"], y_max=env_cfg["y_max"], num_vertices=env_cfg["num_vertices"],
            random_switch_on_number = env_cfg["random_switch_on_number"],
            desired_edge_length = env_cfg["desired_edge_length"],
            total_env_switches=0,
            polygon_save_dir=SAVE_DIR,
            anchor_radius=env_cfg["anchor_radius"]
        )

    action_dim = train_env.num_clusters
    state_dim = train_env.state_dim

    agent = GlobalSACAgent(
        state_dim,
        action_dim,
        x_min=train_env.x_min, y_min=train_env.y_min, x_max=train_env.x_max, y_max=train_env.y_max,
        num_episodes=num_episodes,
        use_pointnet=True,
        pointnet_feat_dim=agent_cfg["pointnet_feat_dim"],
        gamma=agent_cfg["gamma"],
        batch_size=agent_cfg["batch_size"],
        replay_buffer_capacity=agent_cfg["replay_buffer_capacity"],
        update_target_steps=agent_cfg["update_target_steps"],
        actor_lr=agent_cfg["actor_lr"],
        critic_lr=agent_cfg["critic_lr"],
        alpha_lr=agent_cfg["alpha_lr"],
        weight_decay=agent_cfg["weight_decay"],
        target_entropy_scale=agent_cfg["target_entropy_scale"],
    )

    episode_rewards = []
    episode_silhouettes = []
    best_sil_score = -1
    episode_losses = []

    used_seeds = []  # ← 사용된 seed 저장용 리스트
    current_seed = random.randint(0, 1000000)
    used_seeds.append(current_seed)
    total_env_switches = 0
    successful_env_switches = 0
    episode = 0
    success_counter = 0
    env_switch_indices = []

    COLLECT_K = train_cfg["collect_k"] or action_dim
    E_logp_mean, alpha_val = None, None
 
    episodes_since_last_switch = 0  # 마지막 전환 후 에피소드 카운터
    forced_switch_count = 0         # 강제 전환 횟수 카운터
    min_episodes_before_timeout = train_cfg["min_episodes_before_timeout"]
    timeout_patience = train_cfg["timeout_patience"]
    min_sil_improve = train_cfg["min_sil_improve"]
    min_imbalance_improve = train_cfg["min_imbalance_improve"]
    quarantine_on_forced_timeout = train_cfg["replay_quarantine_on_forced_timeout"]
    best_sil_since_switch = -float("inf")
    best_imbalance_since_switch = float("inf")
    last_sil_improve_episode = 0
    last_imbalance_improve_episode = 0

    manifest_path = write_run_manifest(
        SAVE_DIR,
        {
            "experiment_name": RUN_CTX["experiment_name"],
            "run_id": RUN_CTX["run_id"],
            "run_dir": SAVE_DIR,
            "curriculum_dir": CURRI_DIR,
            "config": config,
            "num_episodes": num_episodes,
            "max_steps": max_steps,
            "env": env_cfg,
            "agent": {**agent_cfg, "action_dim": action_dim, "state_dim": state_dim},
            "curriculum": train_cfg,
        },
    )
    note_path = write_run_note(
        SAVE_DIR,
        {
            "experiment_name": RUN_CTX["experiment_name"],
            "run_id": RUN_CTX["run_id"],
            "run_dir": SAVE_DIR,
            "curriculum_dir": CURRI_DIR,
            "config": config,
            "num_episodes": num_episodes,
            "max_steps": max_steps,
            "env": env_cfg,
            "agent": {**agent_cfg, "action_dim": action_dim, "state_dim": state_dim},
            "curriculum": train_cfg,
        },
    )
    print(f"[RUN] experiment={RUN_CTX['experiment_name']} run_id={RUN_CTX['run_id']}")
    print(f"[RUN] output dir: {SAVE_DIR}")
    print(f"[RUN] manifest: {manifest_path}")
    print(f"[RUN] note: {note_path}")

    while episode < num_episodes: 
        ################################################################################
        train_env = ClusteringEnv(
            seed=current_seed,
            x_min=env_cfg["x_min"], y_min=env_cfg["y_min"], x_max=env_cfg["x_max"], y_max=env_cfg["y_max"],
            num_vertices=env_cfg["num_vertices"],
            random_switch_on_number = env_cfg["random_switch_on_number"],
            desired_edge_length = env_cfg["desired_edge_length"],
            total_env_switches=total_env_switches,
            polygon_save_dir=SAVE_DIR,  # ✅ 다각형 저장 경로 전달
            anchor_radius=env_cfg["anchor_radius"]
        )
        current_env_id = total_env_switches
        ###############################################################################
        
        # 🔹 PointNet feature 계산은 한 번만 수행
        inside_mask = train_env.grid_matrix.ravel() == 1
        polygon_inside_points = train_env.states[inside_mask, :2]

        sampled_pc, sampled_mask = sample_and_pad_points(polygon_inside_points, max_points=1000)
        # polygon_feat도 mask 포함해서 산출
        pc_tensor   = torch.FloatTensor(sampled_pc).unsqueeze(0).to(agent.device)
        mask_tensor = torch.FloatTensor(sampled_mask).unsqueeze(0).to(agent.device)
        with torch.no_grad():
            polygon_feat = agent.critic.encode_pc(pc_tensor, pc_mask=(mask_tensor > 0.5)).detach()

            # ✅ 환경별 polygon feature 저장
            feat_path = os.path.join(SAVE_DIR, f"polygon_feat_env{total_env_switches}.npy")
            np.save(feat_path, polygon_feat.squeeze(0).cpu().numpy().astype(np.float32))

        assert torch.isfinite(polygon_feat).all(), "precomputed polygon_feat contained non-finite values"

      #  train_env.states[train_env.grid_matrix.ravel() == 1, 2] = -1

        total_reward = 0
        episode_loss = []
        passed_sparse_thresholds = set()

        # ✅ 배치 캐시
        batch_states, batch_actions, batch_rewards = [], [], []
        batch_next_states, batch_dones, batch_pcs, batch_masks = [], [], [], []

        for step in count():
            current_state = train_env.states[train_env.current_state_idx]

            action = agent.select_actions(
                current_state.reshape(1, -1),
                polygon_feat=polygon_feat
            )[0]

            next_state, reward, rewards_dict, done = train_env.step(action, episode=episode)

            # 1) 캐시에만 담기
            batch_states.append(current_state)
            batch_actions.append(action)
            batch_rewards.append(reward)
            batch_next_states.append(next_state)
            batch_dones.append(done)
            batch_pcs.append(sampled_pc)
            batch_masks.append(sampled_mask)   # 에피소드 동안 동일 pc
            

            # 2) 10개 모이거나 에피소드 종료 시 → 버퍼에 몰아넣고 '한 번' 업데이트
            if (len(batch_states) >= COLLECT_K) or done:
                agent.remember_many(
                    batch_states, batch_actions, batch_rewards,
                    batch_next_states, batch_dones,
                    batch_pcs, batch_masks,
                    env_id=current_env_id,
                )

                train_result = agent.train_step(log_analysis=True)
                if train_result is not None:
                    episode_loss.append(train_result["loss"])
                    E_logp_mean = train_result["E_logp_mean"]
                    alpha_val   = train_result["alpha"]

                # 캐시 비우기
                batch_states.clear(); batch_actions.clear(); batch_rewards.clear()
                batch_next_states.clear(); batch_dones.clear(); batch_pcs.clear(); batch_masks.clear()

            # 6. 출력 및 종료 체크
            reward_details = ' | '.join([f'{k}: {v:6.3f}' for k, v in rewards_dict.items()])
            total_reward += reward
            reward_info = f'Reward: {reward:.3f} | {reward_details}'
            sys.stdout.write(f'\r[Episode {episode+1}/{num_episodes}] Step {step+1} | {reward_info}')

            if done:
                print(f"\nEpisode {episode+1} finished after {step+1} steps with total reward {total_reward:.2f}")
                break

        #labels = train_env.states[:, 2].astype(np.int32)
        points = train_env.states[:, :2].astype(np.float32)

        cluster_one_hot = train_env.states[:, 3 : 3 + train_env.num_clusters]
        labels = np.argmax(cluster_one_hot, axis=1)

        assigned_mask = np.any(cluster_one_hot == 1, axis=1)
        labels[~assigned_mask] = -1

        # 마스크
        mask = labels != -1
        try:
            sil_score = fast_silhouette_score(points[mask], labels[mask])
        except:
            sil_score = -1.0

        # =============================================================================
        # 🟢 환경 전환을 위한 성공 조건 (Success Condition for Curriculum)
        # =============================================================================
        
        # --- 1) 실루엣 점수 조건 (Silhouette Score) ---
        # 학습이 진행됨에 따라 점차 높은 실루엣 점수를 요구
        sil_threshold_start = train_cfg["sil_threshold_start"]
        sil_threshold_end = train_cfg["sil_threshold_end"]
        switches_to_reach_max = train_cfg["switches_to_reach_max"]
        progress = min(successful_env_switches / switches_to_reach_max, 1.0)
        
        current_sil_threshold = sil_threshold_start + (sil_threshold_end - sil_threshold_start) * progress
        sil_ok = sil_score > current_sil_threshold

        # --- 2) 클러스터 균형 조건 (Cluster Balance - STD) ---
        # 학습이 진행됨에 따라 점차 엄격한 균형(낮은 std)을 요구
        '''
        std_threshold_start = 15.0 # 초기: 너그러운 기준
        std_threshold_end = 7.0    # 최종: 엄격한 기준
        '''
        std_threshold_start = train_cfg["std_threshold_start"]
        std_threshold_end = train_cfg["std_threshold_end"]
        
        current_std_threshold = std_threshold_start - (std_threshold_start - std_threshold_end) * progress
        
        '''
        cluster_counts = np.bincount(labels[mask], minlength=train_env.num_clusters)
        current_std = float(np.std(cluster_counts))
        std_ok = current_std < current_std_threshold
        '''
        cluster_counts = np.bincount(labels[mask], minlength=train_env.num_clusters).astype(np.float32)
        current_std = float(np.std(cluster_counts))
        total_assigned_points = float(np.sum(mask))
        target_size = total_assigned_points / train_env.num_clusters

        imbalance_l1 = float(
            np.mean(np.abs(cluster_counts - target_size) / (target_size + 1e-8))
        )
        size_gap = float(
            (np.max(cluster_counts) - np.min(cluster_counts)) / (target_size + 1e-8)
        )

        imbalance_threshold_start = train_cfg["imbalance_threshold_start"]
        imbalance_threshold_end = train_cfg["imbalance_threshold_end"]
        current_imbalance_threshold = (
            imbalance_threshold_start
            - (imbalance_threshold_start - imbalance_threshold_end) * progress
        )

        balance_ok = imbalance_l1 < current_imbalance_threshold

        # --- 3) 최소 점유율 조건 (Minimum Ratio) ---
        # 모든 클러스터가 최소한의 영역은 차지해야 함
        total_assigned_points = np.sum(mask)
        cluster_ratios = cluster_counts / (total_assigned_points + 1e-8)
        # 각 클러스터가 전체의 (1/클러스터개수)의 50% 이상은 차지해야 한다는 의미. (예: 3개 클러스터면 각 16.6% 이상)
        min_ratio_threshold = (1.0 / train_env.num_clusters) * train_cfg["min_ratio_multiplier"]
        ratio_ok = np.all(cluster_ratios >= min_ratio_threshold)

        '''
        # --- 4) 연결성 조건 (Connectivity) ---
        # 모든 클러스터가 끊어지지 않고 하나의 덩어리로 연결되어야 함
        conn_ok = True
        for c in range(train_env.num_clusters):
            cluster_mask = (mask & (labels == c))
            if np.sum(cluster_mask) < 2: # 점이 2개 미만이면 연결성 판단 불가
                conn_ok = False; break
            
            # count_connected_components는 사용하시는 utils 함수 그대로 사용
            num_components = count_connected_components(points[cluster_mask], distance_threshold=train_env.grid_size + 1e-6)
            if num_components != 1:
                conn_ok = False; break
        '''
        
        # --- 최종 성공 판단 (Final Decision) ---
        # 네 가지 조건을 모두 만족해야만 성공
        # if sil_ok and std_ok and ratio_ok and conn_ok:
        # if sil_ok and std_ok and ratio_ok:
        if sil_ok and balance_ok and ratio_ok and (current_std < current_std_threshold):
            current_std = rewards_dict.get('std', current_std)
            imbalance_l1 = rewards_dict.get('imbalance_l1', None)

            print(f"\n[SUCCESS] Conditions met! Switching to next environment.")
            print(f"  - Silhouette: {sil_score:.3f} > {current_sil_threshold:.3f}")

            if imbalance_l1 is not None:
                print(f"  - Imbalance: {imbalance_l1:.3f} < {current_imbalance_threshold:.3f}")
            else:
                print(f"  - STD: {current_std:.3f} < {current_std_threshold:.3f}")
            success_counter += 1

        '''
        ###############################
        sparse_bonus = 0.0
        if sil_score > 0:
            sparse_thresholds = [0.1, 0.2, 0.3, 0.4]
            bonus_per_level = 5.0

            cluster_one_hot = train_env.states[:, 3:3 + train_env.num_clusters]
            cluster_counts = np.sum(cluster_one_hot, axis=0)
            total_assigned = np.sum(cluster_counts)
            cluster_ratios = cluster_counts / (total_assigned + 1e-6)

            sufficient_ratio = np.all(cluster_ratios > 0.10)

            for threshold in sparse_thresholds:
                if sil_score > threshold and threshold not in passed_sparse_thresholds and sufficient_ratio:
                    sparse_bonus += bonus_per_level
                    passed_sparse_thresholds.add(threshold)
                    print(f"[Sparse Reward] Silhouette > {threshold} && 각 클러스터 점유율 > 10% → +{bonus_per_level}")

        sparse_penalty = 0.0
        if sil_score >= 0:
            cluster_one_hot = train_env.states[:, 3:3 + train_env.num_clusters]
            cluster_counts = np.sum(cluster_one_hot, axis=0)
            total_assigned = np.sum(cluster_counts)
            cluster_ratios = cluster_counts / (total_assigned + 1e-6)

            # 실질적으로 사용된 클러스터 수
            num_used_clusters = np.sum(cluster_counts > 0)

            # 패널티 조건 (예: 4개 중 2개 이하만 사용)
            if num_used_clusters != train_env.num_clusters:
                sparse_penalty = -5.0  # 하이퍼파라미터로 조정 가능
                print(f"[Sparse Penalty] 클러스터 {num_used_clusters}개만 사용됨 → -5.0")

        total_reward += sparse_bonus + sparse_penalty
        ################################
        '''
        
        episode_rewards.append(total_reward)
        episode_silhouettes.append(sil_score)
        mean_loss = np.mean(episode_loss) if episode_loss else 0.0
        episode_losses.append(mean_loss)

        if sil_score > best_sil_since_switch + min_sil_improve:
            best_sil_since_switch = sil_score
            last_sil_improve_episode = episodes_since_last_switch
        if imbalance_l1 < best_imbalance_since_switch - min_imbalance_improve:
            best_imbalance_since_switch = imbalance_l1
            last_imbalance_improve_episode = episodes_since_last_switch

        #print(f"\nEpisode {episode+1}, Silhouette: {sil_score:.3f}, Epsilon: {agent.epsilon:.3f}, Mean Loss: {mean_loss:.6f}")
        print(f"\nEpisode {episode+1}, Env Switches: {total_env_switches}, Silhouette: {sil_score:.3f}, Mean Loss: {mean_loss:.6f}")
        if E_logp_mean is not None:
            current_H = -E_logp_mean          # H (양수)
            target_H  = -agent.target_entropy # H_target (양수)
            print(
                f"\n[Alpha Debug] current_H = {current_H:.4f}, "
                f"target_H = {target_H:.4f}, "
                f"alpha = {alpha_val:.6f}"
            )



        if (episode + 1) % 100 == 0 or episode == 0:
            # evluation step
            # mean_sil_score = evaluate_agent_on_val_envs(agent, val_env_list, max_steps, episode)
            # plot_clusters(train_env.states, episode, mission_area=train_env.mission_area, title=f"Train Episode {episode+1} (Sil: {sil_score:.3f})", save_dir=SAVE_DIR)
            plot_clusters(
                train_env.states,
                episode,
                mission_area=train_env.mission_area,
                title=f"Train Episode {episode+1} (Sil: {sil_score:.3f})",
                save_dir=SAVE_DIR,
                anchor_indices=train_env.anchor_indices
            )

            ''' 용량을 너무 많이 잡아먹어서 그림만 저장 
            # 교체:
            torch.save(agent.actor.state_dict(),          os.path.join(SAVE_DIR, f"actor_ep{episode+1}.pth"))
            torch.save(agent.critic.state_dict(),         os.path.join(SAVE_DIR, f"critic_ep{episode+1}.pth"))
            torch.save(agent.critic_target.state_dict(),  os.path.join(SAVE_DIR, f"critic_target_ep{episode+1}.pth"))
            '''
            
        # =============================================================================
        # 🟢 2단계: 환경 전환 로직 (성공 또는 타임아웃)
        # =============================================================================
        switch_reason = None
        timeout_by_plateau = (
            episodes_since_last_switch >= min_episodes_before_timeout and
            (episodes_since_last_switch - last_sil_improve_episode) >= timeout_patience and
            (episodes_since_last_switch - last_imbalance_improve_episode) >= timeout_patience
        )
        if success_counter >= 1:
            switch_reason = "SUCCESS"
        elif timeout_by_plateau:
            switch_reason = "FORCED_TIMEOUT"

        if switch_reason:
            # --- 어떤 조건으로 전환되었는지 로그 출력 ---
            if switch_reason == "SUCCESS":
                print(f"\n✅ Switching to new polygon due to SUCCESS.")
                snap_path = os.path.join(CURRI_DIR, f"sac_snapshot_ep{episode+1}_s.pth")
                successful_env_switches += 1
            elif switch_reason == "FORCED_TIMEOUT":
                print(f"\n⚠️ [FORCE SWITCH] Switching to new polygon due to plateau timeout.")
                snap_path = os.path.join(CURRI_DIR, f"sac_snapshot_ep{episode+1}_f.pth")
                forced_switch_count += 1 # 강제 전환 횟수 기록
                if quarantine_on_forced_timeout:
                    quarantined_count = agent.replay_buffer.quarantine_env(current_env_id)
                    print(
                        f"[REPLAY] quarantined env_id={current_env_id} transitions={quarantined_count} "
                        f"active_buffer={agent.replay_buffer.active_size()} total_buffer={len(agent.replay_buffer)}"
                    )
                else:
                    print(
                        f"[REPLAY] quarantine disabled for env_id={current_env_id} "
                        f"active_buffer={agent.replay_buffer.active_size()} total_buffer={len(agent.replay_buffer)}"
                    )

            # --- 공통 환경 전환 로직 (기존 코드와 동일) ---
            # snap_path = os.path.join(CURRI_DIR, f"sac_snapshot_ep{episode+1}.pth")
            torch.save({
                "episode": episode,
                "total_env_switches": total_env_switches,
                "successful_env_switches": successful_env_switches,
                "actor": agent.actor.state_dict(),
                "critic": agent.critic.state_dict(),
                "critic_target": agent.critic_target.state_dict(),
                "log_alpha": float(agent.log_alpha.detach().cpu().item()),
                "actor_opt": agent.actor_opt.state_dict(),
                "critic_opt": agent.critic_opt.state_dict(),
                "alpha_opt": agent.alpha_opt.state_dict(),
            }, snap_path)
            print(f"[SNAPSHOT] saved: {snap_path}")

            current_seed = random.randint(0, 1000000)
            used_seeds.append(current_seed)
            total_env_switches += 1
            env_switch_indices.append(episode)
            
            # 2026-03-25 OpenCode start: keep replay buffer across curriculum switches for stability.
            # Replay buffer reset intentionally removed here.
            # 2026-03-25 OpenCode end: keep replay buffer across curriculum switches for stability.

            # --- 카운터 초기화 ---
            success_counter = 0
            episodes_since_last_switch = 0
            best_sil_since_switch = -float("inf")
            best_imbalance_since_switch = float("inf")
            last_sil_improve_episode = 0
            last_imbalance_improve_episode = 0

            switch_title = (
                f"Train Episode {episode+1} (Sil: {sil_score:.3f}) [{switch_reason}]"
            )
            
            # 그림저장 
            plot_clusters(
                train_env.states,
                episode,
                mission_area=train_env.mission_area,
                title=switch_title,
                save_dir=SAVE_DIR,
                anchor_indices=train_env.anchor_indices
            )
            torch.save(agent.actor.state_dict(),         os.path.join(CURRI_DIR, f"actor_ep{episode+1}.pth"))
            torch.save(agent.critic.state_dict(),        os.path.join(CURRI_DIR, f"critic_ep{episode+1}.pth"))
            torch.save(agent.critic_target.state_dict(), os.path.join(CURRI_DIR, f"critic_target_ep{episode+1}.pth"))
            
        else:
            # 환경 전환이 없을 경우, 현재 환경에서 머무른 에피소드 횟수만 증가
            episodes_since_last_switch += 1

        episode += 1

    agent.save_log(os.path.join(SAVE_DIR, "sac_log.csv"))

    plot_learning_curve(episode_rewards, episode_silhouettes, episode_losses, SAVE_DIR, env_switch_indices=env_switch_indices)
    with open(os.path.join(SAVE_DIR, "used_seeds.txt"), "w") as f:
        for s in used_seeds:
            f.write(str(s) + "\n")
            
    # 🟢 3단계: 여기에 최종 강제 전환 횟수를 출력하는 코드를 추가하세요
    print("\n" + "="*50)
    print("            TRAINING FINISHED")
    print("="*50)
    print(f"Total Environment Switches: {total_env_switches}")
    print(f"Total Successful Switches: {successful_env_switches}")
    print(f"Total Forced Switches (Timeout): {forced_switch_count}")
    print("="*50)
