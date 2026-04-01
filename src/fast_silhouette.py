import numpy as np
from numba import njit

@njit
def pairwise_euclidean_distances(X):
    N = X.shape[0]
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            d = np.linalg.norm(X[i] - X[j])
            D[i, j] = d
            D[j, i] = d
    return D

@njit
def fast_silhouette_score(X, labels):
    n_samples = X.shape[0]
    D = pairwise_euclidean_distances(X)
    scores = np.zeros(n_samples)

    for i in range(n_samples):
        own_label = labels[i]
        a = 0.0
        b = np.inf
        same_cluster_count = 0

        for j in range(n_samples):
            if i == j:
                continue
            d = D[i, j]
            if labels[j] == own_label:
                a += d
                same_cluster_count += 1

        if same_cluster_count > 0:
            a /= same_cluster_count
        else:
            a = 0.0

        # 다른 클러스터들과의 평균 거리 계산
        for label in np.unique(labels):
            if label == own_label:
                continue
            total = 0.0
            count = 0
            for j in range(n_samples):
                if labels[j] == label:
                    total += D[i, j]
                    count += 1
            if count > 0:
                b_label = total / count
                if b_label < b:
                    b = b_label

        s = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
        scores[i] = s

    return np.mean(scores)


 

@njit
def fast_cohesion_separation(X, labels, return_max_min=False):
    n_samples = X.shape[0]
    D = pairwise_euclidean_distances(X)

    total_a = 0.0  # 응집력 합
    total_b = 0.0  # 분리력 합
    valid_points = 0

    unique_labels = np.unique(labels)

    max_a = 0.0  # 최대 응집력 거리
    min_b = np.inf  # 최소 분리력 거리

    for i in range(n_samples):
        own_label = labels[i]
        a = 0.0
        b = np.inf
        same_cluster_count = 0
        max_a_i = 0.0

        for j in range(n_samples):
            if i == j:
                continue
            d = D[i, j]
            if labels[j] == own_label:
                a += d
                same_cluster_count += 1
                if d > max_a_i:
                    max_a_i = d

        if same_cluster_count > 0:
            a /= same_cluster_count
        else:
            a = 0.0

        for label in unique_labels:
            if label == own_label:
                continue
            total = 0.0
            count = 0
            min_dist = np.inf
            for j in range(n_samples):
                if labels[j] == label:
                    d = D[i, j]
                    total += d
                    if d < min_dist:
                        min_dist = d
                    count += 1
            if count > 0:
                b_label = total / count
                if b_label < b:
                    b = b_label
                if min_dist < min_b:
                    min_b = min_dist

        if max(a, b) > 0:
            valid_points += 1
            total_a += a
            total_b += b
            if max_a_i > max_a:
                max_a = max_a_i

    avg_cohesion = total_a / valid_points
    avg_separation = total_b / valid_points

    # 항상 4개 리턴
    return avg_cohesion, avg_separation, max_a, min_b
