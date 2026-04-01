import numpy as np
from numba import njit

@njit
def build_adjacency(points, distance_threshold):
    n = len(points)
    adjacency = np.zeros((n, n), dtype=np.bool_)
    for i in range(n):
        for j in range(i + 1, n):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]
            #dist_sq = dx * dx + dy * dy
            # 유클리드
            #if dist_sq < distance_threshold * distance_threshold:
            #   adjacency[i, j] = True
            #   adjacency[j, i] = True
            # Manhattan 거리 기반 (4방향)
            if abs(dx) + abs(dy) <= distance_threshold:
                adjacency[i, j] = True
                adjacency[j, i] = True
    return adjacency

@njit
def dfs(start, adjacency, visited):
    stack = [start]
    while len(stack) > 0:
        node = stack.pop()
        if not visited[node]:
            visited[node] = True
            for neighbor in range(adjacency.shape[0]):
                if adjacency[node, neighbor]:
                    stack.append(neighbor)

@njit
def count_connected_components(points, distance_threshold=10.0):
    n = len(points)
    if n < 2:
        return 1

    adjacency = build_adjacency(points, distance_threshold)
    visited = np.zeros(n, dtype=np.bool_)
    components = 0

    for i in range(n):
        if not visited[i]:
            dfs(i, adjacency, visited)
            components += 1

    return components
