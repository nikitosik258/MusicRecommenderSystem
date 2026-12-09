"""Агломеративная кластеризация single-linkage MAX из лабораторной 2."""

import math
from numbers import Real

from src.similarity import SimilarityMatrix


def similarity_between_clusters(cluster_a, cluster_b, original_similarity, user_index):
    """Максимум попарных исходных подобий, адаптация labs/2.py."""
    if not cluster_a or not cluster_b:
        raise ValueError('Кластеры не должны быть пустыми')
    maximum = float('-inf')
    for user_a in cluster_a:
        for user_b in cluster_b:
            value = original_similarity.get(user_index[user_a], user_index[user_b])
            if value > maximum:
                maximum = value
    return maximum


def rebuild_matrix(clusters, original_similarity, user_index):
    """Перестроение матрицы как в labs/2.py с использованием симметрии."""
    matrix = [[0.0] * len(clusters) for _ in clusters]
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            value = similarity_between_clusters(clusters[i], clusters[j], original_similarity, user_index)
            matrix[i][j] = matrix[j][i] = value
    return matrix


def find_maximum_above_diagonal(matrix):
    """Первая максимальная пара; при отсутствии пары вернуть (None, None, None)."""
    if any(len(row) != len(matrix) for row in matrix):
        raise ValueError('Матрица должна быть квадратной')
    maximum, best_i, best_j = None, None, None
    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            if maximum is None or matrix[i][j] > maximum:
                maximum, best_i, best_j = matrix[i][j], i, j
    return maximum, best_i, best_j


def agglomerative_clustering(similarities, threshold):
    """Объединять первую пару с максимумом >= R; выход — списки исходных ID."""
    if not isinstance(similarities, SimilarityMatrix):
        raise TypeError('Ожидается SimilarityMatrix')
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Порог R должен находиться от 0 до 1')
    user_index = {user: i for i, user in enumerate(similarities.ids)}
    clusters = [[user] for user in similarities.ids]
    current = rebuild_matrix(clusters, similarities, user_index)
    while len(clusters) > 1:
        maximum, i, j = find_maximum_above_diagonal(current)
        if maximum < threshold:
            break
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
        current = rebuild_matrix(clusters, similarities, user_index)
    return clusters
