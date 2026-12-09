"""Popularity-based, User-based и Item-based рекомендации на обучающей CSR."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
import math

from src.matrix_reduction import average_nonzero_rating
from src.matrix_storage import CSR
from src.similarity import ColumnIndex, build_similarity_matrix, sparse_cosine


def _validate_known_preferences(known_preferences):
    if known_preferences is None:
        return {}
    if not isinstance(known_preferences, Mapping):
        raise TypeError('known_preferences должен быть отображением ID на оценки')
    for value in known_preferences.values():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not (value == 0 or 1 <= value <= 5):
            raise ValueError('Предпочтение должно быть 0 или числом от 1 до 5')
    return known_preferences


@dataclass(frozen=True)
class PopularityRecommendation:
    track_index: int
    average_preference: float
    listeners: int


class PopularityRecommender:
    """Top-N по среднему ненулевому предпочтению. Матрица обучающая и неизменяемая."""

    def __init__(self, matrix):
        if not isinstance(matrix, CSR):
            raise TypeError('Ожидается CSR-матрица предпочтений')
        self.matrix = matrix
        self._user_positions = {user: i for i, user in enumerate(matrix.user_ids)}
        # calculate_product_averages из labs/4.py и labs/5.py; среднее уже адаптировано
        # в matrix_reduction.py. Используем только ненулевые значения CSR-строк.
        statistics = []
        for i, track in enumerate(matrix.track_ids):
            start, end = matrix.row_index[i], matrix.row_index[i + 1]
            values = matrix.values[start:end]
            if not values:
                continue  # У трека нет среднего по наблюдениям и он не кандидат.
            statistics.append(PopularityRecommendation(track, average_nonzero_rating(values), len(values)))
        # Обобщение поиска максимума из лабораторных на Top-N и детерминированные ничьи.
        self.ranking = tuple(sorted(statistics, key=lambda x: (-x.average_preference, -x.listeners, x.track_index)))

    def recommend(self, user_id=None, n=10, known_preferences=None, hidden_preferences=None):
        """Вернуть не более n рекомендаций; known_preferences — {track_index: оценка 0..5}.

        Ненулевая известная оценка исключает трек; 0 означает отсутствие оценки.
        Дополнительные оценки объединяются с историей пользователя из CSR и не
        изменяют обученную статистику. ID вне каталога безопасно игнорируются.
        """
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError('N должно быть неотрицательным целым числом')
        known_preferences = _validate_known_preferences(known_preferences)
        excluded = set()
        for track, value in known_preferences.items():
            if value != 0:
                excluded.add(track)
        hidden = set(hidden_preferences or ())
        position = self._user_positions.get(user_id)
        if position is not None:
            excluded.update(self.matrix.track_ids[i] for i, _ in self.matrix.nonzero_column(position) if self.matrix.track_ids[i] not in hidden)
        if n == 0:
            return []
        recommendations = []
        for item in self.ranking:
            if item.track_index not in excluded:
                recommendations.append(item)
                if len(recommendations) == n:
                    break
        return recommendations


@dataclass(frozen=True)
class Recommendation:
    track_index: int
    score: float
    source: str  # user_based, item_based или popularity


UserBasedRecommendation = Recommendation  # Совместимость с интерфейсом этапа 8.


def _finish_recommendations(personalized, popularity, user_id, n, known_preferences, hidden_preferences=None):
    """Общий порядок и заполнение результата резервными рекомендациями."""
    personalized.sort(key=lambda item: (-item.score, item.track_index))
    selected = personalized[:n]
    if len(selected) < n:
        excluded = {track: value for track, value in known_preferences.items() if value != 0}
        excluded.update({item.track_index: 1 for item in selected})
        fallback = popularity.recommend(user_id, n - len(selected), excluded, hidden_preferences=hidden_preferences)
        selected.extend(Recommendation(item.track_index, item.average_preference, 'popularity') for item in fallback)
    return selected


def predict_user_rating(target_average, neighbors):
    """Формула predict_rating из labs/4.py; соседи: (подобие, оценка, среднее)."""
    numerator = 0.0
    denominator = 0.0
    for similarity, rating, neighbor_average in neighbors:
        numerator += (rating - neighbor_average) * similarity
        denominator += abs(similarity)
    if denominator == 0:
        return None
    return min(5.0, max(1.0, target_average + numerator / denominator))


class UserBasedRecommender:
    """Адаптация get_active_users, find_neighbors_for_product, predict_rating из labs/4.py."""

    def __init__(self, matrix, k=1, min_ratings=3, min_similarity=0.0, cluster_threshold=None):
        if not isinstance(matrix, CSR):
            raise TypeError('Ожидается CSR-матрица предпочтений')
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError('K должно быть положительным целым')
        if not isinstance(min_ratings, int) or isinstance(min_ratings, bool) or min_ratings < 1:
            raise ValueError('Минимальное число оценок должно быть положительным целым')
        if isinstance(min_similarity, bool) or not isinstance(min_similarity, Real) or not math.isfinite(min_similarity) or not 0 <= min_similarity <= 1:
            raise ValueError('Минимальное подобие должно быть от 0 до 1')
        self.matrix, self.k, self.min_ratings, self.min_similarity = matrix, k, min_ratings, min_similarity
        self.popularity = PopularityRecommender(matrix)
        self.column_index = ColumnIndex(matrix)
        self.user_positions = {user: i for i, user in enumerate(matrix.user_ids)}
        self.track_positions = {track: i for i, track in enumerate(matrix.track_ids)}
        self.user_vectors = [dict(self.column_index.nonzero_column(i)) for i in range(matrix.shape[1])]
        self.user_means = [average_nonzero_rating(v.values()) for v in self.user_vectors]
        self.active_users = {i for i, vector in enumerate(self.user_vectors) if len(vector) >= min_ratings}
        self.similarities = build_similarity_matrix(matrix, 'users', 'upper', self.column_index)
        self.clusters = None
        self.cluster_membership = None
        if cluster_threshold is not None:
            from src.clustering import agglomerative_clustering
            self.clusters = agglomerative_clustering(self.similarities, cluster_threshold)
            self.cluster_membership = {user: group for group, cluster in enumerate(self.clusters) for user in cluster}

    def recommend(self, user_id=None, n=10, known_preferences=None, diagnostics=None, hidden_preferences=None):
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError('N должно быть неотрицательным целым числом')
        known_preferences = _validate_known_preferences(known_preferences)
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update({'active_neighbors_considered': 0, 'rated_neighbor_candidates': 0})
        if n == 0:
            return []
        position = self.user_positions.get(user_id)
        vector = dict(self.user_vectors[position]) if position is not None else {}
        changed = False
        for track in hidden_preferences or ():
            row = self.track_positions.get(track)
            if row in vector:
                del vector[row]
                changed = True
        for track, value in known_preferences.items():
            row = self.track_positions.get(track)
            if row is not None and value != 0:
                changed |= vector.get(row) != value
                vector[row] = value
        personalized = []
        # Новый пользователь не принадлежит ни одному обученному кластеру: используем fallback.
        cluster_allowed = self.cluster_membership is None or user_id in self.cluster_membership
        if len(vector) >= self.min_ratings and cluster_allowed:
            mean = average_nonzero_rating(vector.values())
            similar = {}
            for other in self.active_users:
                if other == position:
                    continue
                if self.cluster_membership is not None and self.cluster_membership[self.matrix.user_ids[other]] != self.cluster_membership[user_id]:
                    continue
                if diagnostics is not None:
                    diagnostics['active_neighbors_considered'] += 1
                similarity = (self.similarities.get(position, other) if position is not None and not changed
                              else sparse_cosine(vector, self.user_vectors[other]))
                if similarity > 0 and similarity >= self.min_similarity:
                    similar[other] = similarity
            for row, track in enumerate(self.matrix.track_ids):
                if row in vector:
                    continue
                neighbors = []
                for other, rating in self.matrix.nonzero_row(row):
                    if other in similar:
                        if diagnostics is not None:
                            diagnostics['rated_neighbor_candidates'] += 1
                        neighbors.append((similar[other], self.matrix.user_ids[other], rating, self.user_means[other]))
                neighbors.sort(key=lambda x: (-x[0], x[1]))
                score = predict_user_rating(mean, [(similarity, rating, average) for similarity, _, rating, average in neighbors[:self.k]])
                if score is not None:
                    personalized.append(Recommendation(track, score, 'user_based'))
        return _finish_recommendations(personalized, self.popularity, user_id, n, known_preferences, hidden_preferences)


def predict_item_rating(similar_items):
    """Формула predict_rating из labs/5.py; элементы: (подобие, оценка)."""
    numerator = 0.0
    denominator = 0.0
    for similarity, rating in similar_items:
        numerator += rating * similarity
        denominator += abs(similarity)
    return numerator / denominator if denominator else None


class ItemBasedRecommender:
    """Адаптация find_similar_rated_items и predict_rating из labs/5.py."""

    def __init__(self, matrix, min_similarity=0.85, max_similar_items=None):
        if not isinstance(matrix, CSR):
            raise TypeError('Ожидается CSR-матрица предпочтений')
        if isinstance(min_similarity, bool) or not isinstance(min_similarity, Real) or not math.isfinite(min_similarity) or not 0 <= min_similarity <= 1:
            raise ValueError('Минимальное подобие должно быть от 0 до 1')
        if max_similar_items is not None and (not isinstance(max_similar_items, int) or isinstance(max_similar_items, bool) or max_similar_items < 1):
            raise ValueError('Максимум похожих композиций должен быть положительным целым или None')
        self.matrix, self.min_similarity, self.max_similar_items = matrix, min_similarity, max_similar_items
        self.popularity = PopularityRecommender(matrix)
        self.column_index = ColumnIndex(matrix)
        self.user_positions = {user: i for i, user in enumerate(matrix.user_ids)}
        self.track_positions = {track: i for i, track in enumerate(matrix.track_ids)}
        self.similarities = build_similarity_matrix(matrix, 'items', 'upper')

    def recommend(self, user_id=None, n=10, known_preferences=None, hidden_preferences=None):
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError('N должно быть неотрицательным целым числом')
        known_preferences = _validate_known_preferences(known_preferences)
        if n == 0:
            return []
        position = self.user_positions.get(user_id)
        vector = dict(self.column_index.nonzero_column(position)) if position is not None else {}
        for track in hidden_preferences or ():
            row = self.track_positions.get(track)
            vector.pop(row, None)
        for track, value in known_preferences.items():
            row = self.track_positions.get(track)
            if row is not None and value != 0:
                vector[row] = value
        personalized = []
        for row, track in enumerate(self.matrix.track_ids):
            if row in vector:
                continue
            neighbors = []
            for other, rating in vector.items():
                similarity = self.similarities.get(row, other)
                if similarity > 0 and similarity >= self.min_similarity:
                    neighbors.append((similarity, self.matrix.track_ids[other], rating))
            neighbors.sort(key=lambda x: (-x[0], x[1]))
            if self.max_similar_items is not None:
                neighbors = neighbors[:self.max_similar_items]
            score = predict_item_rating((similarity, rating) for similarity, _, rating in neighbors)
            if score is not None:
                personalized.append(Recommendation(track, score, 'item_based'))
        return _finish_recommendations(personalized, self.popularity, user_id, n, known_preferences, hidden_preferences)
