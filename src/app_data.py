"""Данные и состояние пользовательских оценок локального приложения."""
from pathlib import Path
import json

import pandas as pd

from src.matrix_reduction import reduce_preference_matrix
from src.matrix_storage import CSR, load_preferences_csv
from src.recommenders import PopularityRecommender, UserBasedRecommender, ItemBasedRecommender


def load_app_data(root):
    root = Path(root)
    config = json.loads((root/'results/tables/evaluation_fixed_config.json').read_text(encoding='utf-8'))
    catalog_size = config['catalog']
    if catalog_size not in (1000, 2000) or config['filter'] not in ('none', 'mean2'):
        raise ValueError('Неизвестная зафиксированная конфигурация')
    base = root/'data/processed' if catalog_size == 1000 else root/'data/processed/catalog_2000'
    raw, tracks, users = load_preferences_csv(base/'preferences.csv')
    threshold = None if config['filter'] == 'none' else 2
    tracks, users, reduced, *_ = reduce_preference_matrix(tracks, users, raw, threshold)
    matrix = CSR(reduced, tracks, users)
    metadata = pd.read_csv(base/'tracks.csv').set_index('track_index').loc[tracks].copy()
    all_users = pd.read_csv(root/'data/processed/users.csv')['user_index'].astype(int).tolist()
    stats = PopularityRecommender(matrix)
    by_id = {item.track_index:item for item in stats.ranking}
    metadata['average_preference'] = [by_id[t].average_preference if t in by_id else None for t in tracks]
    metadata['listeners'] = [by_id[t].listeners if t in by_id else 0 for t in tracks]
    return {'config': config, 'matrix': matrix, 'metadata': metadata, 'users': all_users}


def build_model(matrix, algorithm, k, min_ratings, user_similarity, item_similarity, max_items):
    if algorithm == 'Popularity-based':
        return PopularityRecommender(matrix)
    if algorithm == 'User-based':
        return UserBasedRecommender(matrix, k=k, min_ratings=min_ratings, min_similarity=user_similarity)
    if algorithm == 'Item-based':
        return ItemBasedRecommender(matrix, min_similarity=item_similarity, max_similar_items=max_items or None)
    raise ValueError('Неизвестный алгоритм')


def baseline_ratings(matrix, user_id):
    if user_id not in matrix.user_ids:
        return {}
    position = matrix.user_ids.index(user_id)
    return {matrix.track_ids[row]: value for row, value in matrix.nonzero_column(position)}


def effective_ratings(baseline, edits):
    """Значение None в edits скрывает исходное предпочтение в рамках сессии."""
    result = {track: {'value': value, 'origin': 'Расчётное'} for track, value in baseline.items()}
    for track, value in edits.items():
        if value is None:
            result.pop(track, None)
        else:
            result[track] = {'value': value, 'origin': 'Явная оценка'}
    return result


def recommend_for_session(model, user_id, edits, n):
    known = {track: value for track, value in edits.items() if value is not None}
    hidden = {track for track, value in edits.items() if value is None}
    return model.recommend(user_id, n=n, known_preferences=known, hidden_preferences=hidden)
