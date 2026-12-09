"""Демонстрация Item-based на train-каталогах без оценки качества."""
import csv
import statistics
import time
from pathlib import Path

from src.matrix_reduction import reduce_preference_matrix
from src.matrix_storage import CSR, load_preferences_csv
from src.recommenders import ItemBasedRecommender


def run_experiment(root=Path('.')):
    root = Path(root)
    out = root/'results/tables'
    out.mkdir(parents=True, exist_ok=True)
    timings, examples = [], []
    for size, base in ((1000, root/'data/processed'), (2000, root/'data/processed/catalog_2000')):
        matrix, tracks, users = load_preferences_csv(base/'preferences.csv')
        tracks, users, matrix, _, _, _, removed_users = reduce_preference_matrix(tracks, users, matrix, None)
        csr = CSR(matrix, tracks, users)
        with (base/'tracks.csv').open(encoding='utf-8-sig', newline='') as stream:
            metadata = {int(row['track_index']): row for row in csv.DictReader(stream)}
        samples = []
        for _ in range(3):
            start = time.perf_counter_ns()
            model = ItemBasedRecommender(csr)
            samples.append(time.perf_counter_ns() - start)
        prepare_ms = statistics.median(samples)/1e6
        user = users[0]
        position = model.user_positions[user]
        known = {tracks[i]: value for i, value in model.column_index.nonzero_column(position)[:3]}
        scenarios = [('existing', user, None), ('new_empty', None, None),
                     ('new_known', None, known), ('removed_empty', removed_users[0], None)]
        print(f'{size}: демонстрационные оценки нового пользователя: {known}', flush=True)
        for name, user_id, supplied in scenarios:
            model.recommend(user_id, known_preferences=supplied)
            durations = []
            for _ in range(5):
                start = time.perf_counter_ns()
                recommendations = model.recommend(user_id, known_preferences=supplied)
                durations.append(time.perf_counter_ns()-start)
            personalized = sum(x.source == 'item_based' for x in recommendations)
            fallback = sum(x.source == 'popularity' for x in recommendations)
            timings.append({'catalog':size, 'scenario':name, 'user_id':user_id, 'tracks':len(tracks), 'users':len(users),
                            'threshold':model.min_similarity, 'preparation_median_ms':prepare_ms,
                            'recommend_median_ms':statistics.median(durations)/1e6,
                            'item_based_count':personalized, 'popularity_count':fallback,
                            'personalized_share':personalized/len(recommendations) if recommendations else None,
                            'preparation_repeats':3, 'recommend_repeats':5})
            for rank, item in enumerate(recommendations, 1):
                details = metadata[item.track_index]
                examples.append({'catalog':size, 'scenario':name, 'user_id':user_id, 'rank':rank,
                                 'track_index':item.track_index, 'track_name':details['track_name'],
                                 'artist_name':details['artist_name'], 'score':item.score, 'source':item.source})
        print(f'{size}: подготовка {prepare_ms:.3f} мс', flush=True)
    for name, rows in (('item_based_timings.csv', timings), ('item_based_examples.csv', examples)):
        with (out/name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    return timings, examples
