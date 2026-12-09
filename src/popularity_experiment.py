"""Демонстрация Popularity-based на train-каталогах без оценки качества."""

import csv
import statistics
import time
from pathlib import Path

from src.matrix_reduction import reduce_preference_matrix
from src.matrix_storage import CSR, load_preferences_csv
from src.recommenders import PopularityRecommender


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
        for _ in range(21):
            start = time.perf_counter_ns()
            model = PopularityRecommender(csr)
            samples.append(time.perf_counter_ns() - start)
        preprocessing_ms = statistics.median(samples)/1e6
        user = users[0]
        synthetic_known = {model.ranking[0].track_index: 5, model.ranking[1].track_index: 4}
        scenarios = [('existing', user, None), ('new', None, None),
                     ('new_with_known', None, synthetic_known),
                     ('removed_with_known', removed_users[0], synthetic_known)]
        for name, user_id, known in scenarios:
            model.recommend(user_id, known_preferences=known)
            durations = []
            for _ in range(101):
                start = time.perf_counter_ns()
                recommendations = model.recommend(user_id, known_preferences=known)
                durations.append(time.perf_counter_ns()-start)
            timings.append({'catalog':size, 'scenario':name, 'user_id':user_id, 'tracks':len(tracks), 'users':len(users),
                            'precompute_median_ms':preprocessing_ms, 'recommend_median_us':statistics.median(durations)/1000,
                            'precompute_repeats':21, 'recommend_repeats':101})
            for rank, item in enumerate(recommendations, 1):
                details = metadata[item.track_index]
                examples.append({'catalog':size, 'scenario':name, 'user_id':user_id, 'rank':rank,
                                 'track_index':item.track_index, 'track_name':details['track_name'],
                                 'artist_name':details['artist_name'], 'average_preference':item.average_preference,
                                 'listeners':item.listeners})
        print(f'{size}: {len(tracks)} треков, {len(users)} пользователей, подготовка {preprocessing_ms:.3f} мс', flush=True)
        print('Синтетически известные оценки для демонстрации:', synthetic_known, flush=True)
    for name, rows in (('popularity_timings.csv', timings), ('popularity_examples.csv', examples)):
        with (out/name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    return timings, examples
