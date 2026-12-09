"""Эксперимент single-linkage на train без оценки качества."""
import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.clustering import agglomerative_clustering
from src.matrix_reduction import reduce_preference_matrix
from src.matrix_storage import CSR, load_preferences_csv
from src.recommenders import UserBasedRecommender

THRESHOLDS = (0.3, 0.5, 0.7, 0.85)


def run_experiment(root=Path('.')):
    root = Path(root)
    table_dir, plot_dir = root/'results/tables', root/'results/plots'
    table_dir.mkdir(parents=True, exist_ok=True); plot_dir.mkdir(parents=True, exist_ok=True)
    cluster_rows, comparisons, details, memberships = [], [], [], []
    for size, base in ((1000, root/'data/processed'), (2000, root/'data/processed/catalog_2000')):
        matrix, tracks, users = load_preferences_csv(base/'preferences.csv')
        tracks, users, matrix, *_ = reduce_preference_matrix(tracks, users, matrix, None)
        csr = CSR(matrix, tracks, users)
        for threshold in (None, *THRESHOLDS):
            prepare_times, model = [], None
            for _ in range(3):
                start = time.perf_counter_ns()
                model = UserBasedRecommender(csr, cluster_threshold=threshold)
                prepare_times.append((time.perf_counter_ns()-start)/1e6)
            mode = 'обычный' if threshold is None else str(threshold)
            clustering_ms = 0.0
            if threshold is not None:
                cluster_times = []
                for _ in range(3):
                    start = time.perf_counter_ns()
                    clusters = agglomerative_clustering(model.similarities, threshold)
                    cluster_times.append((time.perf_counter_ns()-start)/1e6)
                clustering_ms = statistics.median(cluster_times)
                assert clusters == model.clusters
                sizes = sorted((len(cluster) for cluster in clusters), reverse=True)
                assert sorted(user for cluster in clusters for user in cluster) == sorted(users)
                cluster_rows.append({'catalog':size, 'threshold':threshold, 'users':len(users), 'clusters':len(clusters),
                                     'cluster_sizes':json.dumps(sizes), 'singletons':sum(x == 1 for x in sizes),
                                     'clustering_median_ms':clustering_ms, 'repeats':3})
                for group, cluster in enumerate(clusters):
                    memberships.extend({'catalog':size,'threshold':threshold,'cluster':group,'user_index':user,'cluster_size':len(cluster)} for user in cluster)
            user_times, considered, rated_candidates = [], [], []
            personalized_count = total_count = 0
            for user in users:
                model.recommend(user)
                samples, diag = [], {}
                for _ in range(3):
                    start = time.perf_counter_ns()
                    results = model.recommend(user, diagnostics=diag)
                    samples.append((time.perf_counter_ns()-start)/1e6)
                elapsed = statistics.median(samples)
                count = sum(x.source == 'user_based' for x in results)
                user_times.append(elapsed)
                considered.append(diag['active_neighbors_considered'])
                rated_candidates.append(diag['rated_neighbor_candidates'])
                personalized_count += count
                total_count += len(results)
                details.append({'catalog':size,'mode':mode,'user_index':user,'recommend_median_ms':elapsed,
                                'active_neighbors_considered':diag['active_neighbors_considered'],
                                'rated_neighbor_candidates':diag['rated_neighbor_candidates'],
                                'personalized':count,'returned':len(results)})
            comparisons.append({'catalog':size,'mode':mode,'users':len(users),
                                'preparation_median_ms':statistics.median(prepare_times),
                                'clustering_median_ms':clustering_ms,
                                'recommend_median_ms_across_users':statistics.median(user_times),
                                'recommend_mean_ms_across_users':statistics.mean(user_times),
                                'mean_active_neighbors_considered':statistics.mean(considered),
                                'mean_rated_neighbor_candidates':statistics.mean(rated_candidates),
                                'personalized_count':personalized_count,'returned_count':total_count,
                                'personalized_share':personalized_count/total_count if total_count else None,
                                'preparation_repeats':3,'recommend_repeats':3})
            print(f'{size}, {mode}: подготовка {statistics.median(prepare_times):.1f} мс, медиана выдачи {statistics.median(user_times):.2f} мс', flush=True)
    for name, rows in (('clustering_summary.csv',cluster_rows),('clustering_user_based_comparison.csv',comparisons),
                       ('clustering_user_details.csv',details),('clustering_memberships.csv',memberships)):
        with (table_dir/name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    cluster_df, compare_df = pd.DataFrame(cluster_rows), pd.DataFrame(comparisons)
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for size, group in cluster_df.groupby('catalog'):
        axes[0].plot(group.threshold,group.clusters,marker='o',label=str(size))
        axes[1].plot(group.threshold,group.singletons,marker='o',label=str(size))
    for ax, title in zip(axes,('Число кластеров','Одиночные кластеры')):
        ax.set(title=title,xlabel='Порог R',ylabel='Количество'); ax.legend(title='Каталог')
    fig.tight_layout(); fig.savefig(plot_dir/'clustering_thresholds.png',dpi=150); plt.show()
    return cluster_df, compare_df
