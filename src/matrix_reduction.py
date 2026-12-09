"""Сокращение предпочтений на основе лабораторной 3, без изменения исходных файлов."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.matrix_storage import COO, CSR, Dense, ELLPACK, load_preferences_csv
from src.preprocessing import compare_catalog


def average_nonzero_rating(row):
    """Адаптация average_nonzero_rating из labs/3.py: 0 при пустой строке."""
    total = 0.0
    count = 0
    for value in row:
        if value != 0:
            total += value
            count += 1
    return total / count if count else 0.0


def reduce_preference_matrix(products, users, matrix, min_rating=None):
    """Адаптация labs/3.py; неактивных пользователей повторно проверяем после фильтрации строк.

    None отключает порог. Возвращаются ID, матрица, средние по исходным строкам,
    удалённые нулевые строки, удалённые по порогу строки и все удалённые пользователи.
    """
    if len(products) != len(matrix) or any(len(row) != len(users) for row in matrix):
        raise ValueError('Размеры матрицы и идентификаторов не совпадают')
    if len(set(products)) != len(products) or len(set(users)) != len(users):
        raise ValueError('Идентификаторы должны быть уникальны')
    if min_rating is not None and not isfinite(min_rating):
        raise ValueError('Порог должен быть конечным числом')

    # Как в лабораторной, сначала отмечаем исходно активные столбцы.
    active_user_indexes = []
    for j in range(len(users)):
        active = False
        for i in range(len(matrix)):
            if matrix[i][j] != 0:
                active = True
                break
        if active:
            active_user_indexes.append(j)

    kept_rows, kept_products = [], []
    removed_zero_rating, removed_low_rating, averages = [], [], {}
    for i, product in enumerate(products):
        avg = average_nonzero_rating(matrix[i])
        averages[product] = avg
        if not any(value != 0 for value in matrix[i]):
            removed_zero_rating.append(product)
            continue
        if min_rating is not None and avg < min_rating:
            removed_low_rating.append(product)
            continue
        kept_products.append(product)
        kept_rows.append(matrix[i])

    # В лабораторной этот шаг отсутствовал: некоторые столбцы обнулились после удаления строк.
    final_user_indexes = [j for j in active_user_indexes if any(row[j] != 0 for row in kept_rows)]
    selected = set(final_user_indexes)
    new_users = [users[j] for j in final_user_indexes]
    removed_users = [users[j] for j in range(len(users)) if j not in selected]
    new_matrix = [[row[j] for j in final_user_indexes] for row in kept_rows]
    return kept_products, new_users, new_matrix, averages, removed_zero_rating, removed_low_rating, removed_users


def evaluate_variant(matrix, tracks, users, original_nnz):
    """Показатели и память форматов этапа 4. Неопределённые отношения обозначены None."""
    interactions = [(users[j], tracks[i]) for i, row in enumerate(matrix) for j, value in enumerate(row) if value != 0]
    nnz = len(interactions)
    # Повторно используем сравнение пересечений из предобработки, когда знаменатели существуют.
    if tracks and users and original_nnz:
        frame = pd.DataFrame(interactions, columns=['user_index', 'track_index'])
        comparison = compare_catalog(frame, pd.DataFrame({'track_index': tracks}), pd.DataFrame({'user_index': users}), original_nnz)
        density = comparison['density']
        pairs = comparison['user_pairs']
        zero_pairs = comparison['zero_overlap_pairs']
        zero_fraction = zero_pairs / pairs if pairs else None
    else:
        density = nnz / (len(tracks) * len(users)) if tracks and users else None
        pairs = len(users) * (len(users) - 1) // 2
        zero_pairs = pairs if not nnz else None
        zero_fraction = zero_pairs / pairs if pairs and zero_pairs is not None else None
    result = {'tracks': len(tracks), 'users': len(users), 'nnz': nnz, 'density': density,
              'sparsity': 1 - density if density is not None else None,
              'retained_fraction': nnz / original_nnz if original_nnz else None,
              'user_pairs': pairs, 'zero_overlap_pairs': zero_pairs, 'zero_overlap_fraction': zero_fraction}
    for cls in (Dense, COO, CSR, ELLPACK):
        storage = cls(matrix, tracks, users)
        assert storage.to_dense() == matrix
        result[f'{cls.__name__}_theoretical_bytes'] = storage.theoretical_bytes()
        result[f'{cls.__name__}_python_bytes'] = storage.python_bytes()
    return result


def run_experiments(root=Path('.')):
    root = Path(root)
    records = []
    for catalog, source in ((1000, 'data/processed/preferences.csv'), (2000, 'data/processed/catalog_2000/preferences.csv')):
        matrix, tracks, users = load_preferences_csv(root / source)
        original_nnz = sum(value != 0 for row in matrix for value in row)
        for label, threshold in [('исходная', 'original'), ('без порога', None), ('порог 2', 2), ('порог 3', 3), ('порог 4', 4)]:
            if threshold == 'original':
                new_tracks, new_users, reduced = tracks, users, matrix
                removed_zero, removed_low, removed_users = [], [], []
            else:
                new_tracks, new_users, reduced, _, removed_zero, removed_low, removed_users = reduce_preference_matrix(tracks, users, matrix, threshold)
            metrics = evaluate_variant(reduced, new_tracks, new_users, original_nnz)
            records.append({'catalog': catalog, 'variant': label, **metrics,
                            'removed_zero_tracks': len(removed_zero), 'removed_low_tracks': len(removed_low),
                            'removed_users': len(removed_users)})
    results = pd.DataFrame(records)
    table_dir = root / 'results/tables'
    plot_dir = root / 'results/plots'
    table_dir.mkdir(parents=True, exist_ok=True); plot_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(table_dir / 'matrix_reduction_comparison.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, size in zip(axes, (1000, 2000)):
        subset = results[results.catalog == size]
        ax.bar(subset.variant, subset.retained_fraction * 100)
        ax.set(title=f'Каталог {size}', ylabel='Сохранено предпочтений, %', xlabel='Вариант')
        ax.tick_params(axis='x', labelrotation=25)
        ax.set_ylim(0, 105)
    fig.tight_layout(); fig.savefig(plot_dir / 'matrix_reduction_retention.png', dpi=150); plt.show()
    return results
