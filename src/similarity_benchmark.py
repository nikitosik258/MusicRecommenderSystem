"""Сравнение времени и памяти косинусных матриц на каталогах этапа 5."""
import gc
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from src.matrix_reduction import reduce_preference_matrix
from src.matrix_storage import CSR, Dense, load_preferences_csv
from src.similarity import ColumnIndex, build_similarity_matrix, deep_bytes

REPEATS = 3
TOLERANCE = 1e-12
SEED = 613


def timed(action):
    gc.collect()
    start = perf_counter()
    value = action()
    return value, perf_counter() - start


def run_benchmark(root=Path('.')):
    root = Path(root)
    table_dir, plot_dir = root/'results/tables', root/'results/plots'
    table_dir.mkdir(parents=True, exist_ok=True); plot_dir.mkdir(parents=True, exist_ok=True)
    times, storages = [], []
    for catalog, source in ((1000, 'data/processed/preferences.csv'), (2000, 'data/processed/catalog_2000/preferences.csv')):
        matrix, tracks, users = load_preferences_csv(root/source)
        tracks, users, matrix, *_ = reduce_preference_matrix(tracks, users, matrix, None)
        assert (len(tracks), len(users)) == ((1000, 88) if catalog == 1000 else (2000, 89))
        dense, csr = Dense(matrix, tracks, users), CSR(matrix, tracks, users)
        built = [timed(lambda: ColumnIndex(csr)) for _ in range(REPEATS)]
        index, index_seconds = built[-1][0], median(t for _, t in built)
        # Объединённый размер учитывает ссылки CSR и индекса только один раз.
        csr_bytes = deep_bytes(csr)
        index_incremental = deep_bytes(csr, index) - csr_bytes
        for axis in ('users', 'items'):
            reference = None
            for name, source_matrix, idx in (('Dense', dense, None), ('CSR', csr, None), ('CSR+index', csr, index)):
                samples, result = [], None
                for _ in range(REPEATS):
                    result, duration = timed(lambda: build_similarity_matrix(source_matrix, axis, 'upper', idx))
                    samples.append(duration)
                if reference is None:
                    reference = result
                    max_difference = 0.0
                else:
                    assert result.ids == reference.ids and len(result.values) == len(reference.values)
                    max_difference = max((abs(a-b) for a,b in zip(result.values, reference.values)), default=0.0)
                    assert max_difference <= TOLERANCE
                n = len(result.ids)
                times.append({'catalog': catalog, 'tracks': len(tracks), 'users': len(users), 'axis': axis, 'method': name,
                              'calculation_seconds': median(samples), 'index_build_seconds': index_seconds if idx else 0.0,
                              'calculation_plus_index_seconds': median(samples)+(index_seconds if idx else 0.0),
                              'preference_python_bytes': deep_bytes(source_matrix),
                              'index_incremental_bytes': index_incremental if idx else 0,
                              'preference_plus_index_bytes': deep_bytes(source_matrix, idx) if idx else deep_bytes(source_matrix),
                              'similarity_upper_python_bytes': deep_bytes(result),
                              'total_resident_bytes': deep_bytes(source_matrix, idx, result) if idx else deep_bytes(source_matrix, result),
                              'max_abs_difference': max_difference, 'repeats': REPEATS})
                print(f'{catalog} {axis} {name}: {median(samples):.3f} с', flush=True)
            upper = reference
            full, conversion_seconds = timed(lambda: upper.as_storage('full'))
            assert full.ids == upper.ids
            assert all(full.get(i, j) == upper.get(i, j) for i in range(n) for j in range(i, n))
            rng = random.Random(SEED)
            queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(5000)] if n else []
            for label, obj in (('upper', upper), ('full', full)):
                samples = []
                for _ in range(REPEATS):
                    _, duration = timed(lambda: [obj.get(i, j) for i,j in queries])
                    samples.append(duration)
                storages.append({'catalog': catalog, 'axis': axis, 'representation': label, 'dimension': n,
                                 'float64_slots': len(obj.values), 'payload_bytes': len(obj.values)*obj.values.itemsize,
                                 'python_bytes': deep_bytes(obj), 'lookup_us': median(samples)*1e6/len(queries) if queries else None,
                                 'full_from_upper_seconds': conversion_seconds if label == 'full' else 0.0,
                                 'seed': SEED, 'repeats': REPEATS})
    time_df, storage_df = pd.DataFrame(times), pd.DataFrame(storages)
    time_df.to_csv(table_dir/'similarity_computation.csv', index=False, encoding='utf-8-sig')
    storage_df.to_csv(table_dir/'similarity_storage.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, axis in zip(axes, ('users', 'items')):
        time_df[time_df.axis == axis].pivot(index='catalog', columns='method', values='calculation_plus_index_seconds').plot.bar(ax=ax, rot=0)
        ax.set(title='Пользователи' if axis == 'users' else 'Композиции', xlabel='Каталог', ylabel='Секунды (с построением индекса)')
    fig.tight_layout(); fig.savefig(plot_dir/'similarity_computation.png', dpi=150); plt.show()
    return time_df, storage_df
