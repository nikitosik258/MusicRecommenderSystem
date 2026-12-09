"""Эксперимент сравнения учебных форматов без реализации рекомендательных алгоритмов."""

from pathlib import Path
import gc
import platform
import random
import statistics
import time

import matplotlib.pyplot as plt
import pandas as pd

from src.matrix_storage import COO, CSR, Dense, ELLPACK, load_preferences_csv

FORMATS = (Dense, COO, CSR, ELLPACK)
REPEATS = 5
SEED = 413


def median_time(action, repeats=REPEATS):
    samples = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter_ns()
        action()
        samples.append(time.perf_counter_ns() - start)
    return statistics.median(samples) / 1_000_000


def benchmark(root=Path('.')):
    root = Path(root)
    table_dir, plot_dir = root / 'results/tables', root / 'results/plots'
    table_dir.mkdir(parents=True, exist_ok=True); plot_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for size, path in [(1000, 'data/processed/preferences.csv'), (2000, 'data/processed/catalog_2000/preferences.csv')]:
        matrix, tracks, users = load_preferences_csv(root / path)
        rng = random.Random(SEED)
        element_queries = [(rng.randrange(len(tracks)), rng.randrange(len(users))) for _ in range(30)]
        row_queries = [rng.randrange(len(tracks)) for _ in range(10)]
        col_queries = [rng.randrange(len(users)) for _ in range(10)]
        for cls in FORMATS:
            obj = cls(matrix, tracks, users)
            assert obj.to_dense() == matrix
            obj.get(*element_queries[0]); obj.row(row_queries[0]); obj.column(col_queries[0])
            conversion = median_time(lambda: cls(matrix, tracks, users))
            row = {'catalog': size, 'format': cls.__name__, 'rows': len(tracks), 'columns': len(users),
                   'nonzero': sum(x != 0 for r in matrix for x in r), 'stored_numeric_slots': obj.stored_slots(),
                   'theoretical_bytes': obj.theoretical_bytes(), 'python_deep_bytes': obj.python_bytes(),
                   'conversion_ms': conversion,
                   'element_us': median_time(lambda: [obj.get(i, j) for i, j in element_queries]) * 1000 / len(element_queries),
                   'row_us': median_time(lambda: [obj.row(i) for i in row_queries]) * 1000 / len(row_queries),
                   'column_us': median_time(lambda: [obj.column(j) for j in col_queries]) * 1000 / len(col_queries),
                   'restore_ms': median_time(obj.to_dense), 'repeats': REPEATS, 'seed': SEED}
            records.append(row)
            print(f"{size} {cls.__name__}: conversion={conversion:.2f} ms, restore={row['restore_ms']:.2f} ms", flush=True)
    results = pd.DataFrame(records)
    results.to_csv(table_dir / 'matrix_storage_comparison.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, size in zip(axes, (1000, 2000)):
        part = results[results.catalog == size].set_index('format')
        part[['theoretical_bytes', 'python_deep_bytes']].div(1024).plot.bar(ax=ax, rot=0)
        ax.set(title=f'{size} композиций', ylabel='КиБ', xlabel='Формат')
    fig.suptitle('Объём хранения: модель и объекты Python'); fig.tight_layout()
    fig.savefig(plot_dir / 'matrix_storage_memory.png', dpi=150); plt.show()
    print('Python:', platform.python_version(), 'платформа:', platform.platform(), 'повторов:', REPEATS, 'seed:', SEED)
    return results
