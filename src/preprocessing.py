"""Воспроизводимая подготовка данных Last.fm без обучения моделей."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import json

import pandas as pd


@dataclass(frozen=True)
class PreprocessingConfig:
    raw_path: str = "data/raw/test.gz.parquet"
    output_dir: str = "data/processed"
    columns: tuple[str, ...] = ("user_index", "track_index", "artist_name", "track_name", "timestamp")
    train_fraction: float = 0.70
    validation_end_fraction: float = 0.85
    catalog_sizes: tuple[int, ...] = (1000, 2000)
    preference_bins: tuple[int, ...] = (1, 3, 7, 15)


CONFIG = PreprocessingConfig()


def preference_from_count(count: int, config: PreprocessingConfig = CONFIG) -> int:
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("Количество прослушиваний должно быть неотрицательным целым")
    if count == 0:
        return 0
    return 1 + sum(count > threshold for threshold in config.preference_bins)


def split_events(events: pd.DataFrame, config: PreprocessingConfig = CONFIG):
    if not 0 < config.train_fraction < config.validation_end_fraction < 1:
        raise ValueError("Некорректные доли разбиения")
    if events.empty or events[["user_index", "track_index", "timestamp"]].isna().any().any():
        raise ValueError("Нет событий либо отсутствует идентификатор или время")
    ordered = events.sort_values(["timestamp", "user_index", "track_index", "track_name", "artist_name"], kind="stable", na_position="last").reset_index(drop=True)
    n = len(ordered)
    # Включаем всю группу временной метки, на которую попала граница.
    train_idx = min(n - 1, max(0, int(n * config.train_fraction) - 1))
    valid_idx = min(n - 1, max(0, int(n * config.validation_end_fraction) - 1))
    t1, t2 = ordered.at[train_idx, "timestamp"], ordered.at[valid_idx, "timestamp"]
    if t1 >= t2:
        raise ValueError("Невозможно создать три временных интервала без разделения меток")
    train = ordered.loc[ordered.timestamp <= t1].copy()
    validation = ordered.loc[(ordered.timestamp > t1) & (ordered.timestamp <= t2)].copy()
    test = ordered.loc[ordered.timestamp > t2].copy()
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("Разбиение содержит пустую выборку")
    assert train.timestamp.max() < validation.timestamp.min() and validation.timestamp.max() < test.timestamp.min()
    assert sum(map(len, (train, validation, test))) == n
    return train, validation, test


def make_catalog(train: pd.DataFrame, size: int):
    counts = train.groupby("track_index", sort=True).agg(listeners=("user_index", "nunique"), plays=("user_index", "size")).reset_index()
    ranked = counts.sort_values(["listeners", "plays", "track_index"], ascending=[False, False, True], kind="stable").head(size)
    if len(ranked) != size:
        raise ValueError(f"В train меньше {size} композиций")
    # Если частоты одинаковы: лексикографически по названию композиции, затем исполнителя; null последним.
    names = (train.groupby(["track_index", "track_name", "artist_name"], dropna=False, sort=False).size()
             .rename("name_count").reset_index()
             .sort_values(["track_index", "name_count", "track_name", "artist_name"], ascending=[True, False, True, True], na_position="last", kind="stable")
             .drop_duplicates("track_index"))
    return ranked.merge(names, on="track_index", validate="one_to_one")[['track_index', 'artist_name', 'track_name', 'listeners', 'plays', 'name_count']].reset_index(drop=True)


def make_interactions(train: pd.DataFrame, tracks: pd.DataFrame, config: PreprocessingConfig = CONFIG):
    selected = train[train.track_index.isin(tracks.track_index)]
    interactions = selected.groupby(["user_index", "track_index"], sort=True).size().rename("play_count").reset_index()
    interactions["preference"] = interactions.play_count.map(lambda x: preference_from_count(int(x), config)).astype("int8")
    return interactions


def make_preferences(interactions: pd.DataFrame, tracks: pd.DataFrame, users: pd.DataFrame):
    # Плотный CSV — учебная матрица этапа 3, не реализация формата хранения из этапа 4.
    result = interactions.pivot(index="track_index", columns="user_index", values="preference")
    return result.reindex(index=tracks.track_index, columns=users.user_index, fill_value=0).fillna(0).astype("int8")


def compare_catalog(interactions: pd.DataFrame, tracks: pd.DataFrame, users: pd.DataFrame, all_pairs: int):
    grouped = {u: set() for u in users.user_index}
    for row in interactions.itertuples(index=False):
        grouped[row.user_index].add(row.track_index)
    overlaps = [len(a & b) for a, b in combinations(grouped.values(), 2)]
    n, m, nnz = len(tracks), len(users), len(interactions)
    return {"tracks": n, "users": m, "interactions": nnz, "density": nnz / (n*m), "sparsity": 1-nnz/(n*m),
            "retained_train_interactions": nnz / all_pairs,
            "mean_overlap": sum(overlaps)/len(overlaps) if overlaps else 0,
            "zero_overlap_pairs": sum(x == 0 for x in overlaps), "user_pairs": len(overlaps),
            "zero_overlap_fraction": sum(x == 0 for x in overlaps)/len(overlaps) if overlaps else 0,
            "users_zero_in_catalog": sum(not x for x in grouped.values()),
            "users_lt_3_in_catalog": sum(len(x) < 3 for x in grouped.values())}


def cold_start(part: pd.DataFrame, train: pd.DataFrame, catalog: pd.DataFrame):
    cold_user = ~part.user_index.isin(train.user_index.unique())
    cold_track = ~part.track_index.isin(train.track_index.unique())
    outside = ~part.track_index.isin(catalog.track_index)
    return {"events": len(part), "cold_user_events": int(cold_user.sum()), "cold_track_events": int(cold_track.sum()),
            "both_cold_events": int((cold_user & cold_track).sum()), "outside_catalog_events": int(outside.sum()),
            "cold_users": int(part.loc[cold_user, "user_index"].nunique()),
            "cold_tracks": int(part.loc[cold_track, "track_index"].nunique()),
            "outside_catalog_tracks": int(part.loc[outside, "track_index"].nunique())}


def verify_matrix(interactions: pd.DataFrame, tracks: pd.DataFrame, users: pd.DataFrame, matrix: pd.DataFrame, config: PreprocessingConfig = CONFIG):
    assert tracks.track_index.is_unique and users.user_index.is_unique
    assert not interactions.duplicated(["user_index", "track_index"]).any()
    assert list(matrix.index) == tracks.track_index.tolist() and list(matrix.columns) == users.user_index.tolist()
    assert matrix.shape == (len(tracks), len(users)) and int((matrix != 0).sum().sum()) == len(interactions)
    assert matrix.min().min() >= 0 and matrix.max().max() <= 5
    for row in interactions.itertuples(index=False):
        assert matrix.at[row.track_index, row.user_index] == preference_from_count(int(row.play_count), config) == row.preference


def run(root: Path | str = ".", config: PreprocessingConfig = CONFIG):
    root = Path(root).resolve()
    output = root / config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(root / config.raw_path, columns=list(config.columns))
    clean = raw.loc[:, list(config.columns)].copy()
    # Не удаляем никакие записи; отсутствие обязательного ключа или времени — ошибка, а не молчаливое удаление.
    train, validation, test = split_events(clean, config)
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        part.to_csv(output / f"{name}.csv", index=False, date_format="%Y-%m-%d %H:%M:%S.%f")
    users = pd.DataFrame({"user_index": sorted(train.user_index.unique())})
    users.to_csv(output / "users.csv", index=False)
    all_pairs = len(train[["user_index", "track_index"]].drop_duplicates())
    summary = {"config": {"train_fraction": config.train_fraction, "validation_end_fraction": config.validation_end_fraction,
                           "catalog_sizes": list(config.catalog_sizes), "preference_bins": list(config.preference_bins)},
               "cleaning": {"raw_events": len(raw), "clean_events": len(clean), "removed_events": len(raw)-len(clean),
                            "columns": list(clean.columns), "missing_values": {str(k): int(v) for k,v in clean.isna().sum().items()}},
               "splits": {}, "catalogs": {}}
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        summary["splits"][name] = {"events": len(part), "fraction": len(part)/len(clean), "start": str(part.timestamp.min()),
                                   "end": str(part.timestamp.max()), "users": int(part.user_index.nunique()), "tracks": int(part.track_index.nunique())}
    for size in config.catalog_sizes:
        dest = output if size == config.catalog_sizes[0] else output / f"catalog_{size}"
        dest.mkdir(parents=True, exist_ok=True)
        tracks = make_catalog(train, size)
        interactions = make_interactions(train, tracks, config)
        matrix = make_preferences(interactions, tracks, users)
        verify_matrix(interactions, tracks, users, matrix, config)
        tracks.to_csv(dest / "tracks.csv", index=False)
        interactions.to_csv(dest / "interactions.csv", index=False)
        matrix.to_csv(dest / "preferences.csv", index_label="track_index")
        comparison = compare_catalog(interactions, tracks, users, all_pairs)
        comparison["preference_distribution"] = {str(k): int(v) for k, v in interactions.preference.value_counts().sort_index().items()}
        comparison["cold_start"] = {name: cold_start(part, train, tracks) for name, part in (("validation", validation), ("test", test))}
        summary["catalogs"][str(size)] = comparison
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
