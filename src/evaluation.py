"""Оценка train/validation/test без готовых рекомендательных алгоритмов."""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.clustering import agglomerative_clustering
from src.matrix_reduction import reduce_preference_matrix
from src.matrix_storage import CSR, load_preferences_csv
from src.preprocessing import preference_from_count
from src.recommenders import PopularityRecommender, UserBasedRecommender, ItemBasedRecommender

KS = (5, 10, 20)
USER_K = (1, 3, 5, 10, 20)
ITEM_THRESHOLDS = (0.3, 0.5, 0.7, 0.85)
CLUSTER_THRESHOLDS = (0.3, 0.5, 0.7, 0.85)


def ranking_metrics(recommended, relevant, k):
    """Precision@K с делителем K; Recall/NDCG не определены без релевантных."""
    if k <= 0 or len(recommended) != len(set(recommended)):
        raise ValueError('Некорректный K или повторяющиеся рекомендации')
    relevant = set(relevant)
    hits = [1 if item in relevant else 0 for item in recommended[:k]]
    precision = sum(hits) / k
    if not relevant:
        return precision, None, None
    recall = sum(hits) / len(relevant)
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return precision, recall, dcg / ideal


def assert_temporal_split(train, validation, test=None):
    parts = [train, validation] + ([test] if test is not None else [])
    for frame in parts:
        if frame.empty or frame.timestamp.isna().any():
            raise ValueError('Пустая выборка или отсутствует timestamp')
    if any(left.timestamp.max() >= right.timestamp.min() for left,right in zip(parts, parts[1:])):
        raise ValueError('Временная утечка или одинаковая метка на границе')


def read_events(path):
    return pd.read_csv(path, usecols=['user_index','track_index','timestamp'], parse_dates=['timestamp'])


def build_truth(train, heldout, catalog):
    """Уникальные новые пары относительно полной истории train; размеры до фильтрации сохранены."""
    train_pairs = set(zip(train.user_index, train.track_index))
    train_users = set(train.user_index)
    held_counts = heldout.groupby(['user_index','track_index']).size()
    all_new, eligible, counts, seen = defaultdict(set), defaultdict(set), {}, defaultdict(set)
    for user, track in train_pairs:
        seen[user].add(track)
    catalog = set(catalog)
    for (user, track), count in held_counts.items():
        if (user, track) not in train_pairs:
            all_new[user].add(track)
            if track in catalog:
                eligible[user].add(track)
                counts[(user, track)] = int(count)
    users = sorted(heldout.user_index.unique().tolist())
    stats = {'heldout_users':len(users), 'cold_users':sum(u not in train_users for u in users),
             'users_without_any_new':sum(not all_new[u] for u in users),
             'users_without_eligible_new':sum(not eligible[u] for u in users),
             'new_pairs_all':sum(len(all_new[u]) for u in users),
             'new_pairs_in_catalog':sum(len(eligible[u]) for u in users),
             'new_pairs_outside_catalog':sum(len(all_new[u]-catalog) for u in users),
             'new_pairs_cold_user':sum(len(all_new[u]) for u in users if u not in train_users)}
    stats['catalog_relevance_coverage'] = stats['new_pairs_in_catalog']/stats['new_pairs_all'] if stats['new_pairs_all'] else None
    return users, all_new, eligible, counts, seen, stats


def measure_model(model, algorithm, users, eligible, counts, seen, catalog, prepare_seconds, all_new=None, train_users=None):
    """Получить все доступные прогнозы существующих моделей один раз для всех K и fallback."""
    catalog_set = set(catalog)
    predictions = {}
    full_times, top10_times = [], []
    user_positions = {user:i for i,user in enumerate(model.matrix.user_ids)}
    for user in users:
        # Не заменяем реальные оценки: передаём только историю, отсутствующую в CSR модели.
        position = user_positions.get(user)
        represented = ({model.matrix.track_ids[i] for i,_ in model.matrix.nonzero_column(position)}
                       if position is not None else set())
        known = {track: 1 for track in (seen[user] & catalog_set) - represented}
        start = time.perf_counter()
        raw = model.recommend(user, n=len(catalog), known_preferences=known)
        full_times.append(time.perf_counter()-start)
        start = time.perf_counter()
        model.recommend(user, n=10, known_preferences=known)
        top10_times.append(time.perf_counter()-start)
        rows = []
        for rec in raw:
            source = 'popularity' if algorithm == 'popularity' else rec.source
            score = rec.average_preference if algorithm == 'popularity' else rec.score
            assert rec.track_index in catalog_set and rec.track_index not in seen[user]
            rows.append((rec.track_index, float(score), source))
        assert len({x[0] for x in rows}) == len(rows)
        predictions[user] = rows
    metrics = []
    for fallback in ((True,) if algorithm == 'popularity' else (True, False)):
        for k in KS:
            macro, all_users_p, full_recalls, cold_ndcgs, warm_ndcgs = [], [], [], [], []
            returned_tracks, personal, returned = set(), 0, 0
            y_true, y_pred = [], []
            eligible_targets = 0
            for user in users:
                rows = predictions[user]
                if not fallback:
                    rows = [row for row in rows if row[2] != 'popularity']
                top = rows[:k]
                ids = [row[0] for row in top]
                precision, recall, ndcg = ranking_metrics(ids, eligible[user], k)
                all_users_p.append(precision)
                if eligible[user]:
                    macro.append((precision, recall, ndcg))
                    if train_users is not None:
                        (warm_ndcgs if user in train_users else cold_ndcgs).append(ndcg)
                if all_new is not None and all_new[user]:
                    full_recalls.append(len(set(ids) & all_new[user])/len(all_new[user]))
                returned_tracks.update(ids)
                returned += len(top)
                personal += sum(row[2] != 'popularity' for row in top)
                # Для ошибок используем все доступные персональные прогнозы, а не только Top-K.
                score_map = {track:score for track,score,source in predictions[user]
                             if algorithm == 'popularity' or source != 'popularity'}
                for track in eligible[user]:
                    eligible_targets += 1
                    if track in score_map:
                        y_true.append(preference_from_count(counts[(user,track)]))
                        y_pred.append(score_map[track])
            metrics.append({'algorithm':algorithm, 'fallback':fallback, 'k':k,
                'precision_at_k':statistics.mean(x[0] for x in macro) if macro else None,
                'recall_at_k':statistics.mean(x[1] for x in macro) if macro else None,
                'ndcg_at_k':statistics.mean(x[2] for x in macro) if macro else None,
                'precision_all_users':statistics.mean(all_users_p) if all_users_p else None,
                'recall_full_history':statistics.mean(full_recalls) if full_recalls else None,
                'users_with_full_relevant':len(full_recalls),
                'cold_eligible_users':len(cold_ndcgs), 'warm_eligible_users':len(warm_ndcgs),
                'cold_ndcg_at_k':statistics.mean(cold_ndcgs) if cold_ndcgs else None,
                'warm_ndcg_at_k':statistics.mean(warm_ndcgs) if warm_ndcgs else None,
                'eligible_users':len(macro), 'all_users':len(users),
                'catalog_coverage':len(returned_tracks)/len(catalog) if catalog else None,
                'prediction_coverage':len(y_true)/eligible_targets if eligible_targets else None,
                'prediction_pairs':len(y_true), 'eligible_target_pairs':eligible_targets,
                'mae':float(mean_absolute_error(y_true,y_pred)) if y_true else None,
                'rmse':math.sqrt(float(mean_squared_error(y_true,y_pred))) if y_true else None,
                'personalized_share':personal/returned if returned else None,
                'returned_recommendations':returned, 'preparation_seconds':prepare_seconds,
                'recommend_top10_mean_ms':statistics.mean(top10_times)*1000 if top10_times else None,
                'all_scores_mean_ms':statistics.mean(full_times)*1000 if full_times else None})
    return metrics


def construct_models(root, catalog_size, filter_threshold):
    base = root/'data/processed' if catalog_size == 1000 else root/'data/processed/catalog_2000'
    matrix, tracks, users = load_preferences_csv(base/'preferences.csv')
    tracks, users, matrix, *_ = reduce_preference_matrix(tracks,users,matrix,filter_threshold)
    csr = CSR(matrix, tracks, users)
    models, timing = {}, {}
    for name, cls in [('popularity',PopularityRecommender),('user',UserBasedRecommender),('item',ItemBasedRecommender)]:
        start = time.perf_counter(); models[name] = cls(csr); timing[name] = time.perf_counter()-start
    return tracks, models, timing


def eval_config(model, algorithm, train, validation, catalog, prepare_seconds, config):
    users, all_new, eligible, counts, seen, stats = build_truth(train,validation,catalog)
    rows = measure_model(model, algorithm, users, eligible, counts, seen, catalog, prepare_seconds, all_new, set(train.user_index))
    return [{**config, **stats, **row} for row in rows]


def choose(rows):
    """NDCG@10, затем Recall@10, охват каталога, меньшее время и простота."""
    usable = [r for r in rows if r['k']==10 and r['ndcg_at_k'] is not None]
    return max(usable, key=lambda x:(x['ndcg_at_k'], x['recall_at_k'], x['catalog_relevance_coverage'],
                                     -x['preparation_seconds'], -x['catalog'], x['filter']=='none'))


def run_validation(root=Path('.')):
    root = Path(root); out=root/'results/tables'; out.mkdir(parents=True,exist_ok=True)
    train=read_events(root/'data/processed/train.csv'); val=read_events(root/'data/processed/validation.csv')
    assert_temporal_split(train,val)
    rows=[]; cache={}
    # Этап 1: каталог и фильтрация при исходных параметрах всех трёх методов.
    for catalog in (1000,2000):
        for filt in (None,2):
            tracks,models,timing=construct_models(root,catalog,filt)
            cache[(catalog,filt)]=(tracks,models,timing)
            for name in ('popularity','user','item'):
                cfg={'stage':'catalog_filter','catalog':catalog,'filter':'none' if filt is None else 'mean2',
                     'user_k':1,'item_threshold':0.85,'cluster_threshold':None}
                rows.extend(eval_config(models[name],name,train,val,tracks,timing[name],cfg))
            print(f'Validation: каталог {catalog}, фильтр {filt}',flush=True)
    best_dataset=choose(rows)
    chosen_catalog=best_dataset['catalog']; chosen_filter=None if best_dataset['filter']=='none' else 2
    tracks,models,timing=cache[(chosen_catalog,chosen_filter)]
    # Этап 2: K, матрица подобий пользователей переиспользуется.
    for k in USER_K:
        models['user'].k=k
        cfg={'stage':'user_k','catalog':chosen_catalog,'filter':best_dataset['filter'],'user_k':k,'item_threshold':0.85,'cluster_threshold':None}
        rows.extend(eval_config(models['user'],'user',train,val,tracks,timing['user'],cfg))
        print(f'Validation: K={k}',flush=True)
    best_user=choose([r for r in rows if r['stage']=='user_k']); models['user'].k=best_user['user_k']
    # Этап 3: порог Item-based, матрица подобий композиций переиспользуется.
    for threshold in ITEM_THRESHOLDS:
        models['item'].min_similarity=threshold
        cfg={'stage':'item_threshold','catalog':chosen_catalog,'filter':best_dataset['filter'],'user_k':best_user['user_k'],'item_threshold':threshold,'cluster_threshold':None}
        rows.extend(eval_config(models['item'],'item',train,val,tracks,timing['item'],cfg))
        print(f'Validation: Item R={threshold}',flush=True)
    best_item=choose([r for r in rows if r['stage']=='item_threshold'])
    # Этап 4: кластеризация использует ту же пользовательскую матрицу подобий.
    for threshold in CLUSTER_THRESHOLDS:
        start=time.perf_counter(); clusters=agglomerative_clustering(models['user'].similarities,threshold); elapsed=time.perf_counter()-start
        models['user'].clusters=clusters
        models['user'].cluster_membership={u:i for i,cluster in enumerate(clusters) for u in cluster}
        cfg={'stage':'cluster','catalog':chosen_catalog,'filter':best_dataset['filter'],'user_k':best_user['user_k'],'item_threshold':best_item['item_threshold'],'cluster_threshold':threshold}
        rows.extend(eval_config(models['user'],'user',train,val,tracks,timing['user']+elapsed,cfg))
        print(f'Validation: кластер R={threshold}',flush=True)
    best_cluster=choose([r for r in rows if r['stage']=='cluster'])
    # Кластерный режим оставляем для Test только при выигрыше NDCG и Recall и снижении времени выдачи.
    use_cluster = (best_cluster['ndcg_at_k'] > best_user['ndcg_at_k'] and best_cluster['recall_at_k'] >= best_user['recall_at_k']
                   and best_cluster['recommend_top10_mean_ms'] < best_user['recommend_top10_mean_ms'])
    best_pop=choose([r for r in rows if r['stage']=='catalog_filter' and r['catalog']==chosen_catalog and r['filter']==best_dataset['filter'] and r['algorithm']=='popularity'])
    best_overall=choose([best_pop,best_user,best_item] + ([best_cluster] if use_cluster else []))
    fixed={'catalog':chosen_catalog,'filter':best_dataset['filter'],'user_k':best_user['user_k'],
           'user_fallback':bool(best_user['fallback']), 'item_threshold':best_item['item_threshold'],
           'item_fallback':bool(best_item['fallback']), 'cluster_test':bool(use_cluster),
           'cluster_threshold':best_cluster['cluster_threshold'] if use_cluster else None,
           'cluster_fallback':bool(best_cluster['fallback']) if use_cluster else None,
           'primary_algorithm':best_overall['algorithm'], 'selection_metric':'validation NDCG@10; tie: Recall, relevance coverage, preparation time, catalog size',
           'selection_scope':'sequential, not exhaustive'}
    (out/'evaluation_fixed_config.json').write_text(json.dumps(fixed,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(rows).to_csv(out/'evaluation_validation.csv',index=False,encoding='utf-8-sig')
    return pd.DataFrame(rows), fixed


def run_test(root=Path('.')):
    root=Path(root); out=root/'results/tables'
    # Параметры фиксируются на диске до первого чтения test.
    fixed=json.loads((out/'evaluation_fixed_config.json').read_text(encoding='utf-8'))
    train=read_events(root/'data/processed/train.csv'); val=read_events(root/'data/processed/validation.csv'); test=read_events(root/'data/processed/test.csv')
    assert_temporal_split(train,val,test)
    filt=None if fixed['filter']=='none' else 2
    tracks,models,timing=construct_models(root,fixed['catalog'],filt)
    models['user'].k=fixed['user_k']; models['item'].min_similarity=fixed['item_threshold']
    rows=[]
    for name in ('popularity','user','item'):
        cfg={'stage':'test','catalog':fixed['catalog'],'filter':fixed['filter'],'user_k':fixed['user_k'],
             'item_threshold':fixed['item_threshold'],'cluster_threshold':None}
        results=eval_config(models[name],name,train,test,tracks,timing[name],cfg)
        selected_fallback=True if name=='popularity' else fixed[name+'_fallback']
        rows.extend(r for r in results if r['fallback']==selected_fallback)
        print(f'Test: {name}',flush=True)
    if fixed['cluster_test']:
        start=time.perf_counter(); clusters=agglomerative_clustering(models['user'].similarities,fixed['cluster_threshold']); elapsed=time.perf_counter()-start
        models['user'].cluster_membership={u:i for i,c in enumerate(clusters) for u in c}
        cfg={'stage':'test_cluster','catalog':fixed['catalog'],'filter':fixed['filter'],'user_k':fixed['user_k'],
             'item_threshold':fixed['item_threshold'],'cluster_threshold':fixed['cluster_threshold']}
        rows.extend(r for r in eval_config(models['user'],'user',train,test,tracks,timing['user']+elapsed,cfg) if r['fallback']==fixed['cluster_fallback'])
    df=pd.DataFrame(rows); df.to_csv(out/'evaluation_test.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(7,4)); df[df.k==10].set_index('algorithm')[['precision_at_k','recall_at_k','ndcg_at_k']].plot.bar(ax=ax,rot=0)
    ax.set(title='Test: метрики на допустимых кандидатах',ylabel='Значение'); fig.tight_layout(); fig.savefig(root/'results/plots/evaluation_test_metrics.png',dpi=150); plt.show()
    return df
