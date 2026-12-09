"""Локальный интерфейс музыкального рекомендательного проекта."""
from pathlib import Path
import os
import sqlite3
import html

import pandas as pd
import streamlit as st

from src.app_data import baseline_ratings, build_model, effective_ratings, load_app_data, recommend_for_session
from src.database import Database

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Звучит', page_icon=':material/graphic_eq:', layout='wide', initial_sidebar_state='expanded')

st.markdown('<style>' + (ROOT / 'assets/styles.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


def ru_number(value, decimals=0):
    return f'{value:,.{decimals}f}'.replace(',', ' ').replace('.', ',')


def vinyl(rank):
    color = ['#405e70', '#705249', '#50456c', '#426b58', '#756142'][rank % 5]
    return f'<svg class="vinyl" viewBox="0 0 64 64" aria-hidden="true"><rect width="64" height="64" rx="8" fill="{color}"/><circle cx="32" cy="32" r="24" fill="#15191b"/><circle cx="32" cy="32" r="19" fill="none" stroke="#455054" stroke-width="1"/><circle cx="32" cy="32" r="14" fill="none" stroke="#455054" stroke-width="1"/><circle cx="32" cy="32" r="7" fill="{color}"/><circle cx="32" cy="32" r="2" fill="#15191b"/></svg>'


def metric_card(label, value, path):
    return f'<div class="metric-card"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="{path}" fill="none" stroke="#1ED760" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><strong>{value}</strong><small>{label}</small></div>'


@st.cache_resource(show_spinner='Подготавливаем каталог…')
def get_data():
    return load_app_data(ROOT)


@st.cache_resource(show_spinner='Подготавливаем модель рекомендаций…')
def get_model(algorithm, k, min_ratings, user_similarity, item_similarity, max_items):
    return build_model(get_data()['matrix'], algorithm, k, min_ratings, user_similarity, item_similarity, max_items)


@st.cache_data(show_spinner=False)
def get_table(name):
    path = ROOT/'results/tables'/name
    return pd.read_csv(path) if path.exists() else None


def title(eyebrow, heading, description):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(heading)
    st.markdown(f'<div class="section-note">{description}</div>', unsafe_allow_html=True)


def rating_editor(track_id, edits, baseline, page, database, profile_id):
    current = effective_ratings(baseline, edits).get(track_id)
    current_value = current['value'] if current else 3
    score = st.select_slider('Ваша оценка', options=[1, 2, 3, 4, 5], value=int(current_value), key=f'score_{page}_{st.session_state.active_profile}_{track_id}')
    a, b, c = st.columns([1.2, 1.2, 2])
    if a.button('Сохранить оценку', type='primary', key=f'save_{page}_{track_id}'):
        try:
            database.set_rating(profile_id, int(track_id), int(score))
        except (sqlite3.Error, OSError, ValueError) as error:
            st.error(f'Не удалось сохранить оценку: {error}')
        else:
            st.rerun()
    if b.button('Удалить оценку', key=f'delete_{page}_{track_id}', disabled=current is None):
        try:
            database.delete_rating(profile_id, int(track_id))
        except (sqlite3.Error, OSError, ValueError) as error:
            st.error(f'Не удалось удалить оценку: {error}')
        else:
            st.rerun()
    if track_id in baseline and track_id in edits and c.button('Вернуть расчётное предпочтение', key=f'restore_{page}_{track_id}'):
        try:
            database.restore_preference(profile_id, int(track_id))
        except (sqlite3.Error, OSError, ValueError) as error:
            st.error(f'Не удалось восстановить предпочтение: {error}')
        else:
            st.rerun()


def render_recommendations(data, user_id, edits, algorithm, n, k, min_ratings, user_similarity, item_similarity, max_items):
    model = get_model(algorithm, k, min_ratings, user_similarity, item_similarity, max_items)
    items = recommend_for_session(model, user_id, edits, n)
    if not items:
        st.info('Подходящих композиций пока нет. Попробуйте выбрать другого пользователя или изменить оценки.')
        return
    meta = data['metadata']
    for rank, item in enumerate(items, 1):
        details = meta.loc[item.track_index]
        score = item.average_preference if algorithm == 'Popularity-based' else item.score
        popular = algorithm == 'Popularity-based' or item.source == 'popularity'
        source = 'Популярно среди слушателей' if popular else ('На основе похожих композиций' if algorithm == 'Item-based' else 'На основе оценок похожих слушателей')
        label = 'Средняя оценка' if popular else 'Прогноз оценки'
        track = html.escape(str(details['track_name'])); artist = html.escape(str(details['artist_name']))
        st.markdown(f'<div class="track-card"><span class="track-number">{rank:02d}</span>{vinyl(rank)}<div class="track-text"><strong>{track}</strong><div class="track-sub">{artist}</div><div class="track-sub">{source}</div></div><div class="track-score"><strong>{ru_number(score, 2)} <small>/ 5</small></strong><span class="track-sub">{label}</span></div></div>', unsafe_allow_html=True)


try:
    data = get_data()
except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(f'Не удалось загрузить подготовленные данные: {error}. Сначала выполните предобработку этапа 3.')
    st.stop()

try:
    database = Database(os.environ.get('MUSIC_DB_PATH', str(ROOT/'data/user_data.sqlite3')))
    database.ensure_dataset_users(data['users'])
    profiles = database.list_profiles()
except (sqlite3.Error, OSError, ValueError) as error:
    st.error(f'Не удалось открыть базу пользовательских данных: {error}')
    st.stop()
if not profiles:
    st.error('Нет доступных пользователей в подготовленных данных.')
    st.stop()
if 'active_profile' not in st.session_state or st.session_state.active_profile not in profiles:
    st.session_state.active_profile = next(iter(profiles))
if 'pending_profile' in st.session_state:
    st.session_state.active_profile = st.session_state.pop('pending_profile')

with st.sidebar:
    st.markdown('<div class="brand"><svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 13v6M8 9v14M13 4v24M18 7v18M23 11v10M28 14v4" fill="none" stroke="#1ED760" stroke-width="2.5" stroke-linecap="round"/></svg><span>Звучит</span></div>', unsafe_allow_html=True)
    if 'page' not in st.session_state: st.session_state.page = 'Главная'
    for label, icon in [('Главная','home'),('Каталог','library_music'),('Мои оценки','favorite'),('Рекомендации','auto_awesome'),('Аналитика','bar_chart')]:
        if st.button(label, key=f'nav_{label}', icon=f':material/{icon}:', width='stretch', type='primary' if st.session_state.page == label else 'tertiary'):
            st.session_state.page = label
            st.rerun()
    page = st.session_state.page
    st.divider()
    st.caption('СЛУШАТЕЛЬ')
    profile_labels = {}
    name_counts = {}
    for index, (key, value) in enumerate(profiles.items(), 1):
        name = f'Слушатель {index}' if value['user_id'] is not None else value['label']
        name_counts[name] = name_counts.get(name, 0) + 1
        profile_labels[key] = name if name_counts[name] == 1 else f'{name} ({name_counts[name]})'
    st.selectbox('Активный пользователь', list(profiles), key='active_profile',
                 format_func=profile_labels.get)
    with st.expander('Новый профиль', icon=':material/person_add:'):
        new_name = st.text_input('Имя', max_chars=50, key='new_profile_name')
        if st.button('Создать пользователя', type='primary'):
            if not new_name.strip():
                st.warning('Введите имя пользователя.')
            else:
                try:
                    key = database.create_user(new_name)
                except (sqlite3.Error, OSError, ValueError) as error:
                    st.error(f'Не удалось создать пользователя: {error}')
                else:
                    st.session_state.pending_profile = key
                    st.rerun()
    st.divider()
    st.caption('Пользователи и оценки сохраняются локально на этом компьютере.')

profile_id = st.session_state.active_profile
profile = profiles[profile_id]
user_id = profile['user_id']
try:
    edits = database.get_edits(profile_id)
except sqlite3.Error as error:
    st.error(f'Не удалось прочитать пользовательские оценки: {error}')
    st.stop()
baseline = baseline_ratings(data['matrix'], user_id)
ratings = effective_ratings(baseline, edits)
meta = data['metadata']
config = data['config']

if page == 'Главная':
    st.markdown('''<div class="hero"><div class="eyebrow">Ваша музыкальная подборка</div><h1>Откройте новое звучание</h1><p>Музыка, подобранная на основе ваших предпочтений.</p></div>''', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    a.markdown(metric_card('Композиции',ru_number(len(meta)),'M9 18V5l10-2v13M9 9l10-2M9 18a3 2 0 1 1-3-2 3 2 0 0 1 3 2ZM19 16a3 2 0 1 1-3-2 3 2 0 0 1 3 2Z'),unsafe_allow_html=True)
    b.markdown(metric_card('Мои оценки',ru_number(len(ratings)),'M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1.1-1.1a5.5 5.5 0 0 0-7.8 7.8L12 21l8.8-8.6a5.5 5.5 0 0 0 0-7.8Z'),unsafe_allow_html=True)
    c.markdown(metric_card('Алгоритм','Item-based','M12 2l2.2 6.8L21 11l-6.8 2.2L12 20l-2.2-6.8L3 11l6.8-2.2L12 2ZM19 17v4M17 19h4'),unsafe_allow_html=True)
    st.write('')
    st.subheader('Рекомендуем вам')
    st.caption('Композиции подобраны с учётом вашей истории. Прогноз оценки — расчётное предпочтение от 1 до 5, а не ваша фактическая оценка.')
    render_recommendations(data, user_id, edits, 'Item-based', 5, config['user_k'], 3, 0.0, config['item_threshold'], 0)

elif page == 'Каталог':
    title('Исследуйте музыку', 'Каталог', 'Находите композиции по названию или исполнителю и добавляйте свои оценки.')
    a,b=st.columns(2)
    query_title=a.text_input('Название композиции', placeholder='Например, Starlight')
    query_artist=b.text_input('Исполнитель', placeholder='Например, Muse')
    found = meta[meta.track_name.fillna('').str.contains(query_title, case=False, regex=False) & meta.artist_name.fillna('').str.contains(query_artist, case=False, regex=False)]
    st.caption(f'Найдено композиций: {len(found)}')
    if found.empty:
        st.info('По вашему запросу ничего не найдено.')
    else:
        page_size=20
        pages=(len(found)-1)//page_size+1
        current_page=st.number_input('Страница', min_value=1, max_value=pages, value=1, step=1)
        visible=found.iloc[(current_page-1)*page_size:current_page*page_size]
        table=visible[['track_name','artist_name','average_preference','listeners']].rename(columns={'track_name':'Композиция','artist_name':'Исполнитель','average_preference':'Среднее предпочтение','listeners':'Слушатели'})
        table['Среднее предпочтение'] = table['Среднее предпочтение'].map(lambda x: ru_number(x, 2))
        st.dataframe(table, width='stretch', hide_index=True)
        labels = {track: f"{row.track_name} — {row.artist_name} · строка {offset}" for offset, (track,row) in enumerate(visible.iterrows(), 1)}
        selected=st.selectbox('Выберите композицию для оценки', visible.index.tolist(), format_func=labels.get)
        rating_editor(selected, edits, baseline, 'catalog', database, profile_id)

elif page == 'Мои оценки':
    title('Ваша коллекция', 'Мои оценки', 'Расчётное предпочтение 1 означает одно прослушивание, а не отрицательную оценку.')
    if not ratings:
        st.info('Здесь появятся ваши оценки. Найдите композицию в каталоге и оцените её.')
    else:
        rows=[{'ID':track,'Композиция':meta.loc[track,'track_name'],'Исполнитель':meta.loc[track,'artist_name'],'Оценка':entry['value'],'Источник':entry['origin']} for track,entry in ratings.items() if track in meta.index]
        frame=pd.DataFrame(rows).sort_values(['Источник','Композиция'])
        st.dataframe(frame.drop(columns=['ID']), hide_index=True, width='stretch')
        labels = {int(row['ID']): f"{row['Композиция']} — {row['Исполнитель']} · строка {i}" for i, (_,row) in enumerate(frame.iterrows(),1)}
        selected=st.selectbox('Изменить или удалить оценку', frame['ID'].tolist(), format_func=labels.get)
        rating_editor(selected, edits, baseline, 'mine', database, profile_id)

elif page == 'Рекомендации':
    title('Создано для вас', 'Рекомендации', 'Выберите подход и настройте подборку под себя.')
    left,right=st.columns([2,1])
    algorithm=left.selectbox('Алгоритм', ['Item-based','User-based','Popularity-based'], index=0, help='Item-based ищет похожие композиции, User-based — похожих слушателей, Popularity-based ранжирует по среднему предпочтению.')
    n=right.slider('Количество рекомендаций', 1, 30, 10)
    k=config['user_k']; min_ratings=3; user_similarity=0.0; item_similarity=config['item_threshold']; max_items=0
    if algorithm == 'User-based':
        x,y,z=st.columns(3)
        k=x.number_input('Количество соседей',1,50,int(k))
        min_ratings=y.number_input('Минимум оценок пользователя',1,50,3)
        user_similarity=z.slider('Минимальное подобие пользователей',0.0,1.0,0.0,0.05)
    elif algorithm == 'Item-based':
        x,y=st.columns(2)
        item_similarity=x.slider('Минимальное подобие композиций',0.0,1.0,float(item_similarity),0.05)
        max_items=y.number_input('Максимум похожих композиций · 0 = без ограничения',0,100,0)
    st.caption('Прогноз оценки — расчётное предпочтение от 1 до 5, а не фактическая пользовательская оценка. Популярные треки используются и при холодном старте. Расчётное предпочтение 1 означает одно прослушивание, а не негативную оценку.')
    render_recommendations(data,user_id,edits,algorithm,n,int(k),int(min_ratings),user_similarity,item_similarity,int(max_items))

else:
    title('Исследование', 'Аналитика', 'Результаты сохранённых экспериментов проекта. Новые вычисления качества не запускаются.')
    st.subheader('Обучающая матрица')
    matrix=data['matrix']; count=len(matrix.values); total=matrix.shape[0]*matrix.shape[1]
    a,b,c=st.columns(3)
    a.metric('Композиции',ru_number(matrix.shape[0])); b.metric('Пользователи',ru_number(matrix.shape[1])); c.metric('Плотность',f'{ru_number(count/total*100, 2)} %' if total else '—', help='Доля ненулевых предпочтений в матрице.')
    st.caption('Матрица после сокращения без порога; расчётные предпочтения и явные оценки различаются.')
    st.subheader('Сравнение форматов хранения')
    formats=get_table('matrix_storage_comparison.csv')
    if formats is not None:
        display_formats=formats[formats.catalog==config['catalog']][['format','stored_numeric_slots','python_deep_bytes','row_us','column_us']].copy()
        for col in ['stored_numeric_slots','python_deep_bytes']: display_formats[col]=display_formats[col].map(ru_number)
        for col in ['row_us','column_us']: display_formats[col]=display_formats[col].map(lambda x: ru_number(x,2))
        st.dataframe(display_formats.rename(columns={'format':'Формат','stored_numeric_slots':'Числовых элементов','python_deep_bytes':'Память Python, байт','row_us':'Строка, мкс','column_us':'Столбец, мкс'}), hide_index=True, width='stretch')
    st.subheader('Результаты Test')
    metrics=get_table('evaluation_test.csv')
    if metrics is not None:
        selected=metrics[(metrics.k==10) & (metrics.stage=='test')]
        display_metrics=selected[['algorithm','precision_at_k','recall_at_k','ndcg_at_k','prediction_coverage']].copy()
        for col in ['precision_at_k','recall_at_k','ndcg_at_k','prediction_coverage']: display_metrics[col]=display_metrics[col].map(lambda x: ru_number(x,3))
        st.dataframe(display_metrics.rename(columns={'algorithm':'Алгоритм','precision_at_k':'Precision@10','recall_at_k':'Recall@10','ndcg_at_k':'NDCG@10','prediction_coverage':'Охват прогнозов'}),hide_index=True,width='stretch')
        st.caption('Precision — доля попаданий в выдаче; Recall — доля найденных релевантных треков; NDCG учитывает их позиции.')
        st.bar_chart(selected.set_index('algorithm')[['precision_at_k','recall_at_k','ndcg_at_k']])
        st.info('Каталог охватывает только 2,20% новых пар Test. Основные метрики рассчитаны по пользователям с релевантными композициями внутри каталога.')
    st.subheader('Эксперимент с кластеризацией')
    clusters=get_table('clustering_summary.csv')
    if clusters is not None:
        display_clusters=clusters[clusters.catalog==config['catalog']][['threshold','clusters','singletons','clustering_median_ms']].copy()
        for col in ['threshold','clustering_median_ms']: display_clusters[col]=display_clusters[col].map(lambda x: ru_number(x,2))
        st.dataframe(display_clusters.rename(columns={'threshold':'Порог','clusters':'Кластеров','singletons':'Одиночных','clustering_median_ms':'Время, мс'}), hide_index=True,width='stretch')
        st.caption('Кластеризация показана как исследовательский эксперимент и не включена в основной режим рекомендаций.')
