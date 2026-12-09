"""Локальное постоянное хранение профилей и пользовательских изменений SQLite."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import uuid


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS profiles (
                    profile_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL CHECK(length(trim(display_name)) > 0),
                    dataset_user_id INTEGER UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                    track_index INTEGER NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('rated','deleted','restored')),
                    rating INTEGER,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(profile_id, track_index),
                    CHECK((state = 'rated' AND rating IS NOT NULL AND rating BETWEEN 1 AND 5)
                       OR (state IN ('deleted','restored') AND rating IS NULL))
                );
            ''')

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.execute('PRAGMA foreign_keys = ON')
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_dataset_users(self, user_ids):
        rows = [(f'existing:{int(uid)}', f'Пользователь #{int(uid)}', int(uid)) for uid in user_ids]
        with self.connect() as conn:
            conn.executemany('INSERT OR IGNORE INTO profiles(profile_id,display_name,dataset_user_id) VALUES(?,?,?)', rows)

    def create_user(self, name):
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 50:
            raise ValueError('Имя должно содержать от 1 до 50 символов')
        profile_id = 'new:' + uuid.uuid4().hex
        with self.connect() as conn:
            conn.execute('INSERT INTO profiles(profile_id,display_name,dataset_user_id) VALUES(?,?,NULL)', (profile_id, name.strip()))
        return profile_id

    def list_profiles(self):
        with self.connect() as conn:
            rows = conn.execute('SELECT profile_id,display_name,dataset_user_id FROM profiles ORDER BY dataset_user_id IS NULL, dataset_user_id, created_at, profile_id').fetchall()
        return {key: {'label': name, 'user_id': uid} for key,name,uid in rows}

    def _set(self, profile_id, track_index, state, rating=None):
        if isinstance(track_index, bool) or not isinstance(track_index, int):
            raise ValueError('ID композиции должен быть целым числом')
        if state == 'rated' and (isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 5):
            raise ValueError('Оценка должна быть целым числом от 1 до 5')
        with self.connect() as conn:
            conn.execute('''INSERT INTO preferences(profile_id,track_index,state,rating) VALUES(?,?,?,?)
                ON CONFLICT(profile_id,track_index) DO UPDATE SET state=excluded.state,
                rating=excluded.rating, updated_at=CURRENT_TIMESTAMP''', (profile_id,track_index,state,rating))

    def set_rating(self, profile_id, track_index, rating):
        self._set(profile_id, track_index, 'rated', rating)

    def delete_rating(self, profile_id, track_index):
        self._set(profile_id, track_index, 'deleted')

    def restore_preference(self, profile_id, track_index):
        self._set(profile_id, track_index, 'restored')

    def get_changes(self, profile_id):
        with self.connect() as conn:
            rows = conn.execute('SELECT track_index,state,rating FROM preferences WHERE profile_id=? ORDER BY track_index', (profile_id,)).fetchall()
        return {track: {'state': state, 'rating': rating} for track,state,rating in rows}

    def get_edits(self, profile_id):
        return {track: (entry['rating'] if entry['state'] == 'rated' else None)
                for track,entry in self.get_changes(profile_id).items() if entry['state'] != 'restored'}
