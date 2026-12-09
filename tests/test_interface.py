import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

from src.database import Database

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(AppTest is None, 'Не установлен доступный Streamlit')
class InterfaceTests(unittest.TestCase):
    def test_navigation_and_persistent_rating_flow(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder, patch.dict(os.environ, {'MUSIC_DB_PATH':str(Path(folder)/'ui.sqlite3')}):
            app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=120).run()
            self.assertFalse(app.exception)
            for page in ('Каталог', 'Мои оценки', 'Рекомендации', 'Аналитика', 'Главная'):
                next(x for x in app.button if x.label == page).click().run()
                self.assertFalse(app.exception, page)
            next(x for x in app.text_input if x.label == 'Имя').set_value('Тестовый слушатель')
            next(x for x in app.button if x.label == 'Создать пользователя').click().run()
            self.assertFalse(app.exception)
            profile = app.session_state['active_profile']
            self.assertTrue(profile.startswith('new:'))
            next(x for x in app.button if x.label == 'Каталог').click().run()
            selected = int(next(x for x in app.selectbox if x.label == 'Выберите композицию для оценки').value)
            app.select_slider[0].set_value(4)
            next(x for x in app.button if x.label == 'Сохранить оценку').click().run()
            self.assertEqual(Database(Path(folder)/'ui.sqlite3').get_edits(profile)[selected], 4)
            next(x for x in app.button if x.label == 'Мои оценки').click().run()
            app.select_slider[0].set_value(2)
            next(x for x in app.button if x.label == 'Сохранить оценку').click().run()
            self.assertEqual(Database(Path(folder)/'ui.sqlite3').get_edits(profile)[selected], 2)
            next(x for x in app.button if x.label == 'Каталог').click().run()
            self.assertEqual(app.select_slider[0].value, 2)
            next(x for x in app.button if x.label == 'Мои оценки').click().run()
            other = AppTest.from_file(str(ROOT/'app.py'), default_timeout=120).run()
            self.assertIn(profile, Database(Path(folder)/'ui.sqlite3').list_profiles())
            next(x for x in other.selectbox if x.label == 'Активный пользователь').set_value(profile).run()
            next(x for x in other.button if x.label == 'Мои оценки').click().run()
            self.assertFalse(other.exception)
            self.assertEqual(len(other.dataframe), 1)
            next(x for x in app.button if x.label == 'Удалить оценку').click().run()
            self.assertIsNone(Database(Path(folder)/'ui.sqlite3').get_edits(profile)[selected])
            next(x for x in app.button if x.label == 'Рекомендации').click().run()
            for algorithm in ('Popularity-based','User-based','Item-based'):
                next(x for x in app.selectbox if x.label == 'Алгоритм').set_value(algorithm).run()
                self.assertFalse(app.exception, algorithm)


if __name__ == '__main__': unittest.main()
