import unittest
from pathlib import Path

from src.matrix_storage import CSR, Dense, load_preferences_csv
from src.matrix_reduction import reduce_preference_matrix
from src.recommenders import PopularityRecommender, UserBasedRecommender, ItemBasedRecommender, predict_user_rating, predict_item_rating


class PopularityTests(unittest.TestCase):
    def setUp(self):
        # 9 и 3 имеют среднее 4; у 3 и 7 одинаковые среднее и число слушателей.
        self.matrix = CSR([[4, 4], [4, 0], [4, 4], [0, 0], [1, 0]], [9, 8, 3, 5, 7], [10, 11])
        self.model = PopularityRecommender(self.matrix)

    def test_average_sort_and_exclusion(self):
        self.assertEqual([x.track_index for x in self.model.ranking], [3, 9, 8, 7])
        self.assertEqual([(x.average_preference, x.listeners) for x in self.model.ranking], [(4,2),(4,2),(4,1),(1,1)])
        self.assertEqual(self.model.recommend(10), [])
        self.assertEqual([x.track_index for x in self.model.recommend(11)], [8, 7])

    def test_cold_start_and_known_preferences(self):
        self.assertEqual([x.track_index for x in self.model.recommend()], [3,9,8,7])
        self.assertEqual([x.track_index for x in self.model.recommend(123, known_preferences={3: 5, 9: 0, 999: 2})], [9,8,7])
        self.assertEqual([x.track_index for x in self.model.recommend(11, known_preferences={8: 2})], [7])
        self.assertEqual([x.track_index for x in self.model.recommend(123, n=2)], [3,9])
        self.assertEqual(self.model.recommend(123, n=0), [])
        self.assertEqual(len(self.model.recommend(123, n=100)), 4)

    def test_empty_and_invalid_input(self):
        self.assertEqual(PopularityRecommender(CSR([], [], [1])).recommend(), [])
        self.assertEqual(PopularityRecommender(CSR([[0]], [1], [1])).recommend(), [])
        with self.assertRaises(TypeError): PopularityRecommender(Dense([[1]], [1], [1]))
        for n in (-1, 1.5, True):
            with self.assertRaises(ValueError): self.model.recommend(n=n)
        for value in (-1, 6, float('nan'), True):
            with self.assertRaises(ValueError): self.model.recommend(known_preferences={3: value})
        with self.assertRaises(TypeError): self.model.recommend(known_preferences=[3])

    def test_real_catalogs_against_independent_reference(self):
        root = Path(__file__).resolve().parents[1]
        for path in ('data/processed/preferences.csv', 'data/processed/catalog_2000/preferences.csv'):
            original, tracks, users = load_preferences_csv(root / path)
            tracks, users, matrix, *_ = reduce_preference_matrix(tracks, users, original, None)
            model = PopularityRecommender(CSR(matrix, tracks, users))
            user = users[0]
            position = users.index(user)
            expected = []
            for track, row in zip(tracks, matrix):
                values = [value for value in row if value != 0]
                if values and row[position] == 0:
                    expected.append((track, sum(values)/len(values), len(values)))
            expected.sort(key=lambda item: (-item[1], -item[2], item[0]))
            actual = model.recommend(user)
            self.assertEqual([(x.track_index, x.average_preference, x.listeners) for x in actual], expected[:10])


class ItemBasedTests(unittest.TestCase):
    def setUp(self):
        # Строка 13 похожа на 10 и 11 с косинусами 0.8 и 0.6.
        self.matrix = CSR([[5,0], [0,5], [5,0], [4,3], [0,0]], [10,11,12,13,14], [1,2])

    def test_formula_and_zero_denominator(self):
        self.assertAlmostEqual(predict_item_rating([(0.8, 5), (0.6, 1)]), 4.6/1.4)
        self.assertIsNone(predict_item_rating([]))
        self.assertIsNone(predict_item_rating([(0.0, 3)]))

    def test_thresholds_limit_and_tie(self):
        ratings = {10:5, 11:1}
        model = ItemBasedRecommender(self.matrix, min_similarity=0.6)
        result = {x.track_index:x for x in model.recommend(None, known_preferences=ratings)}
        self.assertEqual(result[12].score, 5)
        self.assertAlmostEqual(result[13].score, 4.6/1.4)
        self.assertTrue(all(result[i].source == 'item_based' for i in [12,13]))
        limited = ItemBasedRecommender(self.matrix, min_similarity=0.6, max_similar_items=1)
        self.assertEqual({x.track_index:x.score for x in limited.recommend(None, known_preferences=ratings)}[13], 5)
        at_boundary = ItemBasedRecommender(self.matrix, min_similarity=0.8)
        self.assertEqual({x.track_index:x.score for x in at_boundary.recommend(None, known_preferences=ratings)}[13], 5)
        above = ItemBasedRecommender(self.matrix, min_similarity=0.800001)
        self.assertEqual({x.track_index:x.source for x in above.recommend(None, known_preferences=ratings)}[13], 'popularity')
        tied = CSR([[5,0], [5,0], [5,0]], [10,40,20], [1,2])
        self.assertEqual([x.track_index for x in ItemBasedRecommender(tied).recommend(None, known_preferences={10:4})], [20,40])

    def test_cold_start_fallback_and_exclusion(self):
        model = ItemBasedRecommender(self.matrix)
        cold = model.recommend(None)
        self.assertTrue(cold and all(x.source == 'popularity' for x in cold))
        self.assertEqual([x.track_index for x in cold], [x.track_index for x in model.popularity.recommend()])
        result = model.recommend(1, known_preferences={11:2, 13:0})
        self.assertTrue(all(x.track_index not in (10,11,12,13) for x in result))
        new = model.recommend(999, known_preferences={10:5})
        self.assertEqual(new[0].track_index, 12)
        self.assertEqual(new[0].source, 'item_based')
        self.assertTrue(any(x.source == 'popularity' for x in new))
        self.assertEqual(len(new), len({x.track_index for x in new}))
        self.assertEqual(model.recommend(n=0), [])
        no_overlap = ItemBasedRecommender(self.matrix, min_similarity=0).recommend(None, known_preferences={14:4})
        self.assertTrue(no_overlap and all(x.source == 'popularity' for x in no_overlap))

    def test_invalid_and_empty(self):
        for kwargs in ({'min_similarity':-0.1}, {'min_similarity':1.1}, {'min_similarity':float('nan')}, {'max_similar_items':0}, {'max_similar_items':True}):
            with self.assertRaises(ValueError): ItemBasedRecommender(self.matrix, **kwargs)
        with self.assertRaises(TypeError): ItemBasedRecommender(Dense([[1]], [1], [1]))
        self.assertEqual(ItemBasedRecommender(CSR([], [], [])).recommend(), [])
        with self.assertRaises(ValueError): ItemBasedRecommender(self.matrix).recommend(n=-1)


class UserBasedTests(unittest.TestCase):
    def setUp(self):
        # Пользователь 10 оценил первые 3 трека; 20 и 30 активны, 40 неактивен.
        matrix = [[5, 5, 1, 0], [3, 3, 1, 0], [4, 4, 1, 0], [0, 5, 2, 5], [0, 0, 4, 0]]
        self.matrix = CSR(matrix, [100, 101, 102, 103, 104], [10, 20, 30, 40])
        self.model = UserBasedRecommender(self.matrix, k=1)

    def test_formula_and_bounds(self):
        self.assertAlmostEqual(predict_user_rating(3, [(0.8, 5, 3), (0.4, 2, 3)]), 4.0)
        self.assertEqual(predict_user_rating(5, [(1, 5, 1)]), 5)
        self.assertEqual(predict_user_rating(1, [(1, 1, 5)]), 1)
        self.assertIsNone(predict_user_rating(3, []))
        self.assertIsNone(predict_user_rating(3, [(0, 5, 3)]))

    def test_neighbors_and_exclusion(self):
        result = self.model.recommend(10, n=5)
        self.assertEqual([x.track_index for x in result], [104, 103])
        self.assertTrue(all(x.source == 'user_based' for x in result))
        # Для 104 сосед 20 не оценивал товар, прогноз соседа 30 ограничивается сверху.
        self.assertEqual(result[0].score, 5.0)
        # Для 103 ближайший допустимый сосед 20 имеет среднее 4.25.
        self.assertAlmostEqual(result[1].score, 4.75)
        self.assertTrue(all(x.track_index not in (100, 101, 102) for x in result))

    def test_two_neighbors_and_tie_break(self):
        model = UserBasedRecommender(self.matrix, k=2)
        result = {x.track_index: x for x in model.recommend(10)}
        a = 50 / ((50 * 75) ** .5)
        b = 12 / ((50 * 23) ** .5)
        expected = 4 + ((5 - 4.25) * a + (2 - 1.8) * b) / (a + b)
        self.assertAlmostEqual(result[103].score, expected)
        tied = CSR([[4,4], [4,4], [4,4], [0,4], [0,4]], [11,12,13,40,20], [1,2])
        ranked = UserBasedRecommender(tied).recommend(1)
        self.assertEqual([x.track_index for x in ranked], [20,40])

    def test_cold_new_known_and_fallback(self):
        cold = self.model.recommend(None, n=3)
        self.assertTrue(all(item.source == 'popularity' for item in cold))
        self.assertEqual([x.track_index for x in cold], [x.track_index for x in self.model.popularity.recommend(n=3)])
        known = {100: 5, 101: 3, 102: 4}
        new = self.model.recommend(999, known_preferences=known)
        existing = self.model.recommend(10)
        self.assertEqual([x.track_index for x in new], [x.track_index for x in existing])
        for a,b in zip(new,existing): self.assertAlmostEqual(a.score,b.score)
        self.assertTrue(all(x.source == 'user_based' for x in new))
        insufficient = self.model.recommend(999, known_preferences={100: 5})
        self.assertTrue(all(item.source == 'popularity' and item.track_index != 100 for item in insufficient))
        self.assertTrue(all(item.source == 'popularity' for item in self.model.recommend(40)))
        self.assertEqual(self.model.recommend(10, 0), [])

    def test_zero_overlap_threshold_and_fill(self):
        model = UserBasedRecommender(self.matrix, min_similarity=0.7)
        result = model.recommend(999, known_preferences={100: 1, 101: 1, 102: 1})
        # Более близкий сосед оценил 103, но не 104; остаток дополняется популярностью.
        self.assertTrue(any(x.source == 'user_based' for x in result))
        self.assertTrue(any(x.source == 'popularity' for x in result))
        orthogonal = self.model.recommend(999, known_preferences={104: 5, 999: 5})
        self.assertTrue(all(x.source == 'popularity' and x.track_index != 104 for x in orthogonal))
        self.assertEqual(len({x.track_index for x in result}), len(result))
        no_neighbors = UserBasedRecommender(self.matrix, min_similarity=1.0).recommend(10)
        self.assertTrue(no_neighbors and all(x.source == 'popularity' for x in no_neighbors))
        updated = self.model.recommend(10, known_preferences={103: 5})
        self.assertTrue(all(x.track_index != 103 for x in updated))

    def test_invalid_parameters_and_empty_catalog(self):
        for params in ({'k':0}, {'min_ratings':0}, {'min_similarity':-0.1}, {'min_similarity':float('nan')}):
            with self.assertRaises(ValueError): UserBasedRecommender(self.matrix, **params)
        with self.assertRaises(ValueError): self.model.recommend(n=-1)
        with self.assertRaises(ValueError): self.model.recommend(known_preferences={100: 6})
        with self.assertRaises(ValueError): self.model.recommend(known_preferences={100: 0.5})
        self.assertEqual(UserBasedRecommender(CSR([], [], [])).recommend(), [])


if __name__ == '__main__':
    unittest.main()
