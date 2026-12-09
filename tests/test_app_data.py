import unittest

from src.app_data import baseline_ratings, effective_ratings, recommend_for_session
from src.matrix_storage import CSR
from src.recommenders import PopularityRecommender, UserBasedRecommender, ItemBasedRecommender


class SessionRatingsTests(unittest.TestCase):
    def setUp(self):
        self.matrix = CSR([[5,5],[4,4],[3,3],[0,5]], [10,11,12,13], [1,2])

    def test_explicit_and_hidden_origins(self):
        baseline = baseline_ratings(self.matrix, 1)
        self.assertEqual(baseline, {10:5,11:4,12:3})
        rated = effective_ratings(baseline, {10:2,11:None,13:4})
        self.assertEqual(rated[10], {'value':2, 'origin':'Явная оценка'})
        self.assertNotIn(11, rated)
        self.assertEqual(rated[12]['origin'], 'Расчётное')
        self.assertEqual(baseline, {10:5,11:4,12:3})
        self.assertEqual(effective_ratings({}, {13:None}), {})

    def test_removal_updates_all_models_without_mutating_train(self):
        for cls in (PopularityRecommender, UserBasedRecommender, ItemBasedRecommender):
            with self.subTest(model=cls.__name__):
                model = cls(self.matrix)
                before = recommend_for_session(model, 1, {}, 10)
                self.assertNotIn(10, [x.track_index for x in before])
                after = recommend_for_session(model, 1, {10:None}, 10)
                self.assertIn(10, [x.track_index for x in after])
                again = recommend_for_session(model, 1, {10:2}, 10)
                self.assertNotIn(10, [x.track_index for x in again])
                self.assertEqual(baseline_ratings(self.matrix, 1)[10], 5)

    def test_new_user_ratings_and_deletion(self):
        model = ItemBasedRecommender(self.matrix, min_similarity=0)
        self.assertNotIn(10, [x.track_index for x in recommend_for_session(model, None, {10:5}, 10)])
        self.assertIn(10, [x.track_index for x in recommend_for_session(model, None, {10:None}, 10)])


if __name__ == '__main__': unittest.main()
