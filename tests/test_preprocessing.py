import unittest

import pandas as pd

from src.preprocessing import (
    PreprocessingConfig, make_catalog, make_interactions, make_preferences,
    preference_from_count, split_events, verify_matrix,
)


class PreprocessingTests(unittest.TestCase):
    def test_scale_boundaries(self):
        cases = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 7: 3, 8: 4, 15: 4, 16: 5, 100: 5}
        for count, expected in cases.items():
            self.assertEqual(preference_from_count(count), expected)
        for value in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                preference_from_count(value)

    def test_split_keeps_ties_and_all_rows(self):
        times = pd.to_datetime(['2020-01-01']*2 + ['2020-01-02']*2 + ['2020-01-03']*2 + ['2020-01-04']*2)
        data = pd.DataFrame({'timestamp': times, 'user_index': [1]*8, 'track_index': list(range(8)), 'track_name': ['x']*8, 'artist_name': ['a']*8})
        config = PreprocessingConfig(train_fraction=.4, validation_end_fraction=.7)
        train, valid, test = split_events(data, config)
        self.assertEqual([len(train), len(valid), len(test)], [4, 2, 2])
        self.assertLess(train.timestamp.max(), valid.timestamp.min())
        self.assertLess(valid.timestamp.max(), test.timestamp.min())
        self.assertEqual(set(pd.concat([train, valid, test]).track_index), set(range(8)))

    def test_catalog_ties_names_and_zero_user(self):
        data = pd.DataFrame([
            (1, 4, 'Artist', 'Z', '2020-01-01'), (2, 4, 'Artist', 'A', '2020-01-02'),
            (1, 3, 'Artist', 'Q', '2020-01-03'), (2, 3, 'Artist', 'Q', '2020-01-04'),
            (3, 8, 'Other', 'Q', '2020-01-05')],
            columns=['user_index', 'track_index', 'artist_name', 'track_name', 'timestamp'])
        tracks = make_catalog(data, 2)
        self.assertEqual(tracks.track_index.tolist(), [3, 4])
        self.assertEqual(tracks.loc[tracks.track_index == 4, 'track_name'].iloc[0], 'A')
        users = pd.DataFrame({'user_index': [1, 2, 3]})
        interactions = make_interactions(data, tracks)
        matrix = make_preferences(interactions, tracks, users)
        verify_matrix(interactions, tracks, users, matrix)
        self.assertEqual(matrix[3].sum(), 0)
        self.assertEqual(matrix.shape, (2, 3))


if __name__ == '__main__':
    unittest.main()
