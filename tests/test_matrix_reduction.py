import unittest
from pathlib import Path

from src.matrix_reduction import average_nonzero_rating, evaluate_variant, reduce_preference_matrix
from src.matrix_storage import load_preferences_csv

ROOT = Path(__file__).resolve().parents[1]


class MatrixReductionTests(unittest.TestCase):
    def test_average_and_threshold_boundary(self):
        self.assertEqual(average_nonzero_rating([0, 2, 4, 0]), 3)
        self.assertEqual(average_nonzero_rating([]), 0)
        tracks, users, result, means, zero, low, removed = reduce_preference_matrix(
            [10, 11, 12], [20, 21, 22], [[0, 0, 0], [2, 4, 0], [1, 0, 0]], 3)
        self.assertEqual((tracks, users, result), ([11], [20, 21], [[2, 4]]))
        self.assertEqual(means, {10: 0, 11: 3, 12: 1})
        self.assertEqual((zero, low, removed), ([10], [12], [22]))

    def test_second_activity_check_and_no_mutation(self):
        source = [[1, 0, 0], [0, 4, 0], [0, 0, 0]]
        original = [row[:] for row in source]
        tracks, users, result, _, zero, low, removed = reduce_preference_matrix([7, 8, 9], [4, 5, 6], source, 2)
        self.assertEqual((tracks, users, result), ([8], [5], [[4]]))
        self.assertEqual((zero, low, removed), ([9], [7], [4, 6]))
        self.assertEqual(source, original)

    def test_empty_matrices_and_no_pairs(self):
        for tracks, users, matrix in [([], [], []), ([], [2, 3], []), ([1], [2, 3], [[0, 0]]), ([1, 2], [], [[], []])]:
            result = reduce_preference_matrix(tracks, users, matrix)
            self.assertEqual(result[:3], ([], [], []))
            metrics = evaluate_variant(result[2], result[0], result[1], 0)
            self.assertIsNone(metrics['density'])
            self.assertIsNone(metrics['sparsity'])
            self.assertIsNone(metrics['retained_fraction'])
            self.assertIsNone(metrics['zero_overlap_fraction'])
        metrics = evaluate_variant([[0, 0]], [1], [2, 3], 0)
        self.assertEqual(metrics['zero_overlap_fraction'], 1.0)
        self.assertIsNone(metrics['retained_fraction'])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError): reduce_preference_matrix([1], [2, 3], [[1]])
        with self.assertRaises(ValueError): reduce_preference_matrix([1, 1], [2], [[1], [2]])
        with self.assertRaises(ValueError): reduce_preference_matrix([1], [2], [[1]], float('nan'))

    def test_real_matrices_and_ids(self):
        paths = ['data/processed/preferences.csv', 'data/processed/catalog_2000/preferences.csv']
        for path in paths:
            matrix, tracks, users = load_preferences_csv(ROOT / path)
            results = [reduce_preference_matrix(tracks, users, matrix, p) for p in (None, 2, 3, 4)]
            counts = [sum(v != 0 for row in result[2] for v in row) for result in results]
            self.assertEqual(counts, sorted(counts, reverse=True))
            for new_tracks, new_users, reduced, _, _, _, _ in results:
                self.assertEqual(new_tracks, [x for x in tracks if x in set(new_tracks)])
                self.assertEqual(new_users, [x for x in users if x in set(new_users)])
                self.assertTrue(all(any(v != 0 for v in row) for row in reduced))
                self.assertTrue(all(any(row[j] != 0 for row in reduced) for j in range(len(new_users))))
                for i in [0, len(new_tracks)-1]:
                    if new_tracks:
                        old_i = tracks.index(new_tracks[i])
                        self.assertEqual(reduced[i], [matrix[old_i][users.index(user)] for user in new_users])


if __name__ == '__main__':
    unittest.main()
