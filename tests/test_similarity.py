import math
import unittest

from src.matrix_storage import CSR, Dense
from src.similarity import ColumnIndex, SimilarityMatrix, build_similarity_matrix, cosine_similarity


class SimilarityTests(unittest.TestCase):
    def test_manual_cosine_and_dimensions(self):
        self.assertAlmostEqual(cosine_similarity([3, 4], [3, 4]), 1.0)
        self.assertEqual(cosine_similarity([1, 0], [0, 4]), 0.0)
        self.assertEqual(cosine_similarity([0, 0], [1, 4]), 0.0)
        self.assertEqual(cosine_similarity([], []), 0.0)
        self.assertAlmostEqual(cosine_similarity([1, 2], [2, 0]), 1 / math.sqrt(5))
        with self.assertRaises(ValueError): cosine_similarity([1], [1, 2])

    def test_matrix_modes_axes_zero_diagonal_and_ids(self):
        matrix = [[1, 1, 0], [0, 0, 0], [2, 2, 0], [0, 0, 4]]
        tracks, users = [101, 202, 303, 404], [5, 6, 9]
        dense, csr = Dense(matrix, tracks, users), CSR(matrix, tracks, users)
        index = ColumnIndex(csr)
        for axis, ids in [('items', tracks), ('users', users)]:
            reference = build_similarity_matrix(dense, axis, 'full')
            self.assertEqual(reference.ids, tuple(ids))
            for mode in ('full', 'upper'):
                for source, idx in ((dense, None), (csr, None), (csr, index)):
                    result = build_similarity_matrix(source, axis, mode, idx)
                    self.assertEqual(result.ids, tuple(ids))
                    for i in range(len(ids)):
                        self.assertEqual(result.get(i, i), 0.0)
                        for j in range(len(ids)):
                            self.assertAlmostEqual(result.get(i, j), reference.get(i, j), places=12)
                            self.assertEqual(result.get(i, j), result.get(j, i))
            if axis == 'items':
                self.assertAlmostEqual(reference.get(0, 2), 1.0)
                self.assertEqual(reference.get(0, 3), 0.0)
                self.assertEqual(reference.get(1, 0), 0.0)
            else:
                self.assertAlmostEqual(reference.get(0, 1), 1.0)
                self.assertEqual(reference.get(0, 2), 0.0)

    def test_storage_and_index_validation(self):
        for size in (0, 1, 5):
            full = SimilarityMatrix(range(size), 'full')
            upper = SimilarityMatrix(range(size), 'upper')
            self.assertEqual(len(full.values), size*size)
            self.assertEqual(len(upper.values), size*(size+1)//2)
            if size:
                upper.set_pair(0, 0, 0.5)
                upper.set_pair(0, size-1, 0.75)
                converted = upper.as_storage('full').as_storage('upper')
                for i in range(size):
                    for j in range(size): self.assertEqual(upper.get(i, j), converted.get(i, j))
            with self.assertRaises(IndexError): full.get(-1, 0)
        csr = CSR([[1]], [1], [1])
        with self.assertRaises(ValueError): build_similarity_matrix(csr, 'wrong')
        with self.assertRaises(ValueError): build_similarity_matrix(CSR([[1]], [1], [1]), 'users', column_index=ColumnIndex(csr))


if __name__ == '__main__':
    unittest.main()
