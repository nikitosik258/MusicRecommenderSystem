import unittest
from pathlib import Path

from src.matrix_storage import COO, CSR, Dense, ELLPACK, load_preferences_csv

FORMATS = (Dense, COO, CSR, ELLPACK)
ROOT = Path(__file__).resolve().parents[1]


class MatrixStorageTests(unittest.TestCase):
    def setUp(self):
        # Учебная матрица в ориентации labs/3.py, включая пустую строку и столбец.
        self.matrix = [[5, 0, 3, 0], [0, 0, 0, 0], [2, 4, 0, 0]]
        self.tracks = [23, 11, 42]
        self.users = [7, 9, 15, 21]

    def test_formats_and_operations(self):
        for cls in FORMATS:
            with self.subTest(format=cls.__name__):
                m = cls(self.matrix, self.tracks, self.users)
                self.assertEqual(m.shape, (3, 4))
                self.assertEqual(m.track_ids, tuple(self.tracks))
                self.assertEqual(m.user_ids, tuple(self.users))
                self.assertEqual(m.to_dense(), self.matrix)
                for i, row in enumerate(self.matrix):
                    self.assertEqual(m.row(i), row)
                    self.assertEqual(m.nonzero_row(i), [(j, v) for j, v in enumerate(row) if v])
                    for j, val in enumerate(row):
                        self.assertEqual(m.get(i, j), val)
                for j in range(4):
                    column = [row[j] for row in self.matrix]
                    self.assertEqual(m.column(j), column)
                    self.assertEqual(m.nonzero_column(j), [(i, v) for i, v in enumerate(column) if v])
                with self.assertRaises(IndexError): m.get(-1, 0)
                with self.assertRaises(IndexError): m.column(4)

    def test_csr_and_ellpack_layouts(self):
        csr = CSR(self.matrix, self.tracks, self.users)
        self.assertEqual(csr.values, [5, 3, 2, 4])
        self.assertEqual(csr.columns, [0, 2, 0, 1])
        self.assertEqual(csr.row_index, [0, 2, 2, 4])
        ell = ELLPACK([[0, 0, 0], [5, 0, 0], [2, 3, 0]], [1, 2, 3], [4, 5, 6])
        self.assertEqual(ell.values, [[0, 0], [5, 0], [2, 3]])
        self.assertEqual(ell.columns, [[0, 0], [0, 0], [0, 1]])
        self.assertEqual(ell.nonzero_row(1), [(0, 5)])
        self.assertEqual(ell.nonzero_column(0), [(1, 5), (2, 2)])

    def test_empty_shapes_and_validation(self):
        for cls in FORMATS:
            for matrix, tracks, users, expected in [([], [], [1, 2], (0, 2)), ([[], []], [1, 2], [], (2, 0)), ([[0, 0]], [1], [1, 2], (1, 2))]:
                m = cls(matrix, tracks, users)
                self.assertEqual(m.shape, expected)
                self.assertEqual(m.to_dense(), matrix)
            with self.assertRaises(ValueError): cls([[1]], [1, 2], [1])
            with self.assertRaises(ValueError): cls([[1, 2]], [1], [3, 3])

    def test_real_matrices(self):
        for path in (ROOT / 'data/processed/preferences.csv', ROOT / 'data/processed/catalog_2000/preferences.csv'):
            self.assertTrue(path.exists(), f'Нет данных этапа 3: {path}')
            matrix, tracks, users = load_preferences_csv(path)
            for cls in FORMATS:
                with self.subTest(path=path.name, count=len(tracks), format=cls.__name__):
                    m = cls(matrix, tracks, users)
                    self.assertEqual(m.to_dense(), matrix)
                    for i in [0, len(matrix)//2, len(matrix)-1]:
                        self.assertEqual(m.row(i), matrix[i])
                        self.assertEqual(m.nonzero_row(i), [(j, x) for j, x in enumerate(matrix[i]) if x])
                    for j in [0, len(users)//2, len(users)-1]:
                        col = [row[j] for row in matrix]
                        self.assertEqual(m.column(j), col)
                        self.assertEqual(m.nonzero_column(j), [(i, x) for i, x in enumerate(col) if x])
                        self.assertEqual(m.get(len(matrix)//2, j), matrix[len(matrix)//2][j])


if __name__ == '__main__':
    unittest.main()
