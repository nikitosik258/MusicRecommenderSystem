"""Ручной косинус и симметричные матрицы подобия из лабораторных 4 и 5.

Как в лабораторных, диагональ матриц принудительно равна 0; отдельная функция
cosine_similarity следует формуле и возвращает 1 для ненулевого вектора самого с собой.
"""
from array import array
from math import sqrt
import sys

from src.matrix_storage import CSR, Dense


def cosine_similarity(vector_a, vector_b):
    """Общая ручная реализация из labs/4.py и labs/5.py с проверкой размеров."""
    if len(vector_a) != len(vector_b):
        raise ValueError('Размерности векторов не совпадают')
    scalar_product = sum_squares_a = sum_squares_b = 0.0
    for i in range(len(vector_a)):
        scalar_product += vector_a[i] * vector_b[i]
        sum_squares_a += vector_a[i] ** 2
        sum_squares_b += vector_b[i] ** 2
    norm_a, norm_b = sqrt(sum_squares_a), sqrt(sum_squares_b)
    return scalar_product / (norm_a * norm_b) if norm_a and norm_b else 0.0


def sparse_cosine(vector_a, vector_b, norm_a=None, norm_b=None):
    """Тот же ручной косинус по словарям {индекс: ненулевое значение}."""
    if norm_a is None:
        norm_a = sqrt(sum(value * value for value in vector_a.values()))
    if norm_b is None:
        norm_b = sqrt(sum(value * value for value in vector_b.values()))
    if not norm_a or not norm_b:
        return 0.0
    left, right = (vector_a, vector_b) if len(vector_a) <= len(vector_b) else (vector_b, vector_a)
    dot = sum(value * right.get(key, 0) for key, value in left.items())
    return dot / (norm_a * norm_b)


class ColumnIndex:
    """Индекс столбцов CSR: пары (номер строки, позиция в массиве values)."""
    def __init__(self, csr):
        if not isinstance(csr, CSR):
            raise TypeError('Индекс строится только для CSR')
        self.csr = csr
        self.entries = [[] for _ in range(csr.shape[1])]
        for row in range(csr.shape[0]):
            for position in range(csr.row_index[row], csr.row_index[row + 1]):
                self.entries[csr.columns[position]].append((row, position))

    def nonzero_column(self, column):
        self.csr._column_check(column)
        return [(row, self.csr.values[position]) for row, position in self.entries[column]]


class SimilarityMatrix:
    """float64 в полном квадрате или верхнем треугольнике, включая диагональ."""
    def __init__(self, ids, storage='upper'):
        self.ids = tuple(ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError('Идентификаторы должны быть уникальны')
        if storage not in ('full', 'upper'):
            raise ValueError('Неизвестный формат хранения')
        self.storage = storage
        n = len(self.ids)
        self.shape = (n, n)
        self.values = array('d', [0.0]) * (n*n if storage == 'full' else n*(n+1)//2)

    def _index(self, i, j):
        n = self.shape[0]
        if not isinstance(i, int) or not isinstance(j, int) or not (0 <= i < n and 0 <= j < n):
            raise IndexError('Индекс вне диапазона')
        if self.storage == 'full':
            return i*n+j
        if i > j:
            i, j = j, i
        return i*n - i*(i-1)//2 + j-i

    def get(self, i, j):
        return self.values[self._index(i, j)]

    def set_pair(self, i, j, value):
        self.values[self._index(i, j)] = value
        if self.storage == 'full' and i != j:
            self.values[self._index(j, i)] = value

    def as_storage(self, storage):
        result = SimilarityMatrix(self.ids, storage)
        for i in range(self.shape[0]):
            result.set_pair(i, i, self.get(i, i))
            for j in range(i+1, self.shape[0]):
                result.set_pair(i, j, self.get(i, j))
        return result


def deep_bytes(*objects):
    """Глубокая память объединения объектов; разделяемые ссылки считаются один раз."""
    seen = set()
    def deep(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        size = sys.getsizeof(obj)
        if isinstance(obj, dict):
            size += sum(deep(k) + deep(v) for k, v in obj.items())
        elif isinstance(obj, (tuple, list)):
            size += sum(deep(x) for x in obj)
        elif hasattr(obj, '__dict__'):
            size += deep(vars(obj))
        return size
    return sum(deep(obj) for obj in objects)


def build_similarity_matrix(matrix, axis, storage='upper', column_index=None):
    """Общая адаптация построения матриц из labs/4.py и labs/5.py.

    axis='users' — столбцы, axis='items' — строки. Нормы вычисляются один раз;
    CSR использует ненулевые элементы, без восстановления плотной матрицы.
    """
    if not isinstance(matrix, (Dense, CSR)):
        raise TypeError('Поддерживаются Dense и CSR')
    if axis not in ('users', 'items'):
        raise ValueError('axis должен быть users или items')
    if column_index is not None and (not isinstance(column_index, ColumnIndex) or column_index.csr is not matrix):
        raise ValueError('Индекс не принадлежит данной CSR-матрице')
    ids = matrix.user_ids if axis == 'users' else matrix.track_ids
    result = SimilarityMatrix(ids, storage)
    sparse = isinstance(matrix, CSR)
    if sparse:
        if axis == 'users':
            getter = column_index.nonzero_column if column_index is not None else matrix.nonzero_column
        else:
            getter = matrix.nonzero_row
        vectors = [dict(getter(i)) for i in range(len(ids))]
        norms = [sqrt(sum(value*value for value in v.values())) for v in vectors]
    else:
        getter = matrix.column if axis == 'users' else matrix.row
        vectors = [getter(i) for i in range(len(ids))]
        norms = [sqrt(sum(value*value for value in v)) for v in vectors]
    for i in range(len(ids)):
        a = vectors[i]
        if norms[i] == 0:
            continue
        for j in range(i+1, len(ids)):
            if norms[j] == 0:
                continue
            b = vectors[j]
            if sparse:
                value = sparse_cosine(a, b, norms[i], norms[j])
            else:
                dot = 0.0
                for k in range(len(a)):
                    dot += a[k] * b[k]
                value = dot / (norms[i]*norms[j])
            result.set_pair(i, j, value)
    return result
