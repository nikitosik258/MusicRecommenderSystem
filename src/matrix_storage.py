"""Учебные форматы матриц: строки — композиции, столбцы — пользователи.

Преобразования COO, CSR и ELLPACK адаптированы из labs/3.py:
те же обходы по строкам и те же массивы; скрипт labs/3.py не импортируется.
Все значения предпочтений и индексы хранятся как обычные Python int.
"""

from __future__ import annotations

import csv
import sys


def load_preferences_csv(path):
    """Загрузить CSV этапа 3, сохранив числовые идентификаторы и их порядок."""
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if not header or header[0] != 'track_index':
            raise ValueError('Ожидается заголовок track_index')
        user_ids = [int(value) for value in header[1:]]
        track_ids, matrix = [], []
        for row in reader:
            if len(row) != len(header):
                raise ValueError('Матрица должна быть прямоугольной')
            track_ids.append(int(row[0]))
            matrix.append([int(value) for value in row[1:]])
    return matrix, track_ids, user_ids


def to_coordinate_format(matrix):
    """Адаптация to_coordinate_format из лабораторной 3."""
    values, rows, columns = [], [], []
    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] != 0:
                values.append(matrix[i][j])
                rows.append(i)
                columns.append(j)
    return values, rows, columns


def to_csr_format(matrix):
    """Адаптация to_csr_format из лабораторной 3."""
    values, columns, row_index = [], [], [0]
    for row in matrix:
        for j in range(len(row)):
            if row[j] != 0:
                values.append(row[j])
                columns.append(j)
        row_index.append(len(values))
    return values, columns, row_index


def to_ellpack(matrix):
    """Адаптация to_ellpack из лабораторной 3: дополнение значением/индексом 0."""
    max_nonzero = 0
    for row in matrix:
        count = 0
        for value in row:
            if value != 0:
                count += 1
        if count > max_nonzero:
            max_nonzero = count
    values_matrix, columns_matrix = [], []
    for row in matrix:
        values_row, columns_row = [], []
        for j in range(len(row)):
            if row[j] != 0:
                values_row.append(row[j])
                columns_row.append(j)
        while len(values_row) < max_nonzero:
            values_row.append(0)
            columns_row.append(0)
        values_matrix.append(values_row)
        columns_matrix.append(columns_row)
    return values_matrix, columns_matrix


class MatrixStorage:
    def __init__(self, matrix, track_ids, user_ids):
        self.track_ids = tuple(track_ids)
        self.user_ids = tuple(user_ids)
        self.shape = (len(self.track_ids), len(self.user_ids))
        if len(set(self.track_ids)) != len(self.track_ids) or len(set(self.user_ids)) != len(self.user_ids):
            raise ValueError('Идентификаторы должны быть уникальными')
        if len(matrix) != self.shape[0] or any(len(row) != self.shape[1] for row in matrix):
            raise ValueError('Размеры матрицы и идентификаторов не совпадают')
        if any(type(value) is not int for row in matrix for value in row):
            raise TypeError('Значения матрицы должны быть Python int')
        self._build(matrix)

    def _row_check(self, row):
        if not isinstance(row, int) or not 0 <= row < self.shape[0]:
            raise IndexError('Индекс строки вне диапазона')

    def _column_check(self, col):
        if not isinstance(col, int) or not 0 <= col < self.shape[1]:
            raise IndexError('Индекс столбца вне диапазона')

    def get(self, row, col):
        self._row_check(row); self._column_check(col)
        for index, value in self.nonzero_row(row):
            if index == col:
                return value
        return 0

    def row(self, row):
        self._row_check(row)
        result = [0] * self.shape[1]
        for index, value in self.nonzero_row(row):
            result[index] = value
        return result

    def column(self, col):
        self._column_check(col)
        result = [0] * self.shape[0]
        for index, value in self.nonzero_column(col):
            result[index] = value
        return result

    def to_dense(self):
        return [self.row(row) for row in range(self.shape[0])]

    def theoretical_bytes(self):
        """Условная модель: 8 байт на каждый числовой слот, ID и размерность."""
        return 8 * (self.stored_slots() + len(self.track_ids) + len(self.user_ids) + 2)

    def python_bytes(self):
        """Глубокий размер объекта: sys.getsizeof с учётом совместно используемых объектов один раз."""
        seen = set()
        def deep(obj):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            size = sys.getsizeof(obj)
            if isinstance(obj, dict):
                size += sum(deep(k) + deep(v) for k, v in obj.items())
            elif isinstance(obj, (tuple, list)):
                size += sum(deep(item) for item in obj)
            elif hasattr(obj, '__dict__'):
                size += deep(vars(obj))
            return size
        return deep(self)


class Dense(MatrixStorage):
    def _build(self, matrix):
        self.values = [row.copy() for row in matrix]

    def get(self, row, col):
        self._row_check(row); self._column_check(col)
        return self.values[row][col]

    def row(self, row):
        self._row_check(row)
        return self.values[row].copy()

    def column(self, col):
        self._column_check(col)
        return [row[col] for row in self.values]

    def nonzero_row(self, row):
        self._row_check(row)
        return [(j, value) for j, value in enumerate(self.values[row]) if value != 0]

    def nonzero_column(self, col):
        self._column_check(col)
        return [(i, row[col]) for i, row in enumerate(self.values) if row[col] != 0]

    def stored_slots(self):
        return self.shape[0] * self.shape[1]


class COO(MatrixStorage):
    def _build(self, matrix):
        self.values, self.rows, self.columns = to_coordinate_format(matrix)

    def nonzero_row(self, row):
        self._row_check(row)
        return [(self.columns[i], value) for i, value in enumerate(self.values) if self.rows[i] == row]

    def nonzero_column(self, col):
        self._column_check(col)
        return [(self.rows[i], value) for i, value in enumerate(self.values) if self.columns[i] == col]

    def stored_slots(self):
        return len(self.values) + len(self.rows) + len(self.columns)


class CSR(MatrixStorage):
    def _build(self, matrix):
        self.values, self.columns, self.row_index = to_csr_format(matrix)

    def nonzero_row(self, row):
        self._row_check(row)
        return [(self.columns[i], self.values[i]) for i in range(self.row_index[row], self.row_index[row+1])]

    def nonzero_column(self, col):
        self._column_check(col)
        result = []
        for row in range(self.shape[0]):
            for i in range(self.row_index[row], self.row_index[row+1]):
                if self.columns[i] == col:
                    result.append((row, self.values[i]))
        return result

    def stored_slots(self):
        return len(self.values) + len(self.columns) + len(self.row_index)


class ELLPACK(MatrixStorage):
    def _build(self, matrix):
        self.values, self.columns = to_ellpack(matrix)

    def nonzero_row(self, row):
        self._row_check(row)
        return [(col, value) for col, value in zip(self.columns[row], self.values[row]) if value != 0]

    def nonzero_column(self, col):
        self._column_check(col)
        result = []
        for i in range(self.shape[0]):
            for j, value in enumerate(self.values[i]):
                if value != 0 and self.columns[i][j] == col:
                    result.append((i, value))
        return result

    def stored_slots(self):
        return sum(map(len, self.values)) + sum(map(len, self.columns))
