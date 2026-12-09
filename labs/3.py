import csv
from pathlib import Path


# Порог для "низкорейтингового" товара.
MIN_RATING = 4.0


# Загрузка матрицы предпочтений из CSV
def load_matrix(file_path):
    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)

        header = next(reader)
        users = header[1:]

        products = []
        matrix = []

        for row in reader:
            if not row:
                continue

            products.append(row[0])
            matrix.append([float(value) for value in row[1:]])

    return products, users, matrix


# Красивый вывод матрицы
def print_matrix(title, row_names, column_names, matrix):
    width = 10

    print("\n" + title)
    print("-" * (width * (len(column_names) + 1)))

    print(f"{'':<{width}}", end="")
    for column in column_names:
        print(f"{column:>{width}}", end="")
    print()

    for i in range(len(matrix)):
        print(f"{row_names[i]:<{width}}", end="")

        for value in matrix[i]:
            if float(value).is_integer():
                text = str(int(value))
            else:
                text = f"{value:.2f}"

            print(f"{text:>{width}}", end="")

        print()


# ============================================================
# 1. КООРДИНАТНЫЙ ФОРМАТ
#
# Храним только ненулевые элементы:
# Value - значение
# Row   - номер строки
# Col   - номер столбца
# ============================================================
def to_coordinate_format(matrix):
    values = []
    rows = []
    columns = []

    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] != 0:
                values.append(matrix[i][j])
                rows.append(i)
                columns.append(j)

    return values, rows, columns


def print_coordinate_format(values, rows, columns):
    print("\n1. КООРДИНАТНЫЙ ФОРМАТ")
    print("----------------------------------------")
    print("Value:", format_number_list(values))
    print("Row:  ", rows)
    print("Col:  ", columns)


# ============================================================
# 2. СТРОЧНО-ИНДЕКСНЫЙ ФОРМАТ
#
# Value    - все ненулевые значения построчно
# Col      - столбец каждого ненулевого значения
# RowIndex - индекс начала каждой строки в Value
# ============================================================
def to_csr_format(matrix):
    values = []
    columns = []
    row_index = [0]

    for row in matrix:
        for j in range(len(row)):
            if row[j] != 0:
                values.append(row[j])
                columns.append(j)

        row_index.append(len(values))

    return values, columns, row_index


def print_csr_format(values, columns, row_index):
    print("\n2. СТРОЧНО-ИНДЕКСНЫЙ ФОРМАТ")
    print("----------------------------------------")
    print("Value:   ", format_number_list(values))
    print("Col:     ", columns)
    print("RowIndex:", row_index)


# ============================================================
# 3. ELLPACK
#
# Для каждой строки:
# - берём только ненулевые значения;
# - отдельно запоминаем номера их столбцов;
# - все строки дополняем нулями до одинаковой длины.
#
# Длина строки ELLPACK равна максимальному числу
# ненулевых элементов среди всех строк исходной матрицы.
# ============================================================
def to_ellpack(matrix):
    max_nonzero = 0

    for row in matrix:
        count = 0

        for value in row:
            if value != 0:
                count += 1

        if count > max_nonzero:
            max_nonzero = count

    values_matrix = []
    columns_matrix = []

    # Теперь строим две матрицы ELLPACK.
    for row in matrix:
        values_row = []
        columns_row = []

        for j in range(len(row)):
            if row[j] != 0:
                values_row.append(row[j])
                columns_row.append(j)

        # Дополняем строки нулями до max_nonzero.
        while len(values_row) < max_nonzero:
            values_row.append(0)
            columns_row.append(0)

        values_matrix.append(values_row)
        columns_matrix.append(columns_row)

    return values_matrix, columns_matrix


def print_ellpack(products, values_matrix, columns_matrix):
    print("\n3. ФОРМАТ ELLPACK")
    print("----------------------------------------")

    print("\nValues:")
    for i in range(len(values_matrix)):
        print(
            f"{products[i]:<6}",
            format_number_list(values_matrix[i])
        )

    print("\nColumns:")
    for i in range(len(columns_matrix)):
        print(
            f"{products[i]:<6}",
            columns_matrix[i]
        )


# ============================================================
# 4. СОКРАЩЕНИЕ МАТРИЦЫ ПРЕДПОЧТЕНИЙ
#
# Исключаем:
# 1) товары с нулевым рейтингом;
# 2) товары со средним рейтингом < MIN_RATING;
# 3) неактивных пользователей, у которых все оценки = 0.
# ============================================================
def average_nonzero_rating(row):
    total = 0.0
    count = 0

    for value in row:
        if value != 0:
            total += value
            count += 1

    if count == 0:
        return 0.0

    return total / count


def reduce_preference_matrix(products, users, matrix, min_rating):
    # --------------------------------------------------------
    # Определяем активных пользователей.
    # Пользователь активен, если в его столбце есть
    # хотя бы одна ненулевая оценка.
    # --------------------------------------------------------
    active_user_indexes = []
    removed_users = []

    for j in range(len(users)):
        active = False

        for i in range(len(matrix)):
            if matrix[i][j] != 0:
                active = True
                break

        if active:
            active_user_indexes.append(j)
        else:
            removed_users.append(users[j])

    # Анализируем товары.
    new_products = []
    new_matrix = []

    removed_zero_rating = []
    removed_low_rating = []
    averages = {}

    for i in range(len(products)):
        avg = average_nonzero_rating(matrix[i])
        averages[products[i]] = avg

        # Полностью нулевая строка.
        has_rating = False
        for value in matrix[i]:
            if value != 0:
                has_rating = True
                break

        if not has_rating:
            removed_zero_rating.append(products[i])
            continue

        # Товар имеет оценки, но средний рейтинг ниже порога.
        if avg < min_rating:
            removed_low_rating.append(products[i])
            continue

        # Оставляем только столбцы активных пользователей.
        new_row = []

        for j in active_user_indexes:
            new_row.append(matrix[i][j])

        new_products.append(products[i])
        new_matrix.append(new_row)

    new_users = []

    for j in active_user_indexes:
        new_users.append(users[j])

    return (
        new_products,
        new_users,
        new_matrix,
        averages,
        removed_zero_rating,
        removed_low_rating,
        removed_users
    )


def print_reduction_info(
    products,
    averages,
    removed_zero_rating,
    removed_low_rating,
    removed_users,
    min_rating
):
    print("\n4. СОКРАЩЕНИЕ МАТРИЦЫ ПРЕДПОЧТЕНИЙ")
    print("----------------------------------------")

    print("\nСредний рейтинг товаров")

    for product in products:
        print(f"{product}: {averages[product]:.2f}")

    print("\nИсключены товары с нулевым рейтингом:")
    if removed_zero_rating:
        print(", ".join(removed_zero_rating))
    else:
        print("Нет")

    print(f"\nИсключены товары со средним рейтингом < {min_rating}:")
    if removed_low_rating:
        print(", ".join(removed_low_rating))
    else:
        print("Нет")

    print("\nИсключены неактивные пользователи:")
    if removed_users:
        print(", ".join(removed_users))
    else:
        print("Нет")


# Вспомогательная функция для вывода чисел без лишнего 0
def format_number_list(values):
    result = []

    for value in values:
        if float(value).is_integer():
            result.append(int(value))
        else:
            result.append(round(value, 2))

    return result


# ОСНОВНАЯ ЧАСТЬ ПРОГРАММЫ

default_file = Path(__file__).resolve().parent / "data.csv"

file_name = input(
    "Введите путь к файлу с матрицей предпочтений "
    "(Enter = data.csv из корня проекта): "
).strip()

if file_name:
    file_path = Path(file_name)
else:
    file_path = default_file


# Загружаем исходную матрицу.
products, users, matrix = load_matrix(file_path)

print_matrix(
    "ИСХОДНАЯ МАТРИЦА ПРЕДПОЧТЕНИЙ",
    products,
    users,
    matrix
)


# ------------------------------------------------------------
# 1. Координатный формат
# ------------------------------------------------------------
coo_values, coo_rows, coo_columns = to_coordinate_format(matrix)

print_coordinate_format(
    coo_values,
    coo_rows,
    coo_columns
)


# ------------------------------------------------------------
# 2. Строчно-индексный формат CSR / CRS
# ------------------------------------------------------------
csr_values, csr_columns, csr_row_index = to_csr_format(matrix)

print_csr_format(
    csr_values,
    csr_columns,
    csr_row_index
)


# ------------------------------------------------------------
# 3. ELLPACK для ИСХОДНОЙ разреженной матрицы
# ------------------------------------------------------------
ellpack_values, ellpack_columns = to_ellpack(matrix)

print_ellpack(
    products,
    ellpack_values,
    ellpack_columns
)


# ------------------------------------------------------------
# 4. Исключение нулевых/низкорейтинговых товаров
#    и неактивных пользователей
# ------------------------------------------------------------
(
    reduced_products,
    reduced_users,
    reduced_matrix,
    averages,
    removed_zero_rating,
    removed_low_rating,
    removed_users
) = reduce_preference_matrix(
    products,
    users,
    matrix,
    MIN_RATING
)

print_reduction_info(
    products,
    averages,
    removed_zero_rating,
    removed_low_rating,
    removed_users,
    MIN_RATING
)

print_matrix(
    "СОКРАЩЕННАЯ МАТРИЦА ПРЕДПОЧТЕНИЙ",
    reduced_products,
    reduced_users,
    reduced_matrix
)
