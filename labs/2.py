import csv
import math
from pathlib import Path


# Косинусное подобие двух векторов
def cosine_similarity(vector_a, vector_b):
    scalar_product = 0.0
    sum_squares_a = 0.0
    sum_squares_b = 0.0

    for i in range(len(vector_a)):
        scalar_product += vector_a[i] * vector_b[i]
        sum_squares_a += vector_a[i] ** 2
        sum_squares_b += vector_b[i] ** 2

    norm_a = math.sqrt(sum_squares_a)
    norm_b = math.sqrt(sum_squares_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return scalar_product / (norm_a * norm_b)


# Загрузка матрицы предпочтений из CSV
def load_preferences(file_path):
    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)

        header = next(reader)
        users = header[1:]

        products = []
        ratings = []

        for row in reader:
            if not row:
                continue

            products.append(row[0])
            ratings.append([float(value) for value in row[1:]])

    return products, users, ratings


# Вывод исходной матрицы предпочтений
def print_preferences(products, users, ratings):
    width = 10

    print("\nМАТРИЦА ПРЕДПОЧТЕНИЙ")
    print("-" * (width * (len(users) + 1)))

    print(f"{'':<{width}}", end="")
    for user in users:
        print(f"{user:>{width}}", end="")
    print()

    for i in range(len(products)):
        print(f"{products[i]:<{width}}", end="")

        for value in ratings[i]:
            if value.is_integer():
                text = str(int(value))
            else:
                text = str(value)

            print(f"{text:>{width}}", end="")
        print()


# Преобразование столбцов пользователей в векторы
def make_user_vectors(users, ratings):
    user_vectors = []

    for user_column in range(len(users)):
        vector = []

        for product_row in range(len(ratings)):
            vector.append(ratings[product_row][user_column])

        user_vectors.append(vector)

    return user_vectors


# Исходная матрица косинусного подобия
def build_similarity_matrix(user_vectors):
    n = len(user_vectors)
    matrix = []

    for i in range(n):
        row = []

        for j in range(n):
            if i == j:
                row.append(0.0)
            else:
                similarity = cosine_similarity(
                    user_vectors[i],
                    user_vectors[j]
                )
                row.append(similarity)

        matrix.append(row)

    return matrix


def cluster_name(cluster):
    return ",".join(cluster)


# Метод одиночной связи.
def similarity_between_clusters(cluster_a, cluster_b,
                                original_similarity,
                                user_index):
    maximum = 0.0

    for user_a in cluster_a:
        for user_b in cluster_b:
            i = user_index[user_a]
            j = user_index[user_b]

            value = original_similarity[i][j]

            if value > maximum:
                maximum = value

    return maximum


# Перестроение матрицы после объединения кластеров
def rebuild_matrix(clusters, original_similarity, user_index):
    n = len(clusters)
    matrix = []

    for i in range(n):
        row = []

        for j in range(n):
            if i == j:
                row.append(0.0)
            else:
                value = similarity_between_clusters(
                    clusters[i],
                    clusters[j],
                    original_similarity,
                    user_index
                )
                row.append(value)

        matrix.append(row)

    return matrix


# Ищем максимум только выше главной диагонали
def find_maximum_above_diagonal(matrix):
    maximum = -1.0
    best_i = -1
    best_j = -1

    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            if matrix[i][j] > maximum:
                maximum = matrix[i][j]
                best_i = i
                best_j = j

    return maximum, best_i, best_j


# Вывод верхнетреугольной матрицы
def print_similarity_matrix(clusters, matrix):
    names = [cluster_name(cluster) for cluster in clusters]

    width = 12
    for name in names:
        width = max(width, len(name) + 2)

    print(f"{'':<{width}}", end="")
    for name in names:
        print(f"{name:>{width}}", end="")
    print()

    for i in range(len(names)):
        print(f"{names[i]:<{width}}", end="")

        for j in range(len(names)):
            if j < i:
                print(f"{'':>{width}}", end="")
            elif i == j:
                print(f"{'0':>{width}}", end="")
            else:
                print(f"{matrix[i][j]:>{width}.4f}", end="")

        print()



default_file = Path(__file__).resolve().parent / "data.csv"

file_name = input(
    "Введите путь к файлу с матрицей предпочтений "
    "(Enter = data.csv из корня проекта): "
).strip()

if file_name:
    file_path = Path(file_name)
else:
    file_path = default_file


# Ввод R
while True:
    try:
        R = float(input("Введите R от 0 до 1: ").replace(",", "."))

        if 0 <= R <= 1:
            break

        print("R должен находиться в диапазоне от 0 до 1.")
    except ValueError:
        print("Введите число, например 0.85.")


# Загрузка матрицы предпочтений
products, users, ratings = load_preferences(file_path)

print_preferences(products, users, ratings)


# Формирмирование вектора пользователей
user_vectors = make_user_vectors(users, ratings)


# Расчет косинусного подобия между всеми пользователями
original_similarity = build_similarity_matrix(user_vectors)

clusters = []

for user in users:
    clusters.append([user])


print("\nИСХОДНАЯ МАТРИЦА КОСИНУСНОГО ПОДОБИЯ")
print(f"R = {R}")
print_similarity_matrix(clusters, original_similarity)


# Индексы пользователей в исходной матрице
user_index = {}

for i in range(len(users)):
    user_index[users[i]] = i


current_matrix = original_similarity
step = 1


# Объединение ближайших кластеров
while len(clusters) > 1:

    maximum, i, j = find_maximum_above_diagonal(current_matrix)

    print("\n" + "=" * 70)
    print(f"ШАГ {step}")
    print(
        f"Максимум над главной диагональю: {maximum:.4f} "
        f"между {cluster_name(clusters[i])} "
        f"и {cluster_name(clusters[j])}"
    )

    if maximum < R:
        print(
            f"{maximum:.4f} < R ({R}). "
            "Объединение больше невозможно."
        )
        break

    print(
        f"{maximum:.4f} >= R ({R}) -> "
        "кластеры объединяются."
    )

    new_cluster = clusters[i] + clusters[j]

    clusters[i] = new_cluster
    del clusters[j]

    # Перестроение матрицы после объединения
    current_matrix = rebuild_matrix(
        clusters,
        original_similarity,
        user_index
    )

    print("\nНОВАЯ МАТРИЦА:")
    print_similarity_matrix(clusters, current_matrix)

    step += 1


print("\n" + "=" * 70)
print("ИТОГОВЫЕ КЛАСТЕРЫ")

for i in range(len(clusters)):
    print(
        f"Кластер {i + 1}: "
        f"{cluster_name(clusters[i])} "
        f"(размер: {len(clusters[i])})"
    )

if len(clusters) == 1:
    print("\nМатрица схлопнулась до размера 1 x 1.")
