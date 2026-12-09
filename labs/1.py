import numpy as np
import pandas as pd
from itertools import combinations
from pathlib import Path


# Расчёт косинусного подобия
def cosine_similarity(vector_a, vector_b):
    dot_product = np.dot(vector_a, vector_b)
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    # Защита от деления на ноль
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)

#Находит пару наиболее похожих продуктов
def find_closest_products(matrix):
    best_pair = None
    best_similarity = -1

    for product_1, product_2 in combinations(matrix.index, 2):
        vector_1 = matrix.loc[product_1].to_numpy(dtype=float)
        vector_2 = matrix.loc[product_2].to_numpy(dtype=float)

        similarity = cosine_similarity(vector_1, vector_2)

        if similarity > best_similarity:
            best_similarity = similarity
            best_pair = (product_1, product_2)

    return best_pair, best_similarity

#Находит пару наиболее похожих пользователей
def find_closest_users(matrix):
    best_pair = None
    best_similarity = -1

    # Пользователи находятся в столбцах матрицы
    for user_1, user_2 in combinations(matrix.columns, 2):
        vector_1 = matrix[user_1].to_numpy(dtype=float)
        vector_2 = matrix[user_2].to_numpy(dtype=float)

        similarity = cosine_similarity(vector_1, vector_2)

        if similarity > best_similarity:
            best_similarity = similarity
            best_pair = (user_1, user_2)

    return best_pair, best_similarity


# Загрузка матрицы предпочтений из файла

file_name = input(
    "Введите путь к файлу с матрицей предпочтений "
    "(Enter = data.csv): "
).strip()

if not file_name:
    file_name = "data.csv"

file_path = Path(file_name)

if not file_path.exists():
    raise FileNotFoundError(
        f"Файл '{file_path}' не найден. "
        "Положите data.csv рядом с программой "
        "или укажите полный путь к файлу."
    )

# Поддерживаем CSV и Excel
if file_path.suffix.lower() == ".csv":
    matrix = pd.read_csv(file_path, index_col=0)
elif file_path.suffix.lower() in (".xlsx", ".xls"):
    matrix = pd.read_excel(file_path, index_col=0)
else:
    raise ValueError("Поддерживаются только файлы CSV, XLSX и XLS.")

# Если в файле есть пустые ячейки, считаем их отсутствием оценки
matrix = matrix.fillna(0)

# Все оценки должны быть числами
matrix = matrix.apply(pd.to_numeric)

# Расчёт

closest_products, product_similarity = find_closest_products(matrix)
closest_users, user_similarity = find_closest_users(matrix)


# Вывод результата

print("\nМАТРИЦА ПРЕДПОЧТЕНИЙ")
print("=" * 45)
print(matrix.to_string())

print("\nРЕЗУЛЬТАТ")
print("=" * 45)

print(
    f"2 наиболее близких продукта: "
    f"{closest_products[0]} и {closest_products[1]}"
)
print(f"Косинусное подобие: {product_similarity:.4f}")

print()

print(
    f"2 наиболее близких пользователя: "
    f"{closest_users[0]} и {closest_users[1]}"
)
print(f"Косинусное подобие: {user_similarity:.4f}")
