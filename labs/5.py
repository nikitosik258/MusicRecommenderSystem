import csv
import math
from pathlib import Path


# Порог похожести товаров
SIMILARITY_THRESHOLD = 0.85


# ============================================================
# ЗАГРУЗКА МАТРИЦЫ ПРЕДПОЧТЕНИЙ
# ============================================================

def load_preferences(file_path):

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


# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

def format_number(value):
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3f}"


def print_matrix(title, row_names, column_names, matrix, digits=3):
    print("\n" + title)
    print("-" * 78)

    width = 12

    for name in row_names:
        width = max(width, len(str(name)) + 2)

    for name in column_names:
        width = max(width, len(str(name)) + 2)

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
                text = f"{value:.{digits}f}"

            print(f"{text:>{width}}", end="")

        print()


def average_nonzero(values):
    """
    Среднее только по ненулевым оценкам.
    0 означает, что пользователь товар не оценивал.
    """
    total = 0.0
    count = 0

    for value in values:
        if value != 0:
            total += value
            count += 1

    if count == 0:
        return 0.0

    return total / count


# КОСИНУСНОЕ ПОДОБИЕ

def cosine_similarity(vector_a, vector_b):
    """
    Ручной расчёт:

                     sum(Ai * Bi)
    cos(A, B) = --------------------------
                sqrt(sum(Ai^2))*sqrt(sum(Bi^2))
    """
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


# МАТРИЦА КОСИНУСНОГО ПОДОБИЯ ТОВАРОВ
def build_item_similarity_matrix(matrix):
    """
    Каждая строка матрицы является вектором товара
    по оценкам всех пользователей.
    """
    similarity_matrix = []

    for i in range(len(matrix)):
        row = []

        for j in range(len(matrix)):
            if i == j:
                row.append(0.0)
            else:
                row.append(
                    cosine_similarity(matrix[i], matrix[j])
                )

        similarity_matrix.append(row)

    return similarity_matrix


def make_similarity_lookup(products, similarity_matrix):
    result = {}

    for i in range(len(products)):
        result[products[i]] = {}

        for j in range(len(products)):
            result[products[i]][products[j]] = similarity_matrix[i][j]

    return result


# СРЕДНИЕ РЕЙТИНГИ ТОВАРОВ

def calculate_product_averages(products, matrix):
    averages = {}

    for i in range(len(products)):
        averages[products[i]] = average_nonzero(matrix[i])

    return averages


def find_highest_rated_products(products, product_averages):
    """
    Возвращает все товары с максимальным средним рейтингом.
    """
    best_average = -1.0

    for product in products:
        if product_averages[product] > best_average:
            best_average = product_averages[product]

    best_products = []

    for product in products:
        if product_averages[product] == best_average:
            best_products.append(product)

    return best_products, best_average


# ПОИСК ПОХОЖИХ ТОВАРОВ ДЛЯ КОНКРЕТНОГО ПОЛЬЗОВАТЕЛЯ

def find_similar_rated_items(
    target_product,
    target_user,
    products,
    users,
    matrix,
    similarities
):
    """
    Для прогнозирования оценки товара i пользователем a:

    1. Рассматриваем остальные товары j.
    2. Оставляем товары с cos(i,j) >= R.
    3. Оставляем только товары, которые пользователь a
       уже оценил.
    4. Получаем множество K.
    """
    user_index = users.index(target_user)
    similar_items = []

    for product in products:
        if product == target_product:
            continue

        similarity = similarities[target_product][product]

        if similarity < SIMILARITY_THRESHOLD:
            continue

        product_index = products.index(product)
        user_rating = matrix[product_index][user_index]

        if user_rating == 0:
            continue

        similar_items.append(
            {
                "product": product,
                "similarity": similarity,
                "rating": user_rating
            }
        )

    similar_items.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return similar_items


# ПРОГНОЗ ОЦЕНКИ ITEM-BASED

def predict_rating(similar_items):
    """
    Формула:

                 sum(r_a,j * cos(i,j))
    Pr_a,i = ----------------------------
                   sum(|cos(i,j)|)
    """
    if not similar_items:
        return None

    numerator = 0.0
    denominator = 0.0

    for item in similar_items:
        numerator += item["rating"] * item["similarity"]
        denominator += abs(item["similarity"])

    if denominator == 0:
        return None

    return numerator / denominator


# ВЫВОД МНОЖЕСТВА K

def print_similar_items_table(predictions):
    print("\n3. МАТРИЦА БЛИЗКИХ ТОВАРОВ")
    print("-" * 78)
    print(f"Порог похожести R = {SIMILARITY_THRESHOLD:.2f}")

    print(
        f"\n{'Пользователь':<14}"
        f"{'Товар i':<12}"
        f"{'Товар j':<12}"
        f"{'cos(i,j)':<12}"
        f"{'Оценка r(a,j)':<16}"
    )

    print("-" * 78)

    for prediction in predictions:
        target_user = prediction["user"]
        target_product = prediction["product"]
        similar_items = prediction["similar_items"]

        if not similar_items:
            print(
                f"{target_user:<14}"
                f"{target_product:<12}"
                f"{'нет':<12}"
                f"{'-':<12}"
                f"{'-':<16}"
            )
            continue

        for index, item in enumerate(similar_items):
            if index == 0:
                user_text = target_user
                product_text = target_product
            else:
                user_text = ""
                product_text = ""

            print(
                f"{user_text:<14}"
                f"{product_text:<12}"
                f"{item['product']:<12}"
                f"{item['similarity']:<12.3f}"
                f"{format_number(item['rating']):<16}"
            )


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

# data.csv по умолчанию лежит рядом со скриптом.
default_file = Path(__file__).resolve().parent / "data.csv"

file_name = input(
    "Введите путь к файлу с матрицей предпочтений "
    "(Enter = data.csv из корня проекта): "
).strip()

if file_name:
    file_path = Path(file_name)
else:
    file_path = default_file


# ------------------------------------------------------------
# 1. Матрица предпочтений
# ------------------------------------------------------------

products, users, matrix = load_preferences(file_path)

print_matrix(
    "1. МАТРИЦА ПРЕДПОЧТЕНИЙ",
    products,
    users,
    matrix
)


# ------------------------------------------------------------
# 2. Матрица подобия товаров
# ------------------------------------------------------------

similarity_matrix = build_item_similarity_matrix(matrix)

print_matrix(
    "2. МАТРИЦА КОСИНУСНОГО ПОДОБИЯ ТОВАРОВ",
    products,
    products,
    similarity_matrix
)

similarities = make_similarity_lookup(
    products,
    similarity_matrix
)


# ------------------------------------------------------------
# Средние рейтинги товаров
# ------------------------------------------------------------

product_averages = calculate_product_averages(
    products,
    matrix
)

best_products, best_average = find_highest_rated_products(
    products,
    product_averages
)


# Для всех неоценённых товаров рассчитываем прогноз
predictions = []

for user in users:
    user_index = users.index(user)

    for product_index in range(len(products)):

        # Уже оценённый товар прогнозировать не нужно.
        if matrix[product_index][user_index] != 0:
            continue

        target_product = products[product_index]

        similar_items = find_similar_rated_items(
            target_product,
            user,
            products,
            users,
            matrix,
            similarities
        )

        predicted_rating = predict_rating(similar_items)

        predictions.append(
            {
                "user": user,
                "product": target_product,
                "similar_items": similar_items,
                "predicted_rating": predicted_rating
            }
        )


# ------------------------------------------------------------
# 3. Близкие товары
# ------------------------------------------------------------

print_similar_items_table(predictions)


# ------------------------------------------------------------
# 4. Прогнозные оценки
# ------------------------------------------------------------

print("\n4. ПРОГНОЗНЫЕ ОЦЕНКИ")
print("-" * 78)

for prediction in predictions:
    user = prediction["user"]
    product = prediction["product"]
    predicted = prediction["predicted_rating"]

    if predicted is None:
        print(
            f"{user} -> {product}: прогноз невозможно рассчитать, "
            "так как нет подходящих похожих товаров."
        )
    else:
        print(
            f"{user} -> {product}: "
            f"прогнозная оценка = {predicted:.3f}"
        )


# ------------------------------------------------------------
# 5. Лучшая рекомендация для каждого пользователя
#
# Никакого искусственного порога прогнозной оценки здесь нет.
# Из всех товаров, для которых прогноз удалось получить,
# выбираем товар с максимальной прогнозной оценкой.
# ------------------------------------------------------------

print("\n5. РЕКОМЕНДАЦИИ")
print("-" * 78)

for user in users:
    user_predictions = []

    for prediction in predictions:
        if (
            prediction["user"] == user
            and prediction["predicted_rating"] is not None
        ):
            user_predictions.append(prediction)

    if not user_predictions:
        print(
            f"{user}: рекомендация не сформирована "
            "(нет подходящих товаров для расчёта прогноза)."
        )
        continue

    best_prediction = user_predictions[0]

    for prediction in user_predictions[1:]:
        if (
            prediction["predicted_rating"]
            > best_prediction["predicted_rating"]
        ):
            best_prediction = prediction

    print(
        f"{user}: система рекомендует товар "
        f"{best_prediction['product']} "
        f"(прогнозная оценка = "
        f"{best_prediction['predicted_rating']:.3f})"
    )


# ------------------------------------------------------------
# 6. Средние рейтинги товаров
# ------------------------------------------------------------

print("\n6. СРЕДНИЕ РЕЙТИНГИ ТОВАРОВ")
print("-" * 78)

for product in products:
    print(
        f"{product}: "
        f"{product_averages[product]:.3f}"
    )

print(
    "\nТовар(ы) с максимальным средним рейтингом: "
    + ", ".join(best_products)
)
print(
    f"Средний рейтинг: {best_average:.3f}"
)


# ------------------------------------------------------------
# 7. Новый пользователь / холодный старт
# ------------------------------------------------------------

print("\n7. НОВЫЙ ПОЛЬЗОВАТЕЛЬ")
print("-" * 78)

new_user_vector = []

for _ in products:
    new_user_vector.append(0.0)

print("Оценки нового пользователя:")
print(new_user_vector)

print(
    "Рекомендуемый товар(ы): "
    + ", ".join(best_products)
)
print(
    f"Средний рейтинг: {best_average:.3f}"
)
