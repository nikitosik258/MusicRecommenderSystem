import csv
import math
from pathlib import Path


# Пользователь участвует в user-based расчёте, если он
# оценил не меньше указанного количества товаров.
MIN_RATED_ITEMS_FOR_ACTIVE_USER = 3

# Сколько ближайших пользователей использовать в формуле.
K_NEIGHBORS = 1



# ЗАГРУЗКА МАТРИЦЫ
def load_preferences(file_path):
    """
    Загружает CSV вида:

    Product,U1,U2,U3,U4
    P1,5,5,4,5
    ...

    Возвращает:
    products - список товаров
    users    - список пользователей
    matrix   - матрица оценок, строки = товары, столбцы = пользователи
    """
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
    print("-" * 70)

    width = 12
    for name in row_names + column_names:
        width = max(width, len(str(name)) + 2)

    print(f"{'':<{width}}", end="")
    for column in column_names:
        print(f"{column:>{width}}", end="")
    print()

    for i in range(len(matrix)):
        print(f"{row_names[i]:<{width}}", end="")

        for value in matrix[i]:
            if isinstance(value, str):
                text = value
            elif float(value).is_integer():
                text = str(int(value))
            else:
                text = f"{value:.{digits}f}"

            print(f"{text:>{width}}", end="")

        print()


def make_user_vectors(users, matrix):
    """
    Исходная матрица хранится как:
    строки = товары
    столбцы = пользователи.

    Для user-based алгоритма формируем отдельный
    вектор оценок для каждого пользователя.
    """
    vectors = {}

    for user_index in range(len(users)):
        vector = []

        for product_index in range(len(matrix)):
            vector.append(matrix[product_index][user_index])

        vectors[users[user_index]] = vector

    return vectors


def count_rated_items(vector):
    count = 0

    for value in vector:
        if value != 0:
            count += 1

    return count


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
    Считаем вручную:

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


# АКТИВНЫЕ ПОЛЬЗОВАТЕЛИ

def get_active_users(users, user_vectors):
    active_users = []
    excluded_users = []

    for user in users:
        rated_count = count_rated_items(user_vectors[user])

        if rated_count >= MIN_RATED_ITEMS_FOR_ACTIVE_USER:
            active_users.append(user)
        else:
            excluded_users.append(user)

    return active_users, excluded_users


# МАТРИЦА КОСИНУСНОГО ПОДОБИЯ

def build_similarity_matrix(active_users, user_vectors):
    matrix = []

    for i in range(len(active_users)):
        row = []

        for j in range(len(active_users)):
            if i == j:
                row.append(0.0)
            else:
                similarity = cosine_similarity(
                    user_vectors[active_users[i]],
                    user_vectors[active_users[j]]
                )
                row.append(similarity)

        matrix.append(row)

    return matrix


def similarity_lookup(active_users, similarity_matrix):
    """
    Создаём словарь, чтобы удобно получать:
    similarities["U1"]["U2"]
    """
    result = {}

    for i in range(len(active_users)):
        result[active_users[i]] = {}

        for j in range(len(active_users)):
            result[active_users[i]][active_users[j]] = similarity_matrix[i][j]

    return result


# СРЕДНИЕ РЕЙТИНГИ ТОВАРОВ

def calculate_product_averages(products, matrix):
    averages = {}

    for i in range(len(products)):
        averages[products[i]] = average_nonzero(matrix[i])

    return averages


def find_highest_rated_product(products, product_averages):
    best_product = None
    best_average = -1.0

    for product in products:
        avg = product_averages[product]

        if avg > best_average:
            best_average = avg
            best_product = product

    return best_product, best_average


# ВЫБОР БЛИЗКИХ ПОЛЬЗОВАТЕЛЕЙ ДЛЯ КОНКРЕТНОГО ТОВАРА

def find_neighbors_for_product(
    target_user,
    product_index,
    active_users,
    users,
    matrix,
    similarities
):
    """
    Для прогнозирования оценки товара i пользователем a:

    1. Берём только других активных пользователей.
    2. Оставляем только тех, кто уже оценил этот товар.
    3. Сортируем по косинусному подобию с target_user.
    4. Берём K_NEIGHBORS самых близких.
    """
    candidates = []

    target_user_index = users.index(target_user)

    for other_user in active_users:
        if other_user == target_user:
            continue

        other_user_index = users.index(other_user)

        # Пользователь должен был оценить прогнозируемый товар.
        rating = matrix[product_index][other_user_index]

        if rating == 0:
            continue

        similarity = similarities[target_user][other_user]

        candidates.append(
            {
                "user": other_user,
                "similarity": similarity,
                "rating": rating
            }
        )

    # Сортируем по убыванию похожести.
    candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return candidates[:K_NEIGHBORS]


# ПРОГНОЗ ОЦЕНКИ USER-BASED

def predict_rating(
    target_user,
    product_index,
    neighbors,
    users,
    matrix,
    user_vectors
):
    """
    Формула из презентации:

                     sum((r_u,i - r_u) * cos(a,u))
    Pr_a,i = r_a + --------------------------------
                         sum(|cos(a,u)|)

    r_a   - средняя оценка пользователя a
    r_u   - средняя оценка пользователя u
    r_u,i - оценка пользователем u товара i
    """
    if not neighbors:
        return None

    target_average = average_nonzero(user_vectors[target_user])

    numerator = 0.0
    denominator = 0.0

    for neighbor in neighbors:
        user_u = neighbor["user"]
        similarity = neighbor["similarity"]

        user_u_index = users.index(user_u)
        rating_u_i = matrix[product_index][user_u_index]

        user_u_average = average_nonzero(user_vectors[user_u])

        numerator += (
            (rating_u_i - user_u_average) * similarity
        )

        denominator += abs(similarity)

    if denominator == 0:
        return None

    predicted_rating = target_average + numerator / denominator

    return predicted_rating


# ВЫВОД МАТРИЦЫ БЛИЗКИХ ПОЛЬЗОВАТЕЛЕЙ

def print_neighbors_table(all_predictions):
    print("\n3. МАТРИЦА БЛИЗКИХ ПОЛЬЗОВАТЕЛЕЙ")
    print("-" * 70)

    print(
        f"{'Пользователь':<14}"
        f"{'Товар':<10}"
        f"{'Ближайший':<14}"
        f"{'cos(a,u)':<12}"
        f"{'Оценка товара':<15}"
    )

    print("-" * 70)

    for item in all_predictions:
        target_user = item["target_user"]
        product = item["product"]
        neighbors = item["neighbors"]

        if not neighbors:
            print(
                f"{target_user:<14}"
                f"{product:<10}"
                f"{'нет':<14}"
                f"{'-':<12}"
                f"{'-':<15}"
            )
            continue

        for index, neighbor in enumerate(neighbors):
            if index == 0:
                user_text = target_user
                product_text = product
            else:
                user_text = ""
                product_text = ""

            print(
                f"{user_text:<14}"
                f"{product_text:<10}"
                f"{neighbor['user']:<14}"
                f"{neighbor['similarity']:<12.3f}"
                f"{format_number(neighbor['rating']):<15}"
            )


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

# По умолчанию data.csv находится в корне проекта.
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
# 1. Загружаем матрицу предпочтений
# ------------------------------------------------------------
products, users, matrix = load_preferences(file_path)

print_matrix(
    "1. МАТРИЦА ПРЕДПОЧТЕНИЙ",
    products,
    users,
    matrix
)


# Формируем пользовательские векторы.
user_vectors = make_user_vectors(users, matrix)


# Определяем пользователей, которых можно использовать в user-based расчёте.
active_users, excluded_users = get_active_users(
    users,
    user_vectors
)

print("\nАктивные пользователи:")
print(", ".join(active_users))

print("\nИсключённые пользователи:")
if excluded_users:
    for user in excluded_users:
        print(
            f"{user}: оценено товаров "
            f"{count_rated_items(user_vectors[user])} "
            f"(меньше {MIN_RATED_ITEMS_FOR_ACTIVE_USER})"
        )
else:
    print("Нет")


# ------------------------------------------------------------
# 2. Матрица косинусного подобия
# ------------------------------------------------------------
similarity_matrix = build_similarity_matrix(
    active_users,
    user_vectors
)

print_matrix(
    "2. МАТРИЦА КОСИНУСНОГО ПОДОБИЯ ПОЛЬЗОВАТЕЛЕЙ",
    active_users,
    active_users,
    similarity_matrix
)

similarities = similarity_lookup(
    active_users,
    similarity_matrix
)


# Средние рейтинги товаров.
product_averages = calculate_product_averages(
    products,
    matrix
)

best_product, best_average = find_highest_rated_product(
    products,
    product_averages
)


# Для каждого активного пользователя ищем товары,
# которые он ещё не оценил, и прогнозируем оценки.
all_predictions = []

for target_user in active_users:
    target_user_index = users.index(target_user)

    for product_index in range(len(products)):

        # Если товар уже оценён, прогноз для него не нужен.
        if matrix[product_index][target_user_index] != 0:
            continue

        neighbors = find_neighbors_for_product(
            target_user,
            product_index,
            active_users,
            users,
            matrix,
            similarities
        )

        predicted_rating = predict_rating(
            target_user,
            product_index,
            neighbors,
            users,
            matrix,
            user_vectors
        )

        all_predictions.append(
            {
                "target_user": target_user,
                "product": products[product_index],
                "neighbors": neighbors,
                "predicted_rating": predicted_rating
            }
        )


# ------------------------------------------------------------
# 3. Вывод близких пользователей.
# ------------------------------------------------------------
print_neighbors_table(all_predictions)


# ------------------------------------------------------------
# 4. Прогнозные оценки.
# ------------------------------------------------------------
print("\n4. ПРОГНОЗНЫЕ ОЦЕНКИ")
print("-" * 70)

if not all_predictions:
    print("Нет товаров, для которых требуется прогноз.")

for item in all_predictions:
    target_user = item["target_user"]
    product = item["product"]
    predicted = item["predicted_rating"]

    if predicted is None:
        print(
            f"{target_user} -> {product}: "
            "прогноз невозможно рассчитать "
            "(нет подходящих соседей)."
        )
        continue

    print(
        f"{target_user} -> {product}: "
        f"прогнозная оценка = {predicted:.3f}"
    )


# ------------------------------------------------------------
# 5. Для каждого пользователя выбираем товар с
# максимальной прогнозной оценкой.
#
# Если удалось посчитать несколько прогнозов,
# рекомендуем товар с максимальным значением.
# ------------------------------------------------------------
print("\n5. РЕКОМЕНДАЦИИ")
print("-" * 70)

for target_user in active_users:
    user_predictions = []

    for item in all_predictions:
        if (
            item["target_user"] == target_user
            and item["predicted_rating"] is not None
        ):
            user_predictions.append(item)

    if not user_predictions:
        print(
            f"{target_user}: рекомендация не сформирована "
            "(нет подходящих товаров для расчёта прогноза)."
        )
        continue

    best_prediction = user_predictions[0]

    for item in user_predictions[1:]:
        if (
            item["predicted_rating"]
            > best_prediction["predicted_rating"]
        ):
            best_prediction = item

    print(
        f"{target_user}: система рекомендует товар "
        f"{best_prediction['product']} "
        f"(прогнозная оценка = "
        f"{best_prediction['predicted_rating']:.3f})"
    )


# ------------------------------------------------------------
# 6. Средние рейтинги товаров.
# ------------------------------------------------------------
print("\n6. СРЕДНИЕ РЕЙТИНГИ ТОВАРОВ")
print("-" * 70)

for product in products:
    print(
        f"{product}: "
        f"{product_averages[product]:.3f}"
    )

print(
    f"\nТовар с максимальным средним рейтингом: "
    f"{best_product}"
)
print(
    f"Средний рейтинг: {best_average:.3f}"
)


# ------------------------------------------------------------
# 7. Холодный старт.
#
# Новый пользователь имеет вектор [0, 0, ..., 0].
# Косинусное подобие для него использовать нельзя,
# поэтому рекомендуем товар с максимальным средним рейтингом.
# ------------------------------------------------------------
print("\n7. НОВЫЙ ПОЛЬЗОВАТЕЛЬ")
print("-" * 70)

new_user_vector = [0.0 for _ in products]

print("Оценки нового пользователя:")
print(new_user_vector)

print(
    f"Рекомендуемый товар: {best_product}"
)
print(
    f"Средний рейтинг товара: {best_average:.3f}"
)
