"""
Лабораторная работа №1
Анализ пассажиров корабля "Титаник"

Консольное меню: можно выбрать для вывода любой пример из методички
или любое из 8 заданий. Файл titanic_train.csv должен лежать рядом со скриптом.
"""

import os
import sys

import pandas as pd

# Настройки вывода таблиц в консоль
pd.set_option("display.precision", 2)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 45)

CSV_NAME = "titanic_train.csv"


def load_data():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
    if not os.path.exists(path):
        print(f"Не найден файл {CSV_NAME} рядом со скриптом ({path}).")
        sys.exit(1)
    data = pd.read_csv(path, index_col="PassengerId")
    data["Age_category"] = data["Age"].apply(age_category)
    return data


def age_category(age):
    """
    < 30 -> 1
    >= 30, < 55 -> 2
    >= 55 -> 3
    """
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3


# ---------------------------------------------------------------------------
# Примеры из методички
# ---------------------------------------------------------------------------

def example_head(data):
    print("Первые 5 строк (data.head(5)):\n")
    print(data.drop(columns="Age_category").head(5))


def example_describe(data):
    print("Описательная статистика (data.describe()):\n")
    print(data.drop(columns="Age_category").describe())


def example_cherbourg(data):
    print("Пассажиры из Cherbourg (Embarked = C), заплатившие > 200 фунтов:\n")
    data = data.drop(columns="Age_category")
    print(data[(data["Embarked"] == "C") & (data["Fare"] > 200)].head())


def example_cherbourg_sorted(data):
    print("Те же пассажиры, отсортированные по Fare по убыванию:\n")
    data = data.drop(columns="Age_category")
    result = data[(data["Embarked"] == "C") & (data["Fare"] > 200)].sort_values(
        by="Fare", ascending=False
    )
    print(result.head())


def example_age_category(data):
    print("Новый признак Age_category:")
    print("  < 30 -> 1,  от 30 до 55 -> 2,  >= 55 -> 3,  возраст неизвестен -> NaN\n")

    # Способ 1: списковое включение
    by_list = [age_category(age) for age in data["Age"]]
    # Способ 2: apply
    by_apply = data["Age"].apply(age_category)
    same = pd.Series(by_list, index=data.index).equals(by_apply)
    print(f"Результаты списка и apply совпадают: {same}\n")

    print(data[["Name", "Age", "Age_category"]].head(10))
    print("\nКоличество пассажиров по категориям:")
    print(data["Age_category"].value_counts(dropna=False).sort_index())


# ---------------------------------------------------------------------------
# Задания
# ---------------------------------------------------------------------------

def task1(data):
    print("1. Сколько мужчин / женщин было на борту?\n")
    counts = data["Sex"].value_counts()
    print(counts)
    print(f"\nОтвет: {counts['male']} мужчин и {counts['female']} женщин")


def task2(data):
    print("2. Распределение Pclass, в целом и отдельно для мужчин и женщин.")
    print("   Сколько людей из второго класса было на борту?\n")
    print("Распределение Pclass:")
    print(data["Pclass"].value_counts().sort_index())
    print("\nPclass по полу:")
    print(pd.crosstab(data["Pclass"], data["Sex"], margins=True))

    total_2 = (data["Pclass"] == 2).sum()
    men_2 = ((data["Pclass"] == 2) & (data["Sex"] == "male")).sum()
    print(f"\nВсего во 2 классе: {total_2}")
    print(f"Мужчин во 2 классе: {men_2}")
    print(f"\nОтвет: {men_2} (в оригинале задания вопрос про мужчин 2 класса;"
          f" варианта {total_2} среди ответов нет)")


def task3(data):
    print("3. Медиана и стандартное отклонение Fare (2 знака после запятой)\n")
    median = round(data["Fare"].median(), 2)
    std = round(data["Fare"].std(), 2)
    print(f"Медиана: {median}")
    print(f"Стандартное отклонение: {std}")
    print(f"\nОтвет: медиана {median}, стандартное отклонение {std}")


def task4(data):
    print("4. Правда ли, что средний возраст выживших выше, чем у погибших?\n")
    ages = data.groupby("Survived")["Age"].mean()
    print(f"Средний возраст погибших (Survived = 0): {ages[0]:.2f}")
    print(f"Средний возраст выживших (Survived = 1): {ages[1]:.2f}")
    print(f"\nОтвет: {'Да' if ages[1] > ages[0] else 'Нет'}")


def task5(data):
    print("5. Доли выживших среди молодых (< 30 лет) и пожилых (> 60 лет)\n")
    young = data[data["Age"] < 30]["Survived"].mean() * 100
    old = data[data["Age"] > 60]["Survived"].mean() * 100
    print(f"Молодые (< 30): {young:.1f}%")
    print(f"Пожилые (> 60): {old:.1f}%")
    print(f"\nОтвет: {young:.1f}% среди молодежи и {old:.1f}% среди пожилых")


def task6(data):
    print("6. Правда ли, что женщины выживали чаще мужчин? Доли выживших по полу\n")
    rates = data.groupby("Sex")["Survived"].mean() * 100
    print(f"Мужчины: {rates['male']:.1f}%")
    print(f"Женщины: {rates['female']:.1f}%")
    print(f"\nОтвет: {rates['male']:.1f}% среди мужчин и {rates['female']:.1f}% среди женщин"
          f" — {'да' if rates['female'] > rates['male'] else 'нет'}, женщины выживали чаще")


def first_name(name):
    # Формат: "Фамилия, Обращение. Имя ..." -> первое слово после обращения
    return name.split(", ")[1].split(". ", 1)[1].split()[0]


def task7(data):
    print("7. Какое имя наиболее популярно среди пассажиров мужского пола?\n")
    names = data[data["Sex"] == "male"]["Name"].apply(first_name).value_counts()
    print("Топ-5 имен:")
    print(names.head())
    print(f"\nОтвет: {names.index[0]}")


def task8(data):
    print("8. Как средний возраст мужчин / женщин зависит от Pclass?\n")
    table = data.pivot_table(index="Pclass", columns="Sex", values="Age", aggfunc="mean")
    print("Средний возраст по классу и полу:")
    print(table)
    by_class = data.groupby("Pclass")["Age"].mean()
    print("\nСредний возраст по классу:")
    print(by_class)

    statements = [
        ("В среднем мужчины 1 класса старше 40 лет",
         table.loc[1, "male"] > 40),
        ("В среднем женщины 1 класса старше 40 лет",
         table.loc[1, "female"] > 40),
        ("Мужчины всех классов в среднем старше, чем женщины того же класса",
         (table["male"] > table["female"]).all()),
        ("В среднем пассажиры 1 класса старше 2-го, а те старше 3-го",
         by_class[1] > by_class[2] > by_class[3]),
    ]
    print("\nПроверка утверждений:")
    for i, (text, ok) in enumerate(statements, 1):
        print(f"  {i}) {'ВЕРНО  ' if ok else 'НЕВЕРНО'} — {text}")
    correct = ", ".join(str(i) for i, (_, ok) in enumerate(statements, 1) if ok)
    print(f"\nОтвет: верны утверждения {correct}")


# ---------------------------------------------------------------------------
# Меню
# ---------------------------------------------------------------------------

MENU = [
    ("П1", "Пример: первые 5 строк", example_head),
    ("П2", "Пример: описательная статистика (describe)", example_describe),
    ("П3", "Пример: Cherbourg и Fare > 200", example_cherbourg),
    ("П4", "Пример: то же, сортировка по Fare", example_cherbourg_sorted),
    ("П5", "Пример: новый признак Age_category", example_age_category),
    ("1", "Задание 1: количество мужчин / женщин", task1),
    ("2", "Задание 2: распределение Pclass", task2),
    ("3", "Задание 3: медиана и СКО Fare", task3),
    ("4", "Задание 4: возраст выживших и погибших", task4),
    ("5", "Задание 5: выживаемость молодых и пожилых", task5),
    ("6", "Задание 6: выживаемость мужчин и женщин", task6),
    ("7", "Задание 7: популярное мужское имя", task7),
    ("8", "Задание 8: возраст по Pclass и полу", task8),
]


def normalize(choice):
    # Принимаем и кириллическую "П", и латинскую "P", в любом регистре
    return choice.strip().upper().replace("P", "П")


def print_menu():
    print("\n" + "=" * 60)
    print("  Лабораторная работа №1 — анализ пассажиров «Титаника»")
    print("=" * 60)
    for key, title, _ in MENU:
        print(f"  {key:>3}  {title}")
    print("    A  Выполнить всё подряд")
    print("    0  Выход")
    print("-" * 60)


def run(item, data):
    key, title, func = item
    print("\n" + "#" * 60)
    print(f"# {key}. {title}")
    print("#" * 60 + "\n")
    func(data)


def main():
    data = load_data()
    actions = {key: item for item in MENU for key in [item[0]]}

    while True:
        print_menu()
        try:
            choice = normalize(input("Выберите пункт: "))
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if choice == "0":
            break
        elif choice in ("A", "А"):  # латинская и кириллическая А
            for item in MENU:
                run(item, data)
        elif choice in actions:
            run(actions[choice], data)
        else:
            print("Нет такого пункта, попробуйте ещё раз.")
            continue

        try:
            input("\nНажмите Enter, чтобы вернуться в меню...")
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == "__main__":
    main()
