# Лабораторная работа №2. Вариант 14: y = cos(x1) * x2^3

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.float_format", "{:.4f}".format)

DATA_CSV = os.path.join(BASE_DIR, "lab02_data.csv")
FILTERED_CSV = os.path.join(BASE_DIR, "lab02_filtered.csv")

# Диапазоны и число точек по каждой оси
X1_MIN, X1_MAX = -np.pi, 2 * np.pi
X2_MIN, X2_MAX = -1.0, 2.5
N = 22  # 22 x 22 = 484 строки (> 400)

# Значения, которые фиксируются при построении двумерных графиков
X1_CONST = 0.0  # y(x2) при x1 = 0
X2_CONST = 1.5  # y(x1) при x2 = 1.5


def f(x1, x2):
    """Функция варианта 14."""
    return np.cos(x1) * x2 ** 3


# ---------------------------------------------------------------------------
# Генерация CSV
# ---------------------------------------------------------------------------

def task1_generate():
    print("1. Генерация CSV-файла со столбцами x1, x2, y\n")
    x1 = np.linspace(X1_MIN, X1_MAX, N)
    x2 = np.linspace(X2_MIN, X2_MAX, N)
    X1, X2 = np.meshgrid(x1, x2)
    df = pd.DataFrame({"x1": X1.ravel(), "x2": X2.ravel()})
    df["y"] = f(df["x1"], df["x2"])
    df.to_csv(DATA_CSV, index=False)

    print(f"x1: linspace({X1_MIN:.4f}, {X1_MAX:.4f}, {N})")
    print(f"x2: linspace({X2_MIN}, {X2_MAX}, {N})")
    print(f"Строк в файле: {len(df)}")
    print(f"Файл сохранён: {DATA_CSV}\n")
    print(df.head(10))


def read_data():
    if not os.path.exists(DATA_CSV):
        print("Файл с данными ещё не создан — пункт 1.\n")
        task1_generate()
        print()
    return pd.read_csv(DATA_CSV)


def nearest(values, target):
    uniq = np.unique(values)
    return uniq[np.abs(uniq - target).argmin()]


# ---------------------------------------------------------------------------
# Графики y(x1) и y(x2)
# ---------------------------------------------------------------------------

def task2_plots():
    print("2. Графики y(x1) при x2 = const и y(x2) при x1 = const\n")
    df = read_data()

    x2_c = nearest(df["x2"], X2_CONST)
    x1_c = nearest(df["x1"], X1_CONST)
    part1 = df[np.isclose(df["x2"], x2_c)].sort_values("x1")
    part2 = df[np.isclose(df["x1"], x1_c)].sort_values("x2")
    print(f"y(x1): взято {len(part1)} строк, где x2 = {x2_c:.4f}")
    print(f"y(x2): взято {len(part2)} строк, где x1 = {x1_c:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(part1["x1"], part1["y"], color="tab:blue", linewidth=1)
    ax1.scatter(part1["x1"], part1["y"], color="tab:red", s=20, zorder=3, label="точки y")
    ax1.set_title(f"y(x1) при x2 = {x2_c:.2f}")
    ax1.set_xlabel("x1")
    ax1.set_ylabel("y")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(part2["x2"], part2["y"], color="tab:blue", linewidth=1)
    ax2.scatter(part2["x2"], part2["y"], color="tab:red", s=20, zorder=3, label="точки y")
    ax2.set_title(f"y(x2) при x1 = {x1_c:.2f}")
    ax2.set_xlabel("x2")
    ax2.set_ylabel("y")
    ax2.grid(True)
    ax2.legend()

    fig.suptitle("Вариант 14: y = cos(x1) · x2³")
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Статистика по столбцам
# ---------------------------------------------------------------------------

def task3_stats():
    print("3. Среднее, минимальное и максимальное значения по столбцам\n")
    df = read_data()
    stats = df.agg(["mean", "min", "max"]).T
    stats.columns = ["Среднее", "Минимум", "Максимум"]
    print(stats.round(4))


# ---------------------------------------------------------------------------
# Фильтрация и сохранение
# ---------------------------------------------------------------------------

def task4_filter():
    print("4. Строки, где x1 < среднее(x1) или x2 < среднее(x2)\n")
    df = read_data()
    m1, m2 = df["x1"].mean(), df["x2"].mean()
    filtered = df[(df["x1"] < m1) | (df["x2"] < m2)]
    filtered.to_csv(FILTERED_CSV, index=False)

    print(f"Среднее x1 = {m1:.4f}, среднее x2 = {m2:.4f}")
    print(f"Отобрано строк: {len(filtered)} из {len(df)}")
    print(f"Файл сохранён: {FILTERED_CSV}\n")
    print(filtered.head(10))


# ---------------------------------------------------------------------------
# 3D-график
# ---------------------------------------------------------------------------

def task5_3d():
    print("5. 3D-график y(x1, x2) в отдельном окне\n")
    df = read_data()
    # Восстанавливаем сетку из таблицы: строки — x2, столбцы — x1
    grid = df.pivot(index="x2", columns="x1", values="y")
    X1, X2 = np.meshgrid(grid.columns.values, grid.index.values)
    Y = grid.values

    fig = plt.figure("3D-график y(x1, x2)", figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X1, X2, Y, cmap="viridis", edgecolor="none", alpha=0.9)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("y")
    ax.set_title("y = cos(x1) · x2³")
    fig.colorbar(surf, shrink=0.6, label="y")
    plt.show()


# ---------------------------------------------------------------------------
# Меню
# ---------------------------------------------------------------------------

MENU = [
    ("1", "Сгенерировать CSV (x1, x2, y)", task1_generate),
    ("2", "Графики y(x1) и y(x2)", task2_plots),
    ("3", "Среднее, минимум, максимум по столбцам", task3_stats),
    ("4", "Отбор строк и сохранение в новый CSV", task4_filter),
    ("5", "3D-график в отдельном окне", task5_3d),
]


def print_menu():
    print("\n" + "=" * 60)
    print("  Лабораторная работа №2 — вариант 14: y = cos(x1) · x2³")
    print("=" * 60)
    for key, title, _ in MENU:
        print(f"  {key}  {title}")
    print("  A  Выполнить всё подряд")
    print("  0  Выход")
    print("-" * 60)


def run(item):
    key, title, func = item
    #print("\n" + "#" * 60)
    #print(f"# {key}. {title}")
    #print("#" * 60 + "\n")
    func()


def main():
    actions = {item[0]: item for item in MENU}
    while True:
        print_menu()
        try:
            choice = input("Выберите пункт: ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if choice == "0":
            break
        elif choice in ("A", "А"):
            for item in MENU:
                run(item)
        elif choice in actions:
            run(actions[choice])
        else:
            print("Нет такого пункта")


if __name__ == "__main__":
    main()
