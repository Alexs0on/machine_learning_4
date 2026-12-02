# Лабораторная работа №3. Линейная регрессия. Вариант 14 — 3D Road Network (North Jutland, Denmark), UCI Machine Learning Repository.

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "3D_spatial_network.txt"
PLOTS_DIR = ROOT / "plots"

SEED = 42
TEST_SIZE = 0.2
DEGREES = list(range(1, 16))
# На 350 тыс. обучающих точек и двух признаках полином до 15-й степени не успевает
# переобучиться, поэтому переобучение и пользу регуляризации показываем ещё и на маленькой обучающей подвыборке
SMALL_N = 200
SMALL_DEGREE = 12
FULL_RIDGE_DEGREE = DEGREES[-1]

RIDGE_ALPHAS_SMALL = np.logspace(-8, 3, 23)
LASSO_ALPHAS_SMALL = np.logspace(-4, 1, 21)
RIDGE_ALPHAS_FULL = np.logspace(-8, 6, 15)

# Палитра: обучающая выборка — синий, тестовая — оранжевый, высота — одноцветная шкала
TRAIN_COLOR = "#2a78d6"
TEST_COLOR = "#eb6834"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
ALTITUDE_CMAP = LinearSegmentedColormap.from_list(
    "altitude", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "figure.constrained_layout.use": True,
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "lines.linewidth": 2,
    "lines.markersize": 5,
    "legend.frameon": False,
    "legend.labelcolor": INK_SECONDARY,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- данные

def load_data(path):
    df = pd.read_csv(path, header=None, names=["OSM_ID", "LONGITUDE", "LATITUDE", "ALTITUDE"])
    X = df[["LONGITUDE", "LATITUDE"]].to_numpy()
    y = df["ALTITUDE"].to_numpy()
    return df, X, y


def shuffle_indices(n, seed):
    """Случайная перестановка индексов 0..n-1 тасованием Фишера — Йетса."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    indices = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(u[i] * (i + 1))  # равновероятно из 0..i
        indices[i], indices[j] = indices[j], indices[i]
    return indices


def split_train_test(X, y, test_size=TEST_SIZE, seed=SEED):
    """Разбиение на обучающую и тестовую выборки (без train_test_split).

    Индексы объектов случайно перемешиваются, первые round(test_size·n) уходят
    в тестовую выборку, остальные — в обучающую.
    """
    n = len(X)
    indices = shuffle_indices(n, seed)
    n_test = int(round(n * test_size))
    test_idx, train_idx = indices[:n_test], indices[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# ---------------------------------------------------------------- модели и метрики

def score(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def poly_model(degree, regressor=None):
    """Полиномиальная регрессия: (lon, lat) -> все мономы степени <= degree -> регрессор.

    Координаты (~9.7° и ~57°) стандартизуются до возведения в степень, иначе 57**15
    делает матрицу признаков плохо обусловленной. Второй StandardScaler выравнивает
    масштаб мономов, чтобы штраф Ridge/Lasso действовал на все коэффициенты одинаково.

    Даже так число обусловленности мономов 15-й степени ~3e8. LinearRegression
    по умолчанию (tol=1e-6) отбрасывает сингулярные числа меньше 1e-6·σ_max и
    находит не МНК-решение, а решение пониженного ранга, поэтому tol уменьшен.
    """
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree, include_bias=False),
        StandardScaler(),
        regressor if regressor is not None else LinearRegression(tol=1e-12),
    )


def ridge(alpha):
    # SVD вместо решения нормальных уравнений: у X^T X число обусловленности ~1e17
    return Ridge(alpha=alpha, solver="svd")


def sweep(make_model, params, X_train, y_train, X_test, y_test):
    """Обучает модель для каждого значения параметра и собирает метрики на обеих выборках."""
    rows = []
    for p in params:
        model = make_model(p).fit(X_train, y_train)
        train = score(y_train, model.predict(X_train))
        test = score(y_test, model.predict(X_test))
        rows.append({
            "param": p,
            "train_R2": train["R2"], "test_R2": test["R2"],
            "train_RMSE": train["RMSE"], "test_RMSE": test["RMSE"],
            "test_MAE": test["MAE"],
            "nonzero_coef": int(np.count_nonzero(model[-1].coef_)),
        })
    return pd.DataFrame(rows)


def fmt_int(n):
    return f"{n:,}".replace(",", " ")


def print_table(res, param_name, param_fmt=None):
    res = res.rename(columns={"param": param_name})
    if param_fmt is not None:
        res[param_name] = res[param_name].map(param_fmt.format)
    print(res.to_string(index=False))


# ---------------------------------------------------------------- графики

def plot_train_test(ax, x, train, test, best_x=None, best_label=None, legend_loc="lower left"):
    ax.plot(x, train, color=TRAIN_COLOR, marker="o", label="обучающая")
    ax.plot(x, test, color=TEST_COLOR, marker="o", label="тестовая")
    if best_x is not None:
        ax.axvline(best_x, color=MUTED, ls="--", lw=1)
        at_right_edge = best_x == max(x)
        ax.annotate(best_label, xy=(best_x, 1), xycoords=("data", "axes fraction"),
                    xytext=(-4 if at_right_edge else 4, -4), textcoords="offset points",
                    ha="right" if at_right_edge else "left", va="top",
                    color=INK_SECONDARY, fontsize=9)
    ax.legend(loc=legend_loc)


def plot_degree_curves(res, title, path, r2_floor=None):
    best = res.loc[res["test_R2"].idxmax()]
    fig, (ax_r2, ax_rmse) = plt.subplots(1, 2, figsize=(11, 4))
    plot_train_test(ax_r2, res["param"], res["train_R2"], res["test_R2"],
                    best["param"], f"лучшая степень = {int(best['param'])}")
    ax_r2.set(xlabel="степень полинома", ylabel="R²", title="Коэффициент детерминации R²")
    if r2_floor is not None:
        ax_r2.set_ylim(r2_floor, 1.02)
        ax_r2.text(0.99, 0.02, f"значения R² < {r2_floor} обрезаны", transform=ax_r2.transAxes,
                   ha="right", va="bottom", color=MUTED, fontsize=8)
    plot_train_test(ax_rmse, res["param"], res["train_RMSE"], res["test_RMSE"], legend_loc="best")
    ax_rmse.set(xlabel="степень полинома", ylabel="RMSE, м", title="Среднеквадратичная ошибка")
    if r2_floor is not None:
        ax_rmse.set_yscale("log")
    for ax in (ax_r2, ax_rmse):
        ax.set_xticks(res["param"])
    fig.suptitle(title, color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_alpha_curves(ax, res, title, no_reg_test_r2, r2_floor=None):
    #R² от α; пунктиром — R² на тесте той же модели без регуляризации
    best = res.loc[res["test_R2"].idxmax()]
    plot_train_test(ax, res["param"], res["train_R2"], res["test_R2"],
                    best["param"], f"α = {best['param']:.2g}")
    ax.set_xscale("log")
    ax.set(xlabel="коэффициент регуляризации α", ylabel="R²", title=title)
    if r2_floor is not None:
        ax.set_ylim(r2_floor, 1.02)
    if r2_floor is None or no_reg_test_r2 >= r2_floor:
        ax.axhline(no_reg_test_r2, color=MUTED, ls=":", lw=1.2)
        ax.annotate(f"без регуляризации: {no_reg_test_r2:.3f}", xy=(1, no_reg_test_r2),
                    xycoords=("axes fraction", "data"), xytext=(-2, 4), textcoords="offset points",
                    ha="right", va="bottom", color=MUTED, fontsize=8)


def plot_data_map(df, path):
    fig, ax = plt.subplots(figsize=(7, 6.5))
    sc = ax.scatter(df["LONGITUDE"], df["LATITUDE"], c=df["ALTITUDE"], s=0.2,
                    cmap=ALTITUDE_CMAP, rasterized=True)
    fig.colorbar(sc, ax=ax, label="высота, м")
    ax.set(xlabel="долгота", ylabel="широта",
           title=f"Точки дорожной сети Северной Ютландии (n = {fmt_int(len(df))})")
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def plot_pred_vs_true(y_test, preds, path):
    fig, axes = plt.subplots(1, len(preds), figsize=(5.5 * len(preds), 5), sharey=True)
    lim = (min(y_test.min(), 0), y_test.max())
    for ax, (name, pred) in zip(axes, preds.items()):
        ax.hexbin(y_test, np.clip(pred, *lim), gridsize=70, bins="log", cmap=ALTITUDE_CMAP,
                  mincnt=1, extent=(*lim, *lim))
        ax.plot(lim, lim, color=TEST_COLOR, lw=1.5, label="y = ŷ")
        ax.set(xlim=lim, ylim=lim, xlabel="истинная высота, м", title=name)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("предсказанная высота, м")
    fig.suptitle("Предсказание против истины на тестовой выборке (цвет — число точек, лог. шкала)",
                 color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_maps(X_test, panels, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5), sharey=True)
    vmin, vmax = np.percentile(panels["Истинная высота"], [1, 99])
    for ax, (name, values) in zip(axes, panels.items()):
        sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=values, s=0.3, cmap=ALTITUDE_CMAP,
                        vmin=vmin, vmax=vmax, rasterized=True)
        ax.set(xlabel="долгота", title=name)
        ax.grid(False)
    axes[0].set_ylabel("широта")
    fig.colorbar(sc, ax=axes, label="высота, м", shrink=0.9)
    fig.suptitle("Рельеф на тестовой выборке: истина и предсказания", color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- эксперимент

def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main():
    PLOTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    section("1. Данные и разбиение на обучающую/тестовую выборки")
    df, X, y = load_data(DATA_PATH)
    print(f"Объектов: {len(df)}, признаки: LONGITUDE, LATITUDE; целевая переменная: ALTITUDE")
    print(df[["LONGITUDE", "LATITUDE", "ALTITUDE"]].describe().T)
    plot_data_map(df, PLOTS_DIR / "01_data_map.png")

    X_train, X_test, y_train, y_test = split_train_test(X, y)
    print(f"\nОбучающая: {len(X_train)} ({len(X_train) / len(X):.0%}), "
          f"тестовая: {len(X_test)} ({len(X_test) / len(X):.0%})")
    print(f"Средняя высота: обучающая {y_train.mean():.2f} м, тестовая {y_test.mean():.2f} м; "
          f"СКО: {y_train.std():.2f} / {y_test.std():.2f} м")

    section("2–3. Линейная регрессия: обучение и проверка точности")
    linear = LinearRegression().fit(X_train, y_train)
    lin_train = score(y_train, linear.predict(X_train))
    lin_test = score(y_test, linear.predict(X_test))
    print(f"ALTITUDE = {linear.intercept_:.2f} "
          f"{linear.coef_[0]:+.3f}·LONGITUDE {linear.coef_[1]:+.3f}·LATITUDE")
    print(pd.DataFrame({"обучающая": lin_train, "тестовая": lin_test}).T)

    section("4а. Полиномиальная регрессия на полной обучающей выборке")
    poly_full = sweep(poly_model, DEGREES, X_train, y_train, X_test, y_test)
    print_table(poly_full.drop(columns="nonzero_coef"), "degree")
    best_degree = int(poly_full.loc[poly_full["test_R2"].idxmax(), "param"])
    print(f"Лучшая степень по тестовой выборке: {best_degree}")
    plot_degree_curves(poly_full, f"Полиномиальная регрессия, обучение на {fmt_int(len(X_train))} точках",
                       PLOTS_DIR / "02_poly_degree_full.png")

    section(f"4б. Полиномиальная регрессия на подвыборке из {SMALL_N} обучающих точек")
    rng = np.random.default_rng(SEED)
    small_idx = rng.choice(len(X_train), size=SMALL_N, replace=False)
    X_small, y_small = X_train[small_idx], y_train[small_idx]
    poly_small = sweep(poly_model, DEGREES, X_small, y_small, X_test, y_test)
    print_table(poly_small.drop(columns="nonzero_coef"), "degree")
    plot_degree_curves(poly_small, f"Полиномиальная регрессия, обучение на {SMALL_N} точках "
                       f"(тест — те же {fmt_int(len(X_test))} точек)",
                       PLOTS_DIR / "03_poly_degree_small.png", r2_floor=-1)

    section(f"5а. Регуляризация: полином степени {SMALL_DEGREE}, {SMALL_N} обучающих точек")
    ridge_small = sweep(lambda a: poly_model(SMALL_DEGREE, ridge(a)), RIDGE_ALPHAS_SMALL,
                        X_small, y_small, X_test, y_test)
    # При малых α координатный спуск Lasso сходится медленно — это ожидаемо и на
    # выбор α не влияет, поэтому предупреждения о сходимости скрыты
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        lasso_small = sweep(lambda a: poly_model(SMALL_DEGREE, Lasso(alpha=a, max_iter=100_000)),
                            LASSO_ALPHAS_SMALL, X_small, y_small, X_test, y_test)
    n_features = poly_model(SMALL_DEGREE).fit(X_small, y_small)[1].n_output_features_
    print(f"Ridge (признаков-мономов: {n_features}):")
    print_table(ridge_small, "alpha", "{:.1e}")
    print("\nLasso:")
    print_table(lasso_small, "alpha", "{:.1e}")

    no_reg_small = poly_small.loc[poly_small["param"] == SMALL_DEGREE].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    plot_alpha_curves(axes[0], ridge_small, "Ridge (L2)", no_reg_small["test_R2"], r2_floor=-1)
    plot_alpha_curves(axes[1], lasso_small, "Lasso (L1)", no_reg_small["test_R2"], r2_floor=-1)
    fig.suptitle(f"Регуляризация полинома степени {SMALL_DEGREE}, обучение на {SMALL_N} точках\n"
                 f"без регуляризации R² на тесте = {no_reg_small['test_R2']:.1f} (за пределами оси)",
                 color=INK, fontsize=12)
    fig.savefig(PLOTS_DIR / "04_regularization_small.png")
    plt.close(fig)

    section(f"5б. Ridge на полной обучающей выборке, полином степени {FULL_RIDGE_DEGREE}")
    ridge_full = sweep(lambda a: poly_model(FULL_RIDGE_DEGREE, ridge(a)), RIDGE_ALPHAS_FULL,
                       X_train, y_train, X_test, y_test)
    print_table(ridge_full.drop(columns="nonzero_coef"), "alpha", "{:.1e}")
    no_reg_full = poly_full.loc[poly_full["param"] == FULL_RIDGE_DEGREE].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    plot_alpha_curves(ax, ridge_full, f"Ridge, полином степени {FULL_RIDGE_DEGREE}, "
                      f"обучение на {fmt_int(len(X_train))} точках", no_reg_full["test_R2"])
    ax.set_ylim(0, 0.68)  # запас сверху, чтобы подпись α не легла на кривые
    ax.text(0.02, 0.18, "кривые обучающей и тестовой\nвыборок практически совпадают",
            transform=ax.transAxes, color=MUTED, fontsize=8)
    fig.savefig(PLOTS_DIR / "05_ridge_full.png")
    plt.close(fig)

    section("Итог")
    best_poly = poly_model(best_degree).fit(X_train, y_train)
    poly_pred = best_poly.predict(X_test)
    lin_pred = linear.predict(X_test)

    def best_row(res):
        return res.loc[res["test_R2"].idxmax()]

    summary = pd.DataFrame([
        ("Линейная регрессия", "все", "—", lin_train["R2"], lin_test["R2"], lin_test["RMSE"], lin_test["MAE"]),
        *[(name, n, param, r["train_R2"], r["test_R2"], r["test_RMSE"], r["test_MAE"])
          for name, n, param, r in [
              ("Полином", "все", f"степень {best_degree}", best_row(poly_full)),
              (f"Ridge, степень {FULL_RIDGE_DEGREE}", "все",
               f"α = {best_row(ridge_full)['param']:.2g}", best_row(ridge_full)),
              (f"Полином степени {SMALL_DEGREE}", SMALL_N, "без регуляризации", no_reg_small),
              (f"Ridge, степень {SMALL_DEGREE}", SMALL_N,
               f"α = {best_row(ridge_small)['param']:.2g}", best_row(ridge_small)),
              (f"Lasso, степень {SMALL_DEGREE}", SMALL_N,
               f"α = {best_row(lasso_small)['param']:.2g}", best_row(lasso_small)),
          ]],
    ], columns=["модель", "обуч. точек", "параметры", "R² обуч.", "R² тест", "RMSE тест, м", "MAE тест, м"])
    print(summary.to_string(index=False))

    plot_pred_vs_true(y_test, {"Линейная регрессия": lin_pred,
                               f"Полином степени {best_degree}": poly_pred},
                      PLOTS_DIR / "06_pred_vs_true.png")
    plot_maps(X_test, {"Истинная высота": y_test,
                       "Линейная регрессия": lin_pred,
                       f"Полином степени {best_degree}": poly_pred},
              PLOTS_DIR / "07_maps.png")
    print(f"\nГрафики сохранены в {PLOTS_DIR}")


if __name__ == "__main__":
    main()
