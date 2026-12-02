# Лабораторная работа №4. Основы нейронных сетей. Вариант 14 — Dataset for Sensorless Drive Diagnosis, UCI Machine Learning Repository

import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Sensorless_drive_diagnosis.txt"
PLOTS_DIR = ROOT / "plots"

SEED = 42
VAL_SIZE = 0.2
TEST_SIZE = 0.2
N_JOBS = 8

SEEDS = list(range(5))
PERCEPTRON_ETA0 = np.logspace(-5, 1, 13)
PERCEPTRON_PENALTIES = ["l2", "l1", "elasticnet"]
PERCEPTRON_ALPHAS = np.logspace(-7, -1, 13)

MLP_HIDDEN = (100,)
MLP_MAX_ITER = 200  # одинаковый бюджет эпох для всех оптимизаторов
MLP_SOLVERS = ["sgd", "adam"]  # lbfgs коэффициент обучения не использует — обучаем отдельно
MLP_LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
MLP_ALPHAS = np.logspace(-6, 1, 8)

# Палитра: обучающая выборка — синий, валидационная — оранжевый; категории — по порядку
TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
LR_RAMP = ["#86b6ef", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#0d366b"]
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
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
    "axes.axisbelow": True,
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
    data = np.loadtxt(path)
    return data[:, :-1], data[:, -1].astype(int)


def split_train_val_test(X, y, val_size=VAL_SIZE, test_size=TEST_SIZE, seed=SEED):
    """Стратифицированное разбиение на обучающую, валидационную и тестовую выборки.

    Объекты каждого класса перемешиваются, и от них отрезаются доли под тестовую и
    валидационную выборки, остальное идёт в обучающую — так пропорции классов во всех
    трёх частях совпадают с исходными. В конце части перемешиваются, чтобы классы не
    шли блоками.
    """
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        n_test = int(round(len(idx) * test_size))
        n_val = int(round(len(idx) * val_size))
        parts["test"].append(idx[:n_test])
        parts["val"].append(idx[n_test:n_test + n_val])
        parts["train"].append(idx[n_test + n_val:])
    result = []
    for name in ("train", "val", "test"):
        idx = rng.permutation(np.concatenate(parts[name]))
        result += [X[idx], y[idx]]
    return result


def scale(scaler, X_train, *others):
    """Обучает масштабирование только на обучающей выборке и применяет его ко всем."""
    if scaler is None:
        return (X_train, *others)
    return (scaler.fit_transform(X_train), *(scaler.transform(X) for X in others))


# ---------------------------------------------------------------- обучение

def fit_eval(model, X_train, y_train, X_val, y_val):
    """Обучает модель и возвращает точность на обучающей и валидационной выборках."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    return {
        "train_acc": model.score(X_train, y_train),
        "val_acc": model.score(X_val, y_val),
        "n_iter": model.n_iter_,
        # True — обучение остановилось само (потери перестали убывать), а не по лимиту эпох
        "stopped_by_tol": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "fit_time": time.perf_counter() - start,
        "loss_curve": getattr(model, "loss_curve_", None),
    }


def fit_model(model, X, y):
    return model.fit(X, y)


def run_parallel(jobs):
    """jobs — список пар (модель, (X_train, y_train, X_val, y_val))."""
    return Parallel(n_jobs=N_JOBS)(delayed(fit_eval)(model, *data) for model, data in jobs)


def perceptron_sweep(configs, data):
    """Обучает Perceptron для каждой конфигурации с SEEDS и усредняет точность."""
    jobs = [(Perceptron(random_state=seed, **cfg), data) for cfg in configs for seed in SEEDS]
    results = run_parallel(jobs)
    k = len(SEEDS)
    rows = []
    for i, cfg in enumerate(configs):
        chunk = results[i * k:(i + 1) * k]
        val = [r["val_acc"] for r in chunk]
        rows.append({**cfg,
                     "train_acc": np.mean([r["train_acc"] for r in chunk]),
                     "val_acc": np.mean(val), "val_std": np.std(val),
                     "n_iter": np.mean([r["n_iter"] for r in chunk])})
    return pd.DataFrame(rows)


def mlp(**params):
    return MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER, random_state=SEED, **params)


def results_frame(configs, results):
    return pd.DataFrame([{**cfg, **{k: v for k, v in r.items() if k != "loss_curve"}}
                         for cfg, r in zip(configs, results)])


def test_scores(model, X_test, y_test):
    pred = model.predict(X_test)
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro"), pred


def describe(cfg):
    """Параметры модели строкой: 'solver = sgd, learning_rate_init = 0.1, alpha = 0.01'."""
    return ", ".join(f"{k} = {v:g}" if isinstance(v, float) else f"{k} = {v}" for k, v in cfg.items())


def print_table(df):
    """Печать таблицы; коэффициенты (eta0, alpha, learning_rate_init) — в экспоненциальной записи."""
    df = df.copy()
    for col in ("eta0", "alpha", "learning_rate_init"):
        if col in df:
            df[col] = df[col].map(lambda v: "—" if pd.isna(v) else f"{v:.0e}")
    print(df.to_string(index=False))


# ---------------------------------------------------------------- графики

def plot_feature_scales(X, path):
    std = X.std(axis=0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(np.arange(1, len(std) + 1), std, color=TRAIN_COLOR, width=0.7)
    ax.set_yscale("log")
    ax.axhline(1, color=VAL_COLOR, lw=1.5, ls="--")
    ax.annotate("после StandardScaler СКО каждого признака = 1", xy=(0, 1),
                xycoords=("axes fraction", "data"), xytext=(4, 4), textcoords="offset points",
                ha="left", va="bottom", color=INK_SECONDARY, fontsize=9)
    ax.set(xlabel="номер признака", ylabel="СКО (лог. шкала)", xlim=(0.3, len(std) + 0.7),
           title="Разброс признаков до масштабирования: от 10⁻⁵ до 10¹")
    ax.set_xticks(np.arange(1, len(std) + 1, 2))
    fig.savefig(path)
    plt.close(fig)


def plot_scaling(perc, mlp_res, path):
    names = list(perc)
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for offset, label, values, err, color in [
        (-w / 2, "Perceptron (среднее по 5 запускам)", [perc[n]["val_acc"] for n in names],
         [perc[n]["val_std"] for n in names], SERIES_COLORS[0]),
        (w / 2, "MLPClassifier", [mlp_res[n]["val_acc"] for n in names], None, SERIES_COLORS[1]),
    ]:
        bars = ax.bar(x + offset, values, w * 0.94, yerr=err, color=color, label=label,
                      error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 3})
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, color=INK_SECONDARY, fontsize=9)
    ax.set_xticks(x, names)
    ax.set(ylabel="точность на валидационной выборке", ylim=(0, 1.22),
           title="Влияние масштабирования признаков (параметры моделей по умолчанию)")
    ax.legend(loc="upper left", ncols=2)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def plot_curve_band(ax, x, df, color, label, std_col="val_std", acc_col="val_acc"):
    """Линия средней точности и полоса ± СКО по запускам (если std_col задан)."""
    ax.plot(x, df[acc_col], color=color, marker="o", label=label)
    if std_col is not None:
        ax.fill_between(x, df[acc_col] - df[std_col], df[acc_col] + df[std_col], color=color, alpha=0.15, lw=0)


def mark_best(ax, x, label):
    ax.axvline(x, color=MUTED, ls="--", lw=1)
    ax.annotate(label, xy=(x, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                textcoords="offset points", va="top", color=INK_SECONDARY, fontsize=9)


def plot_perceptron_eta0(res, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (penalty, alpha), color in zip([(None, None), ("l2", 1e-4)], SERIES_COLORS):
        sub = res[res["penalty"].isna()] if penalty is None else res[res["penalty"] == penalty]
        label = "без регуляризации" if penalty is None else f"L2, α = {alpha:g}"
        plot_curve_band(ax, sub["eta0"], sub, color, label)
    ax.set_xscale("log")
    ax.set(xlabel="коэффициент обучения eta0", ylabel="точность на валидационной выборке",
           title="Perceptron: точность от коэффициента обучения (среднее ± СКО по 5 запускам)")
    ax.legend(loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def plot_perceptron_alpha(res, no_reg, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, acc_col, title in [(axes[0], "train_acc", "обучающая выборка"),
                               (axes[1], "val_acc", "валидационная выборка")]:
        for penalty, color in zip(PERCEPTRON_PENALTIES, SERIES_COLORS):
            sub = res[res["penalty"] == penalty]
            plot_curve_band(ax, sub["alpha"], sub, color, penalty.upper() if penalty != "elasticnet"
                            else "Elastic Net", std_col="val_std" if acc_col == "val_acc" else None,
                            acc_col=acc_col)
        ax.axhline(no_reg[acc_col], color=MUTED, ls=":", lw=1.5,
                   label=f"без регуляризации ({no_reg[acc_col]:.3f})")
        ax.set_xscale("log")
        ax.set(xlabel="коэффициент регуляризации α", title=title)
    best = res.loc[res["val_acc"].idxmax()]
    mark_best(axes[1], best["alpha"], f"{best['penalty'].upper()}, α = {best['alpha']:.1g}")
    axes[0].set_ylabel("точность")
    axes[0].legend(loc="lower left")
    fig.suptitle("Perceptron: тип и коэффициент регуляризации (eta0 = 1, среднее по 5 запускам)",
                 color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_mlp_solver_lr(res, lbfgs, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, acc_col, title in [(axes[0], "train_acc", "обучающая выборка"),
                               (axes[1], "val_acc", "валидационная выборка")]:
        for solver, color in zip(MLP_SOLVERS, SERIES_COLORS):
            sub = res[res["solver"] == solver]
            ax.plot(sub["learning_rate_init"], sub[acc_col], color=color, marker="o", label=solver)
        ax.axhline(lbfgs[acc_col], color=SERIES_COLORS[2], ls="--", lw=1.5, label="lbfgs (без коэф. обучения)")
        ax.set_xscale("log")
        ax.set(xlabel="коэффициент обучения learning_rate_init", ylabel="точность", title=title)
    best = res.loc[res["val_acc"].idxmax()]
    mark_best(axes[1], best["learning_rate_init"], f"{best['solver']}, lr = {best['learning_rate_init']:g}")
    axes[0].legend(loc="lower right")
    fig.suptitle(f"MLPClassifier: оптимизатор и коэффициент обучения "
                 f"(слой {MLP_HIDDEN[0]} нейронов, до {MLP_MAX_ITER} эпох)", color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_mlp_loss_curves(curves, path):
    fig, axes = plt.subplots(1, len(MLP_SOLVERS), figsize=(12, 4.2), sharey=True)
    for ax, solver in zip(axes, MLP_SOLVERS):
        for lr, color in zip(MLP_LEARNING_RATES, LR_RAMP):
            ax.plot(np.arange(1, len(curves[solver, lr]) + 1), curves[solver, lr], color=color,
                    lw=1.6, label=f"{lr:g}")
        ax.set_yscale("log")
        ax.set(xlabel="эпоха", title=f"solver = {solver}")
    axes[0].set_ylabel("функция потерь на обучающей выборке")
    axes[-1].legend(title="learning_rate_init", loc="upper right", ncols=2, fontsize=8, title_fontsize=8)
    fig.suptitle("MLPClassifier: кривые обучения при разных коэффициентах обучения", color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_mlp_alpha(res, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(res["alpha"], res["train_acc"], color=TRAIN_COLOR, marker="o", label="обучающая")
    ax.plot(res["alpha"], res["val_acc"], color=VAL_COLOR, marker="o", label="валидационная")
    best = res.loc[res["val_acc"].idxmax()]
    mark_best(ax, best["alpha"], f"α = {best['alpha']:g}")
    ax.set_xscale("log")
    ax.set(xlabel="коэффициент L2-регуляризации α", ylabel="точность", title=title)
    ax.legend(loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(y_test, preds, path):
    labels = np.unique(y_test)
    fig, axes = plt.subplots(1, len(preds), figsize=(6.2 * len(preds), 5.6))
    for ax, (name, pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y_test, pred, labels=labels)
        ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=cm.sum(axis=1).max())
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    dark = cm[i, j] > 0.55 * cm.sum(axis=1).max()
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="#ffffff" if dark else INK)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set(xlabel="предсказанный класс", ylabel="истинный класс", title=name)
        ax.grid(False)
    fig.suptitle("Матрицы ошибок на тестовой выборке", color=INK, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- эксперимент

def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def main():
    PLOTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    started = time.perf_counter()

    section("1. Данные и разбиение на обучающую/валидационную/тестовую выборки")
    X, y = load_data(DATA_PATH)
    counts = np.bincount(y)[1:]
    print(f"Объектов: {len(X)}, признаков: {X.shape[1]}, классов: {len(counts)}; "
          f"объектов в классе: от {counts.min()} до {counts.max()}")
    X_train, y_train, X_val, y_val, X_test, y_test = split_train_val_test(X, y)
    for name, part in [("обучающая", y_train), ("валидационная", y_val), ("тестовая", y_test)]:
        per_class = np.bincount(part)[1:]
        print(f"{name:>13}: {len(part):6d} ({len(part) / len(y):.0%}), "
              f"на класс {per_class.min()}–{per_class.max()}")
    plot_feature_scales(X_train, PLOTS_DIR / "01_feature_scales.png")

    section("2. Масштабирование признаков")
    scalers = {
        "без масштабирования": None,
        "StandardScaler": StandardScaler(),
        "QuantileTransformer": QuantileTransformer(output_distribution="normal", random_state=SEED),
    }
    scaled = {name: scale(scaler, X_train, X_val, X_test) for name, scaler in scalers.items()}
    perc_scaling = {name: perceptron_sweep([{}], (Xs[0], y_train, Xs[1], y_val)).iloc[0]
                    for name, Xs in scaled.items()}
    mlp_scaling = dict(zip(scalers, run_parallel(
        [(mlp(), (Xs[0], y_train, Xs[1], y_val)) for Xs in scaled.values()])))
    scaling_table = pd.DataFrame({
        "Perceptron, val": {n: r["val_acc"] for n, r in perc_scaling.items()},
        "Perceptron, СКО": {n: r["val_std"] for n, r in perc_scaling.items()},
        "MLP, train": {n: r["train_acc"] for n, r in mlp_scaling.items()},
        "MLP, val": {n: r["val_acc"] for n, r in mlp_scaling.items()},
        "MLP, эпох": {n: r["n_iter"] for n, r in mlp_scaling.items()},
        "MLP, с": {n: r["fit_time"] for n, r in mlp_scaling.items()},
    })
    print(scaling_table)
    plot_scaling(perc_scaling, mlp_scaling, PLOTS_DIR / "02_scaling.png")
    # Масштабирование выбираем по средней точности обеих моделей на валидационной выборке
    scaler_name = (scaling_table["Perceptron, val"] + scaling_table["MLP, val"]).idxmax()
    X_train_s, X_val_s, X_test_s = scaled[scaler_name]
    data = (X_train_s, y_train, X_val_s, y_val)
    print(f"Дальше используется: {scaler_name}")

    section("3а. Perceptron: коэффициент обучения eta0")
    eta_configs = [{"penalty": None, "eta0": e} for e in PERCEPTRON_ETA0] + \
                  [{"penalty": "l2", "alpha": 1e-4, "eta0": e} for e in PERCEPTRON_ETA0]
    perc_eta = perceptron_sweep(eta_configs, data)
    print_table(perc_eta)
    plot_perceptron_eta0(perc_eta, PLOTS_DIR / "03_perceptron_eta0.png")

    section("3б. Perceptron: тип и коэффициент регуляризации (eta0 = 1)")
    alpha_configs = [{"penalty": None, "eta0": 1.0}] + \
                    [{"penalty": p, "alpha": a, "eta0": 1.0} for p in PERCEPTRON_PENALTIES for a in PERCEPTRON_ALPHAS]
    perc_alpha = perceptron_sweep(alpha_configs, data)
    print_table(perc_alpha)
    perc_no_reg = perc_alpha[perc_alpha["penalty"].isna()].iloc[0]
    plot_perceptron_alpha(perc_alpha[perc_alpha["penalty"].notna()], perc_no_reg,
                          PLOTS_DIR / "04_perceptron_alpha.png")

    perc_all = pd.concat([perc_eta, perc_alpha], ignore_index=True)
    best_perc = perc_all.loc[perc_all["val_acc"].idxmax()]
    best_perc_cfg = {"penalty": best_perc["penalty"] if pd.notna(best_perc["penalty"]) else None,
                     **{k: float(best_perc[k]) for k in ("alpha", "eta0") if pd.notna(best_perc[k])}}
    print(f"\nЛучший Perceptron на валидации: {describe(best_perc_cfg)}; "
          f"точность {best_perc['val_acc']:.4f} ± {best_perc['val_std']:.4f}")

    section("4а. MLPClassifier: оптимизатор и коэффициент обучения")
    lr_configs = [{"solver": s, "learning_rate_init": lr} for s in MLP_SOLVERS for lr in MLP_LEARNING_RATES]
    lr_results = run_parallel([(mlp(**cfg), data) for cfg in lr_configs + [{"solver": "lbfgs"}]])
    mlp_lr = results_frame(lr_configs, lr_results[:-1])
    mlp_lbfgs = pd.Series({k: v for k, v in lr_results[-1].items() if k != "loss_curve"})
    print_table(mlp_lr)
    print("\nlbfgs:", mlp_lbfgs[["train_acc", "val_acc", "n_iter", "stopped_by_tol", "fit_time"]].to_dict())
    plot_mlp_solver_lr(mlp_lr, mlp_lbfgs, PLOTS_DIR / "05_mlp_solver_lr.png")
    plot_mlp_loss_curves({(c["solver"], c["learning_rate_init"]): r["loss_curve"]
                          for c, r in zip(lr_configs, lr_results)}, PLOTS_DIR / "06_mlp_loss_curves.png")

    best_lr_row = mlp_lr.loc[mlp_lr["val_acc"].idxmax()]
    if mlp_lbfgs["val_acc"] > best_lr_row["val_acc"]:
        best_opt = {"solver": "lbfgs"}
    else:
        best_opt = {"solver": best_lr_row["solver"], "learning_rate_init": float(best_lr_row["learning_rate_init"])}
    print(f"Лучший оптимизатор на валидации: {describe(best_opt)}")

    section("4б. MLPClassifier: коэффициент L2-регуляризации alpha")
    alpha_cfgs = [{**best_opt, "alpha": a} for a in MLP_ALPHAS]
    mlp_alpha = results_frame(alpha_cfgs, run_parallel([(mlp(**cfg), data) for cfg in alpha_cfgs]))
    print_table(mlp_alpha)
    plot_mlp_alpha(mlp_alpha, f"MLPClassifier: регуляризация ({describe(best_opt)})",
                   PLOTS_DIR / "07_mlp_alpha.png")
    best_mlp_cfg = {**best_opt, "alpha": float(mlp_alpha.loc[mlp_alpha["val_acc"].idxmax(), "alpha"])}
    print(f"Лучший MLP на валидации: {describe(best_mlp_cfg)}")

    section("5. Проверка на тестовой выборке (среднее и СКО по 5 запускам с разными random_state)")
    final = {
        "Perceptron, по умолчанию": [Perceptron(random_state=s) for s in SEEDS],
        "Perceptron, подобранный": [Perceptron(random_state=s, **best_perc_cfg) for s in SEEDS],
        "MLP, по умолчанию": [MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER, random_state=s)
                              for s in SEEDS],
        "MLP, подобранный": [MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER, random_state=s,
                                           **best_mlp_cfg) for s in SEEDS],
    }
    fitted = Parallel(n_jobs=N_JOBS)(delayed(fit_model)(m, X_train_s, y_train)
                                     for models in final.values() for m in models)
    rows, preds, i = [], {}, 0
    for name, models in final.items():
        scores = [test_scores(m, X_test_s, y_test) for m in fitted[i:i + len(models)]]
        i += len(models)
        acc = [s[0] for s in scores]
        rows.append({"модель": name, "test accuracy": np.mean(acc), "СКО": np.std(acc),
                     "min": np.min(acc), "max": np.max(acc),
                     "ошибок (среднее)": np.mean([(1 - a) * len(y_test) for a in acc]),
                     "test macro-F1": np.mean([s[1] for s in scores])})
        preds[name] = scores[0][2]
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    for name in ("Perceptron, подобранный", "MLP, подобранный"):
        print(f"\n{name} (random_state = {SEEDS[0]}):\n{classification_report(y_test, preds[name], digits=4)}")
    plot_confusion(y_test, {f"Perceptron ({describe(best_perc_cfg)})": preds["Perceptron, подобранный"],
                            f"MLPClassifier ({describe(best_mlp_cfg)})": preds["MLP, подобранный"]},
                   PLOTS_DIR / "08_confusion.png")

    print(f"\nГрафики сохранены в {PLOTS_DIR}; время работы {time.perf_counter() - started:.0f} с")


if __name__ == "__main__":
    main()
