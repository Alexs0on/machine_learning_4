"""Лабораторная №5, вариант 14. Кластеризация Dresses_Attribute_Sales."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from threadpoolctl import threadpool_limits


BASE = Path(__file__).resolve().parent
SEED = 42
K_VALUES = range(2, 9)
MIN_SHARE = 0.05
METHODS = ("KMeans", "Agglomerative", "BIRCH")
COLORS = ("#2563A6", "#BA4E1D", "#16826A")
ALIASES = {
    "Season": {"automn": "autumn"},
    "Size": {"small": "s"},
    "SleeveLength": {
        "sleevless": "sleeveless", "sleeevless": "sleeveless",
        "sleveless": "sleeveless", "thressqatar": "threequarter",
        "threequater": "threequarter", "cap-sleeves": "capsleeves",
        "half": "halfsleeve",
    },
    "FabricType": {"shiffon": "chiffon", "shafoon": "chiffon"},
    "Material": {"polyster": "polyester"},
}


@dataclass(frozen=True)
class Configuration:
    method: str
    k: int
    setting: str | float


def load_data():
    attributes = pd.read_csv(BASE / "data/dresses_attributes.csv")
    sales = pd.read_csv(BASE / "data/dress_sales.csv")
    # Последний столбец по порядку наблюдений в исходной таблице.
    last_sales = pd.to_numeric(sales.iloc[:, -1], errors="coerce")
    last_by_dress = last_sales.groupby(sales["Dress_ID"]).median()

    features = attributes.drop(columns=["Dress_ID", "Recommendation"])
    categorical = features.columns.drop("Rating").tolist()
    for name in categorical:
        features[name] = (
            features[name].str.strip().str.lower()
            .replace(ALIASES.get(name, {})).replace("", np.nan).astype(object)
        )
        features[name] = features[name].where(features[name].notna(), np.nan)

    preprocess = ColumnTransformer(
        [
            ("rating", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), ["Rating"]),
            ("categories", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="__missing__"),
                OneHotEncoder(sparse_output=False),
            ), categorical),
        ],
        transformer_weights={"categories": 1 / np.sqrt(2)},
    )
    X = preprocess.fit_transform(features)
    return attributes, features, X, attributes["Dress_ID"].map(last_by_dress)


def fit_labels(config, X):
    if config.method == "KMeans":
        return KMeans(
            n_clusters=config.k, init=config.setting, n_init=30, random_state=SEED,
        ).fit_predict(X)
    if config.method == "Agglomerative":
        return AgglomerativeClustering(
            n_clusters=config.k, linkage=config.setting,
        ).fit_predict(X)
    # BIRCH строит подкластерное дерево, затем объединяет его листья.
    tree = Birch(threshold=config.setting, n_clusters=None).fit(X)
    if len(tree.subcluster_centers_) < config.k:
        return None
    tree.set_params(n_clusters=config.k).partial_fit()
    return tree.predict(X)


def configurations():
    for k in K_VALUES:
        yield Configuration("KMeans", k, "k-means++")
        for linkage in ("ward", "average", "complete"):
            yield Configuration("Agglomerative", k, linkage)
        for threshold in (0.65, 0.85, 1.05, 1.25):
            yield Configuration("BIRCH", k, threshold)


def compare(X):
    distances = euclidean_distances(X)
    np.fill_diagonal(distances, 0)
    trials = []
    partitions = {}
    for config in configurations():
        labels = fit_labels(config, X)
        sizes = [] if labels is None else np.unique(labels, return_counts=True)[1]
        usable = len(sizes) == config.k
        silhouette = silhouette_score(distances, labels, metric="precomputed") if usable else np.nan
        trials.append({
            "method": config.method, "k": config.k, "setting": config.setting,
            "n_clusters": len(sizes), "min_size": min(sizes, default=0),
            "silhouette": silhouette,
            "eligible": usable and min(sizes) >= MIN_SHARE * len(X),
        })
        if usable:
            partitions[config] = labels
    return pd.DataFrame(trials), partitions


def stability(config, reference, X, dress_ids):
    """ARI на общих объектах после удаления 20% идентификаторов."""
    rng = np.random.default_rng(SEED)
    ids = np.unique(dress_ids)
    scores = []
    for _ in range(15):
        sample_ids = rng.choice(ids, size=int(0.8 * len(ids)), replace=False)
        rows = np.flatnonzero(np.isin(dress_ids, sample_ids))
        # Перемешивание меняет порядок построения дерева BIRCH.
        rng.shuffle(rows)
        labels = fit_labels(config, X[rows])
        if labels is not None and np.unique(labels).size == config.k:
            scores.append(adjusted_rand_score(reference[rows], labels))
    return np.mean(scores) if scores else np.nan, len(scores)


def choose_models(trials, partitions, X, attributes):
    best = []
    for method in METHODS:
        valid = trials.loc[trials["eligible"] & trials["method"].eq(method)]
        row = valid.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
        config = Configuration(row["method"], int(row["k"]), row["setting"])
        labels = partitions[config]
        rec = attributes["Recommendation"]
        stable_ari, n_valid = stability(config, labels, X, attributes["Dress_ID"])
        best.append({
            **row.to_dict(),
            "stability_ari": stable_ari, "valid_repeats": n_valid,
            "recommendation_ari": adjusted_rand_score(rec, labels),
            "recommendation_nmi": normalized_mutual_info_score(rec, labels),
        })
    return pd.DataFrame(best).sort_values("silhouette", ascending=False).reset_index(drop=True)


def save_figure(fig, name):
    fig.savefig(BASE / "plots" / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_search(trials):
    fig, ax = plt.subplots(figsize=(8.6, 3.6), layout="constrained")
    for method, color in zip(METHODS, COLORS):
        rows = trials[trials["method"].eq(method)]
        rejected = rows.loc[~rows["eligible"] & rows["silhouette"].notna()]
        ax.scatter(rejected["k"], rejected["silhouette"], color=color, alpha=0.45, marker="x")
        best_by_k = rows[rows["eligible"]].groupby("k")["silhouette"].max()
        ax.plot(list(K_VALUES), best_by_k.reindex(K_VALUES), "o-", color=color, label=method)
    ax.set(
        xlabel="Число кластеров k", ylabel="Коэффициент силуэта", xticks=list(K_VALUES),
        title="Лучший допустимый результат при каждом k",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.scatter([], [], color="#555555", marker="x", label="Кластер < 5%")
    ax.legend(frameon=False, fontsize=9, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.33))
    save_figure(fig, "01_model_comparison.png")


def plot_partitions(X, best, partitions):
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    fractions = pca.explained_variance_ratio_ * 100
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(axes, best.itertuples()):
        labels = partitions[Configuration(row.method, row.k, row.setting)]
        for cluster in np.unique(labels):
            mask = labels == cluster
            ax.scatter(*coords[mask].T, color=plt.get_cmap("tab10")(int(cluster)),
                       s=13, alpha=0.68, linewidths=0, label=str(cluster + 1))
        ax.set_title(f"{row.method}  ·  k = {row.k}")
        ax.set_xlabel(f"PC1 ({fractions[0]:.1f}%)")
        ax.grid(alpha=0.18)
        ax.legend(title="Кластер", fontsize=8, title_fontsize=8, frameon=False, ncols=2)
    axes[0].set_ylabel(f"PC2 ({fractions[1]:.1f}%)")
    save_figure(fig, "02_pca_clusters.png")
    return fractions


def summarize_clusters(attributes, features, labels, last_sales):
    frame = attributes[["Dress_ID", "Recommendation"]].assign(
        Cluster=labels + 1, Style=features["Style"], Price=features["Price"],
        Rating=features["Rating"], Season=features["Season"], LastSales=last_sales,
    )
    frame[["Dress_ID", "Recommendation", "Cluster"]].to_csv(BASE / "clusters.csv", index=False)

    def mode(series):
        return series.mode().iat[0] if series.notna().any() else "—"

    groups = frame.groupby("Cluster")
    profiles = groups.agg(
        count=("Dress_ID", "size"), unique_ids=("Dress_ID", "nunique"),
        style=("Style", mode), price=("Price", mode), rating=("Rating", "median"),
        season=("Season", mode), recommendation=("Recommendation", "mean"),
    )
    # Внутри кластера продажи каждого ID учитываются один раз.
    profiles["last_sales"] = (
        frame.drop_duplicates(["Cluster", "Dress_ID"]).groupby("Cluster")["LastSales"].median()
    )
    profiles.to_csv(BASE / "cluster_profiles.csv", float_format="%.6f")
    print("\nПрофили кластеров")
    print(profiles.to_string(float_format=lambda x: f"{x:.3f}"))

    counts = pd.crosstab(frame["Cluster"], frame["Recommendation"]).reindex(columns=[0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7.3, 3.2), layout="constrained")
    ax.barh(counts.index, counts[0], color="#2563A6", label="Recommendation = 0")
    ax.barh(counts.index, counts[1], left=counts[0], color="#BA4E1D", label="Recommendation = 1")
    for cluster, count in counts.iterrows():
        ax.text(count.sum() + 2, cluster, f"{count[1]/count.sum():.0%} с меткой 1", va="center", fontsize=9)
    ax.set(xlabel="Число записей", ylabel="Кластер", yticks=counts.index,
           xlim=(0, 1.34 * counts.sum(axis=1).max()))
    ax.invert_yaxis()
    ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, -0.37))
    save_figure(fig, "03_recommendations.png")


def main():
    (BASE / "plots").mkdir(exist_ok=True)
    attributes, features, X, last_sales = load_data()
    print(f"Вариант 14 — Dresses_Attribute_Sales. Записей: {len(attributes)}, "
          f"уникальных ID: {attributes['Dress_ID'].nunique()}, "
          f"столбцов после кодирования: {X.shape[1]}.")
    print(f"Метки Recommendation: {attributes['Recommendation'].value_counts().sort_index().to_dict()}. "
          f"Рейтинг 0: {attributes['Rating'].eq(0).sum()}. "
          f"Последние продажи доступны для {last_sales.notna().sum()} записей.")
    print("\nПропуски в признаках\n" + features.isna().sum().to_string())

    with threadpool_limits(limits=1):
        trials, partitions = compare(X)
        best = choose_models(trials, partitions, X, attributes)
        fractions = plot_partitions(X, best, partitions)
    trials.to_csv(BASE / "experiments.csv", index=False, float_format="%.6f")
    print("\nПроверенные конфигурации\n" + trials.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nЛучшие допустимые конфигурации\n" + best.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Доля объяснённой дисперсии PCA: {fractions[0]:.2f}% и {fractions[1]:.2f}%.")

    winner = best.iloc[0]
    config = Configuration(winner["method"], int(winner["k"]), winner["setting"])
    plot_search(trials)
    summarize_clusters(attributes, features, partitions[config], last_sales)


if __name__ == "__main__":
    main()
