#Лабораторная №6. Обучение сверточной сети на Fashion-MNIST

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from fashion_data import BASE, CLASSES, MODEL, keras, load_data

SEED = 42
BATCH = 128
PLOTS_DIR = BASE / "plots"


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1), dtype="uint8"),
        keras.layers.Rescaling(1.0 / 255),
        keras.layers.Conv2D(24, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(48, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(len(CLASSES), activation="softmax"),
    ], name="fashion_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_history_plot(history, best_epoch):
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
    for ax, metric, title in zip(
        axes, ("accuracy", "loss"), ("Доля верных ответов", "Кросс-энтропия"),
    ):
        ax.plot(epochs, history[metric], "o-", color="#21639C", label="Обучение")
        ax.plot(epochs, history[f"val_{metric}"], "s-", color="#A44720", label="Валидация")
        ax.axvline(best_epoch, color="#555555", ls="--", lw=1, label="Сохранённая эпоха")
        ax.set(xlabel="Эпоха", title=title)
        if len(epochs) <= 12:
            ax.set_xticks(epochs)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(PLOTS_DIR / "01_learning_curves.png", dpi=180)
    plt.close(fig)


def save_confusion_plot(model, test_images, test_labels):
    scores = model.predict(test_images[..., None], batch_size=256, verbose=0)
    predicted = scores.argmax(axis=1)
    indices = np.arange(len(CLASSES))
    matrix = confusion_matrix(test_labels, predicted, labels=indices)

    fig, ax = plt.subplots(figsize=(7.2, 6.3), layout="constrained")
    grid = ax.imshow(matrix, cmap="Blues")
    ax.set(
        title="Матрица ошибок", xlabel="Предсказанный класс", ylabel="Истинный класс",
        xticks=indices, yticks=indices, xticklabels=indices, yticklabels=CLASSES,
    )
    threshold = matrix.max() / 2
    for (row, column), count in np.ndenumerate(matrix):
        ax.text(column, row, str(count), ha="center", va="center", fontsize=8,
                color="white" if count > threshold else "#171717")
    fig.colorbar(grid, ax=ax, shrink=0.7, label="Изображений")
    path = PLOTS_DIR / "02_confusion_matrix.png"
    fig.savefig(path, dpi=165)
    plt.close(fig)

    correct = matrix.trace()
    print(f"Точность на тесте: {correct / len(test_labels):.2%} ({correct} из {len(test_labels)})")
    print(f"Матрица ошибок сохранена: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8, help="максимум эпох, по умолчанию 8")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным")

    keras.utils.set_random_seed(SEED)
    (images, labels), (test_images, test_labels) = load_data()
    train_x, val_x, train_y, val_y = train_test_split(
        images, labels, test_size=6000, stratify=labels, random_state=SEED,
    )
    print(f"Обучение: {len(train_y)} изображений. Валидация: {len(val_y)}.", flush=True)
    model = build_model()
    model.summary()

    # Заменяем итоговую модель после завершения обучения
    checkpoint = MODEL.with_name("fashion_cnn_training.keras")
    history = model.fit(
        train_x[..., None], train_y, validation_data=(val_x[..., None], val_y),
        batch_size=BATCH, epochs=args.epochs, verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=3),
        ],
    ).history
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    PLOTS_DIR.mkdir(exist_ok=True)
    save_history_plot(history, best_epoch)
    checkpoint.replace(MODEL)
    (BASE / "training.json").write_text(
        json.dumps({"best_epoch": best_epoch, "parameters": model.count_params(), "history": history},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Сохранена модель с эпохи {best_epoch}: {MODEL}")
    saved_model = keras.models.load_model(MODEL, compile=False)
    save_confusion_plot(saved_model, test_images, test_labels)


if __name__ == "__main__":
    main()
