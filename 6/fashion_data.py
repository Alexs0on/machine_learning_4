import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODEL = BASE / "fashion_cnn.keras"
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KERAS_HOME"] = str(DATA)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import keras

CLASSES = (
    "Футболка / топ", "Брюки", "Пуловер", "Платье", "Пальто",
    "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботинок",
)


def load_data():
    return keras.datasets.fashion_mnist.load_data()
