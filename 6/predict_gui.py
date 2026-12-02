from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageGrab, ImageOps, ImageTk

from image_input import image_batch, prepare_image


class Predictor:
    def __init__(self):
        self.model = None

    def predict(self, gray):
        from fashion_data import CLASSES, MODEL, keras

        if self.model is None:
            self.model = keras.models.load_model(MODEL, compile=False)
        scores = self.model(image_batch(gray), training=False).numpy()[0]
        return sorted(zip(CLASSES, scores), key=lambda pair: pair[1], reverse=True)[:3]


class PredictionWindow:
    def __init__(self, root):
        self.root = root
        self.predictor = Predictor()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.source = None
        self.future = None
        self.invert = tk.BooleanVar(master=root)
        self.status = tk.StringVar(master=root, value="Откройте изображение или вставьте его через Ctrl+V")
        self.result = tk.StringVar(master=root, value="Ожидание изображения")
        root.title("Лабораторная №6. Обучение сверточной сети на Fashion-MNIST")
        root.geometry("900x600")
        root.minsize(640, 590)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-KeyPress-v>", self.paste)
        root.bind("<Control-KeyPress-V>", self.paste)
        # Ctrl+V на русской раскладке Windows
        root.bind("<Control-KeyPress-Cyrillic_em>", self.paste)

        body = ttk.Frame(root, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Сверточная сеть Fashion-MNIST", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(body, text="10 классов: Футболка, Брюки, Пуловер, Платье, Пальто, Сандалия, Рубашка, Кроссовок, Сумка, Ботинок").pack(anchor="w")

        toolbar = ttk.Frame(body)
        toolbar.pack(fill="x", pady=12)
        self.open_button = ttk.Button(toolbar, text="Открыть изображение…", command=self.open_file)
        self.open_button.pack(side="left")
        self.paste_button = ttk.Button(toolbar, text="Вставить (Ctrl+V)", command=self.paste)
        self.paste_button.pack(side="left", padx=8)
        self.invert_button = ttk.Checkbutton(
            toolbar, text="Инвертировать светлый фон", variable=self.invert, command=self.classify,
        )
        self.invert_button.pack(side="right")

        previews = ttk.Frame(body)
        previews.pack(fill="x")
        previews.columnconfigure((0, 1), weight=1, uniform="preview")
        self.original_view = self.make_preview(previews, 0, "Исходное изображение")
        self.input_view = self.make_preview(previews, 1, "Вход сети 28 × 28")

        ttk.Label(body, textvariable=self.result, font=("Segoe UI", 17, "bold")).pack(anchor="w", pady=(12, 5))
        self.rows = []
        for _ in range(3):
            row = ttk.Frame(body)
            row.pack(fill="x", pady=2)
            name = ttk.Label(row, width=19)
            name.pack(side="left")
            score = ttk.Label(row, width=9, anchor="e")
            score.pack(side="right")
            bar = ttk.Progressbar(row, maximum=100)
            bar.pack(side="left", fill="x", expand=True, padx=8)
            self.rows.append((name, score, bar))
        ttk.Label(body, textvariable=self.status, wraplength=580).pack(anchor="w", pady=(10, 0))
        self.invert_button.state(["disabled"])

    @staticmethod
    def make_preview(parent, column, title):
        box = ttk.LabelFrame(parent, text=title, padding=8)
        box.grid(row=0, column=column, sticky="ew", padx=3)
        view = tk.Canvas(box, height=204, width=204, background="#E8EBEF", highlightthickness=0)
        view.pack(anchor="center")
        view.create_text(102, 102, text="Изображение не загружено", fill="#455064")
        return view

    @staticmethod
    def show_preview(view, image):
        view.delete("all")
        view.photo = ImageTk.PhotoImage(image, master=view)
        view.create_image(102, 102, image=view.photo)

    def open_file(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Открыть изображение",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp *.gif"), ("Все файлы", "*.*")],
        )
        if path:
            self.read_file(path)

    def read_file(self, path):
        try:
            with Image.open(path) as image:
                source = ImageOps.exif_transpose(image).convert("RGBA")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.status.set(f"Не удалось открыть изображение {error}")
            return
        self.set_image(source, Path(path).name)

    def paste(self, event=None):
        if self.future is not None:
            return "break"
        try:
            contents = ImageGrab.grabclipboard()
        except (OSError, ValueError) as error:
            self.status.set(f"Не удалось прочитать буфер обмена {error}")
            return "break"
        if isinstance(contents, Image.Image):
            self.set_image(ImageOps.exif_transpose(contents).convert("RGBA"), "Буфер обмена")
        elif isinstance(contents, list) and contents:
            self.read_file(contents[0])
        else:
            self.status.set("В буфере нет изображения. Скопируйте картинку или файл изображения")
        return "break"

    def set_image(self, image, source_name):
        self.source = image
        self.source_name = source_name
        original = image.copy()
        original.thumbnail((204, 204), Image.Resampling.LANCZOS)
        self.show_preview(self.original_view, original)
        self.classify()

    def classify(self):
        if self.source is None or self.future is not None:
            return
        gray = prepare_image(self.source, self.invert.get())
        self.show_preview(self.input_view, gray.resize((196, 196), Image.Resampling.NEAREST))
        for name, score, bar in self.rows:
            name.config(text="")
            score.config(text="")
            bar["value"] = 0
        self.result.set("Распознавание…")
        self.status.set("При первом запуске загружается сохранённая модель")
        self.set_busy(True)
        self.future = self.executor.submit(self.predictor.predict, gray)
        self.root.after(80, self.check_result)

    def set_busy(self, busy):
        state = ["disabled" if busy else "!disabled"]
        for button in (self.open_button, self.paste_button, self.invert_button):
            button.state(state)

    def check_result(self):
        if not self.future.done():
            self.root.after(80, self.check_result)
            return
        try:
            ranking = self.future.result()
        except Exception as error:
            self.result.set("Распознавание не выполнено")
            self.status.set(str(error))
        else:
            self.result.set(ranking[0][0])
            for (name, score, bar), (label, value) in zip(self.rows, ranking):
                name.config(text=label)
                score.config(text=f"{value:.1%}")
                bar["value"] = 100 * value
            self.status.set(f"{self.source_name}")
        finally:
            self.future = None
            self.set_busy(False)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    PredictionWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
