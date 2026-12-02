from PIL import Image, ImageOps
import numpy as np

def prepare_image(image, invert=False):
    image = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", image.size, "white" if invert else "black")
    gray = Image.alpha_composite(background, image).convert("L")
    gray = gray.resize((28, 28), Image.Resampling.BILINEAR)
    return ImageOps.invert(gray) if invert else gray

def image_batch(gray):
    return np.asarray(gray, dtype=np.uint8)[None, ..., None]
