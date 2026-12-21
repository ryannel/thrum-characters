"""Reproduce the exact fully opaque extra mark used by the GPU control."""
import numpy as np
from PIL import Image


def spot(img):
    rgb = np.asarray(img).copy()
    y,x = np.indices(rgb.shape[:2])
    disk = ((x-.5*img.width)**2 + (y-.53*img.height)**2) < (.05*img.width)**2
    rgb[disk] = (rgb[disk].mean(1)[:,None] * [.12,.36,.95]).astype("uint8")
    return Image.fromarray(rgb)
