"""Cut single panels out of the project's real charts for the LinkedIn video (no new numbers are drawn).

Boxes are (left, top, right, bottom) in pixels of the original PNGs in outputs/figures.
"""
from pathlib import Path

from PIL import Image

FIG = Path("outputs/figures")
OUT = Path("outputs/video_build/panels")
OUT.mkdir(parents=True, exist_ok=True)

CROPS = {
    "age.png":       ("04_churn_by_age_balance_band.png", (0, 0, 958, 606)),
    "geography.png": ("03_churn_by_category.png", (0, 62, 738, 612)),
    "products.png":  ("03_churn_by_category.png", (1478, 62, 2227, 612)),
    "models_roc.png": ("06_model_comparison_cv.png", (0, 62, 742, 591)),
}

for name, (src, box) in CROPS.items():
    Image.open(FIG / src).convert("RGB").crop(box).save(OUT / name)
    print(f"{name:<15} <- {src} {box}")
