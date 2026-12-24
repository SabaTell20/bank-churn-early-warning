"""Convert the first page of the exported Power BI PDF into a PNG for the README (and the LinkedIn video).

Usage (from the project folder):
    .\\.venv\\Scripts\\python.exe scripts\\pdf_to_png.py outputs\\dashboard.pdf outputs\\figures\\dashboard.png
"""
import sys
from pathlib import Path

import pypdfium2 as pdfium

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
target_width = 2000  # pixels – sharp on GitHub and in a 1080p video

pdf = pdfium.PdfDocument(str(src))
page = pdf[0]
width_pt, height_pt = page.get_size()
image = page.render(scale=target_width / width_pt).to_pil()
dst.parent.mkdir(parents=True, exist_ok=True)
image.save(dst, optimize=True)
print(f"{src} ({len(pdf)} page(s)) -> {dst}  {image.width}x{image.height}px")
