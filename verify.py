"""Compare the archived figure pixels and the recalculated tables with the supplied PDF."""
import argparse
from io import BytesIO
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
import pymupdf

from reproduce import FIGURES, ROOT, tables


def verify_figures(pdf, directory):
    pages = {"1": 18, "2": 20, "3": 27, "S1": 68, "S2": 69, "S3": 70}
    for label, page in pages.items():
        image, = pdf[page - 1].get_images()
        rgb, mask = image[:2]
        picture = Image.open(BytesIO(pdf.extract_image(rgb)["image"])).convert("RGBA")
        if mask:
            picture.putalpha(Image.open(BytesIO(pdf.extract_image(mask)["image"])))
        with Image.open(directory / FIGURES[label]) as asset:
            if not np.array_equal(np.asarray(asset.convert("RGBA")), np.asarray(picture)):
                raise ValueError(f"Figure {label} differs from the image on PDF page {page}.")
        print(f"Figure {label}: all RGBA pixels match page {page}.")


def verify_tables(pdf):
    cell = r"\d+\.\d{4}\s+\[\d+\.\d{4},\s+\d+\.\d{4}\]"
    with TemporaryDirectory() as directory:
        output = Path(directory)
        tables(ROOT / "data", output)
        for number, page in [(1, 15), (2, 16)]:
            recorded = re.findall(cell, pdf[page - 1].get_text(sort=True))
            recorded = [" ".join(value.split()) for value in recorded]
            frame = pd.read_csv(output / f"table-{number}.csv")
            computed = frame[["empirical", "balanced"]].to_numpy().ravel().tolist()
            if len(recorded) != 12 or recorded != computed:
                raise ValueError(f"Table {number} differs from PDF page {page}.")
            print(f"Table {number}: all 12 means and confidence intervals match page {page}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=ROOT / "figures",
                        help="Directory containing the six figure PNGs to compare.")
    args = parser.parse_args()
    with pymupdf.open(ROOT / "manuscript" / "expected-interventional-outcome-learning.pdf") as pdf:
        verify_figures(pdf, args.figures)
        verify_tables(pdf)
