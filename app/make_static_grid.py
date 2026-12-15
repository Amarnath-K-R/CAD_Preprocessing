"""Save a static grid of all 11 preprocessing methods on the demo image.

Output: app/static_grid.png. The grid is made with the same repository code as
the app (app/demo_core.py), so it shows the same images as the app.

Run from the repository root:
    python app/make_static_grid.py
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import demo_core as core

TILE = 384          # pixels per method image in the grid
N_COLS = 4
LABEL_H = 44
PAD = 8
BG = (255, 255, 255)
INK = (20, 20, 20)


def main() -> None:
    if not core.DEMO_IMAGE_PATH.is_file():
        raise SystemExit("The demo image is missing: app/demo_image.jpg")
    bgr, _ = core.load_demo_image()
    outputs = core.run_all(bgr, with_metrics=False)["outputs"]

    n = len(core.KEYS)
    n_rows = -(-n // N_COLS)
    cell_w, cell_h = TILE + 2 * PAD, TILE + LABEL_H + 2 * PAD
    footer_h = 40
    grid = Image.new("RGB", (N_COLS * cell_w, n_rows * cell_h + footer_h), BG)
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=16)

    for i, key in enumerate(core.KEYS):
        r, c = divmod(i, N_COLS)
        x, y = c * cell_w + PAD, r * cell_h + PAD
        tile = Image.fromarray(np.ascontiguousarray(outputs[key])).resize((TILE, TILE), Image.LANCZOS)
        grid.paste(tile, (x, y))
        draw.text((x + TILE / 2, y + TILE + LABEL_H / 2), core.LABEL[key], fill=INK,
                  font=font, anchor="mm")

    note = ("Preprocessing methods of the CAD fundus benchmark (src/preprocessing.py) on a public "
            "fundus image. Image: Mikael Haggstrom, Wikimedia Commons, CC0 1.0.")
    draw.text((PAD, n_rows * cell_h + footer_h / 2), note, fill=INK, font=small, anchor="lm")

    out = core.APP_DIR / "static_grid.png"
    grid.save(out, optimize=True)
    print(f"Saved app/{out.name} ({grid.size[0]} x {grid.size[1]} px)")


if __name__ == "__main__":
    main()
