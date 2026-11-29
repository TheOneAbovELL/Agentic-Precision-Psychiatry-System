"""Join rendered pages into numbered contact sheets for a visual layout check: python contact_sheet.py <dir>."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

folder = Path(sys.argv[1])
pages = sorted(folder.glob("p*.png"))
per, cols = 8, 4
for n in range(0, len(pages), per):
    group = pages[n:n + per]
    ims = [Image.open(p).convert("RGB") for p in group]
    w, h = ims[0].size
    sheet = Image.new("RGB", (cols * (w + 10), ((len(ims) + cols - 1) // cols) * (h + 26)), (110, 120, 125))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(ims):
        x, y = (i % cols) * (w + 10) + 5, (i // cols) * (h + 26) + 22
        sheet.paste(im, (x, y))
        draw.text((x + 4, y - 16), f"PDF page {n + i + 1}", fill=(255, 255, 255))
    sheet.save(folder / f"sheet{n // per + 1}.png")
    print(f"sheet{n // per + 1}.png")
