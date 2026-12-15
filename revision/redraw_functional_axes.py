"""Embed the four archived ternary plots with readable vector group labels."""
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

root = Path(__file__).resolve().parents[1]
art = Image.open(root / "manuscript/figures/figure_4.png").convert("RGBA")
white = Image.new("RGBA", art.size, "white")
white.alpha_composite(art)
fig, axes = plt.subplots(2, 2, figsize=(7, 5.9))
fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.04, wspace=.06, hspace=.29)
titles = ["a   Cell motility", "b   Spore-related processes",
          "c   Phosphotransferase systems", "d   Metal and osmoprotectant transport"]
# Vertex coordinates measured in a 650-pixel-wide preview of the archived artwork.
for ax, title, (dx, dy) in zip(axes.flat, titles, [(0, 0), (311, 0), (0, 258), (311, 258)]):
    bounds = (40+dx, 35+dy, 246+dx, 214+dy)
    crop = white.crop(tuple(round(v * art.width / 650) for v in bounds))
    img = ax.imshow(crop, extent=(0, 1, 0, 1), aspect="auto")
    img.set_clip_path(Polygon([(-.005, .003), (.5, 1.012), (1.005, .003)], transform=ax.transData))
    ax.set(xlim=(-.09, 1.09), ylim=(-.15, 1.13))
    ax.text(.5, 1.025, "Health indicators", ha="center", fontsize=9)
    ax.text(.02, -.045, "Disease\nindicators", ha="center", va="top", fontsize=9)
    ax.text(1.03, -.045, "Abundant\nnon-indicator taxa", ha="right", va="top", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left", weight="bold")
    ax.axis("off")
fig.savefig(root / "manuscript/figures/figure_4_single_page.pdf")
