"""Print-scale views of the taxon rows in Figures 1, 2 and 3a."""
from pathlib import Path
import pymupdf as pdf

root = Path(__file__).resolve().parents[1]
output = pdf.open()
for number, count, start, pitch, label_end, panels in [
    (1, 100, 79.2, 11.88, 258, [(258, 735, "a–b"), (744, 1152, "c–d")]),
    (2, 105, 57.9, 11.9177, 294, [(294, 819, "association scores and literature counts")]),
    (3, 100, 122.7, 11.664, 269, [(269, 665, "a")]),
]:
    source = pdf.open(root / f"manuscript/figures/figure_{number}_single_page.pdf")
    for left, right, label in panels:
        for row in range(0, count, 35):
            stop = min(row + 35, count)
            top, bottom = start + row*pitch, start + stop*pitch
            page = output.new_page(width=842, height=595)
            page.insert_text((20, 25), f"Figure {number}, {label}    |    Taxa {row+1}–{stop}", fontsize=13)
            scale = min(1, 804/(label_end + right-left))
            x = 18
            for a, b in [(0, label_end), (left, right)]:
                for y, lo, hi in [(44, max(0,start-34), start), (80, top, bottom)]:
                    page.show_pdf_page(pdf.Rect(x,y,x+(b-a)*scale,y+(hi-lo)*scale), source, 0,
                                       clip=pdf.Rect(a,lo,b,hi))
                x += (b-a)*scale
            page.insert_text((20, 560), "Panel definitions, scales and legends are in the main figure.", fontsize=10)
output.save(root / "manuscript/figures/print_taxon_panels.pdf", garbage=4, deflate=True)
