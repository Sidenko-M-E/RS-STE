"""Таблица результатов: оригинал | что видит модель | промпт | прогон(ы).

    python my/inference/make_table.py                                  # out_images по targets.txt
    python my/inference/make_table.py out_a out_b                      # сравнить два прогона
    python my/inference/make_table.py my_prompts.txt out_a out_b       # другой файл промптов
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

d = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
targets = args.pop(0) if args and args[0].endswith(".txt") else "targets.txt"
runs = args or ["out_images"]

H, W, GAP = 64, 256, 200  # высота строки, ширина картинки 32x128 (x2), колонка с промптом
rows = [l.split(None, 1) for l in open(f"{d}/{targets}", encoding="utf-8") if l.strip()]
font = ImageFont.truetype("arial.ttf", 20)

orig = [Image.open(f"{d}/images/{n}").convert("RGB") for n, _ in rows]
orig = [im.resize((round(im.width * H / im.height), H)) for im in orig]  # в исходной пропорции
C0 = max(im.width for im in orig)
X = [C0, C0 + W, C0 + W + GAP]  # границы: конец оригинала, вида модели, колонки промпта

table = Image.new("RGB", (X[2] + W * len(runs), H * len(rows)), "white")
draw = ImageDraw.Draw(table)
draw.rectangle([0, 0, C0, table.height], fill=(220, 220, 220))

for i, ((name, prompt), im) in enumerate(zip(rows, orig)):
    y = i * H
    table.paste(im, ((C0 - im.width) // 2, y))
    table.paste(Image.open(f"{d}/images/{name}").resize((128, 32)).resize((W, H), Image.NEAREST), (X[0], y))
    draw.text((X[1] + GAP // 2, y + H // 2), prompt.strip(), font=font, fill="black", anchor="mm")
    for j, run in enumerate(runs):
        path = f"{d}/{run}/{name}"
        if os.path.exists(path):
            table.paste(Image.open(path).resize((W, H), Image.NEAREST), (X[2] + j * W, y))

for j, run in enumerate(runs[1:], 1):  # подписи, когда прогонов несколько
    draw.text((X[2] + j * W + 6, 4), run, font=font, fill=(255, 60, 60))
draw.rectangle([0, 0, table.width - 1, table.height - 1], outline=(120, 120, 120))
for x in X + [X[2] + j * W for j in range(1, len(runs))]:
    draw.line([(x, 0), (x, table.height)], fill=(120, 120, 120))

table.save(f"{d}/table.png")
print(f"{len(rows)} строк, прогонов {len(runs)} -> {d}/table.png")
