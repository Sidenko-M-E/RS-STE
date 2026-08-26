"""Сравнение нескольких прогонов: оригинал | промпт | результаты по папкам.

    python my/inference/compare_runs.py out_ru_init out_ru_300
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

d = os.path.dirname(os.path.abspath(__file__))
runs = sys.argv[1:] or ["out_ru_init"]
rows = [l.split(None, 1) for l in open(f"{d}/targets_ru.txt", encoding="utf-8") if l.strip()]
font = ImageFont.truetype("arial.ttf", 18)
W, H, GAP = 256, 64, 190

table = Image.new("RGB", (W * (1 + len(runs)) + GAP, H * len(rows)), "white")
draw = ImageDraw.Draw(table)
for i, (name, prompt) in enumerate(rows):
    y = i * H
    table.paste(Image.open(f"{d}/images/{name}").convert("RGB").resize((W, H)), (0, y))
    draw.text((W + GAP // 2, y + H // 2), prompt.strip(), font=font, fill="black", anchor="mm")
    for j, run in enumerate(runs):
        path = f"{d}/{run}/{name}"
        if os.path.exists(path):
            table.paste(Image.open(path).resize((W, H), Image.NEAREST), (W + GAP + j * W, y))
for j, run in enumerate(runs):
    draw.text((W + GAP + j * W + 6, 4), run, font=font, fill=(255, 60, 60))
for x in (W, W + GAP) + tuple(W + GAP + j * W for j in range(1, len(runs) + 1)):
    draw.line([(x, 0), (x, table.height)], fill=(120, 120, 120))
table.save(f"{d}/compare.png")
print(f"-> {d}/compare.png")
