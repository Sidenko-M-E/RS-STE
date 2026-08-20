import os
from PIL import Image, ImageDraw, ImageFont

d = os.path.dirname(os.path.abspath(__file__))
H, W, GAP = 64, 256, 200  # высота строки, ширина картинок 32x128 (x2), колонка с промптом

rows = [l.split(None, 1) for l in open(d + "/targets.txt", encoding="utf-8") if l.strip()]
font = ImageFont.truetype("arial.ttf", 20)

orig = [Image.open(f"{d}/images/{n}").convert("RGB") for n, _ in rows]
orig = [im.resize((round(im.width * H / im.height), H)) for im in orig]  # в исходной пропорции
C0 = max(im.width for im in orig)

table = Image.new("RGB", (C0 + W * 2 + GAP, H * len(rows)), "white")
draw = ImageDraw.Draw(table)
draw.rectangle([0, 0, C0, table.height], fill=(220, 220, 220))  # фон первой колонки

for i, ((name, prompt), im) in enumerate(zip(rows, orig)):
    y = i * H
    table.paste(im, ((C0 - im.width) // 2, y))
    model_view = Image.open(f"{d}/images/{name}").resize((128, 32))  # как видит модель
    table.paste(model_view.resize((W, H), Image.NEAREST), (C0, y))
    draw.text((C0 + W + GAP // 2, y + H // 2), prompt.strip(), font=font, fill="black", anchor="mm")
    out = Image.open(f"{d}/out_images/{name}")
    table.paste(out.resize((W, H), Image.NEAREST), (C0 + W + GAP, y))

draw.rectangle([0, 0, table.width - 1, table.height - 1], outline=(120, 120, 120))  # границы колонок
for x in (C0, C0 + W, C0 + W + GAP):
    draw.line([(x, 0), (x, table.height)], fill=(120, 120, 120))

table.save(d + "/table.png")
print(f"{len(rows)} строк -> {d}/table.png")
