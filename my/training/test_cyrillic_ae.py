"""Проверяет, способен ли автоэнкодер из model.pth пережать кириллицу.

Рендерит слова в 32x128, гоняет через vqgan.encoder -> vqgan.decoder
(веса из weights/vae.ckpt) и складывает сравнение в my/training/ae_cyrillic.png.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stage1.model.modules.EncoderDecoder import Encoder
from model.decoder import Decoder

DDCONFIG = dict(double_z=False, z_channels=3, resolution=256, in_channels=3, out_ch=3,
                ch=128, ch_mult=[1, 2, 4], num_res_blocks=2, attn_resolutions=[], dropout=0.0)
SAMPLES = [("Привет", "arial.ttf"), ("Москва", "times.ttf"), ("Яндекс", "arialbd.ttf"),
           ("щёлкнуть", "arial.ttf"), ("ГОСТ", "arialbd.ttf"), ("Hello", "arial.ttf"),
           ("Nestle", "arialbd.ttf")]


def render(text, font_name, w=128, h=32):
    img = Image.new("RGB", (w * 4, h * 4), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_name, h * 3)
    box = draw.textbbox((0, 0), text, font=font)
    draw.text(((img.width - box[2] + box[0]) // 2, (img.height - box[3] - box[1]) // 2),
              text, font=font, fill="black")
    return img.resize((w, h), Image.LANCZOS)


sd = torch.load("weights/vae.ckpt", map_location="cpu")["state_dict"]
encoder, quant_conv = Encoder(**DDCONFIG), torch.nn.Conv2d(3, 3, 1)
decoder, post_quant_conv = Decoder(**DDCONFIG), torch.nn.Conv2d(3, 3, 1)
encoder.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")})
decoder.load_state_dict({k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")})
quant_conv.load_state_dict({k[len("quant_conv."):]: v for k, v in sd.items() if k.startswith("quant_conv.")})
post_quant_conv.load_state_dict({k[len("post_quant_conv."):]: v for k, v in sd.items() if k.startswith("post_quant_conv.")})
for m in (encoder, quant_conv, decoder, post_quant_conv):
    m.eval().cuda()

rows = []
with torch.no_grad():
    for text, font_name in SAMPLES:
        src = render(text, font_name)
        x = torch.from_numpy(np.array(src).astype(np.float32) / 127.5 - 1.0)
        x = x.permute(2, 0, 1)[None].cuda()
        z = quant_conv(encoder(x))
        y = decoder(post_quant_conv(z))
        y = ((y[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        rows.append((text, src, Image.fromarray(y)))
        print(f"{text:10s} latent {tuple(z.shape[1:])}")

W, H, S = 128, 32, 3
grid = Image.new("RGB", (W * 2 * S, H * len(rows) * S), "white")
for i, (_, src, out) in enumerate(rows):
    grid.paste(src.resize((W * S, H * S), Image.NEAREST), (0, i * H * S))
    grid.paste(out.resize((W * S, H * S), Image.NEAREST), (W * S, i * H * S))
grid.save("my/training/ae_cyrillic.png")
print("-> my/training/ae_cyrillic.png (слева оригинал, справа реконструкция)")
