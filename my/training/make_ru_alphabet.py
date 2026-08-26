"""Собирает data/alphabet/ru.txt: ASCII без латинских букв + кириллица.

Файл читается целиком через f.read(), поэтому пишем одной строкой без \n в конце.
"""
import os

ascii_all = "".join(chr(c) for c in range(32, 127))          # как в en.txt, 95 символов
ascii_kept = "".join(c for c in ascii_all if not c.isalpha())  # без A-Z и a-z, 43 символа
upper = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
lower = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"

alphabet = ascii_kept + upper + lower

assert len(alphabet) == len(set(alphabet)), "в алфавите есть повторы"
os.makedirs("data/alphabet", exist_ok=True)
with open("data/alphabet/ru.txt", "w", encoding="utf-8", newline="") as f:
    f.write(alphabet)

print(f"ASCII без букв : {len(ascii_kept)}")
print(f"кириллица      : {len(upper) + len(lower)}")
print(f"всего символов : {len(alphabet)}  ->  vocab_size = {len(alphabet) + 1}")
