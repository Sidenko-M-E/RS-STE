"""Готовит из weights/model.pth всё, что нужно для запуска обучения на русском:

    data/alphabet/ru.txt        алфавит, 109 символов
    weights/vae.ckpt            декодер, его отдельно грузит configs/vqgan_decoder.yaml
    weights/model_ru_init.pth   стартовые веса с русским словарём

Запуск: python my/training/prepare_ru.py
"""
import os

import torch

MODEL = "weights/model.pth"
ALPHABET_EN, ALPHABET_RU = "data/alphabet/en.txt", "data/alphabet/ru.txt"
VOCAB_TENSORS = ["str_embd.weight", "transformer.lm_head.weight", "transformer.transformer.wte.weight"]

# Кириллические буквы, у которых начертание совпадает с латинскими: глиф тот же,
# значит и вектор в словаре должен быть тем же.
HOMOGLYPHS = {
    "А": "A", "В": "B", "Е": "E", "Ё": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X", "Э": "E",
    "а": "a", "б": "6", "в": "b", "г": "r", "е": "e", "ё": "e", "з": "3", "и": "u",
    "к": "k", "л": "n", "м": "m", "н": "h", "о": "o", "п": "n", "р": "p", "с": "c",
    "т": "t", "у": "y", "ф": "o", "х": "x",
}


def build_alphabet():
    """Не-буквенные ASCII (пробел, цифры, пунктуация) плюс кириллица, одной строкой."""
    ascii_part = "".join(chr(c) for c in range(32, 127) if not chr(c).isalpha())
    alphabet = (ascii_part + "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
                + "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
    assert len(alphabet) == len(set(alphabet)), "в алфавите есть повторы"
    os.makedirs(os.path.dirname(ALPHABET_RU), exist_ok=True)
    with open(ALPHABET_RU, "w", encoding="utf-8", newline="") as f:
        f.write(alphabet)  # без перевода строки в конце: его прочитают как символ алфавита
    print(f"{ALPHABET_RU}: {len(alphabet)} символов, vocab_size = {len(alphabet) + 1}")
    return alphabet


def extract_decoder(state_dict):
    """Декодер лежит в model.pth под префиксом vqgan — вытаскиваем, чтобы не качать vae.ckpt."""
    vae = {k[len("vqgan."):]: v for k, v in state_dict.items() if k.startswith("vqgan.")}
    torch.save({"state_dict": vae}, "weights/vae.ckpt")
    print(f"weights/vae.ckpt: {len(vae)} тензоров")


def move_vocabulary(state_dict, alphabet):
    """Переставляет три словарных тензора с латиницы на кириллицу.

    Строки переносятся по символу, а не по индексу: паддинг переезжает с 95 на 109.
    Новые буквы получают шум с разбросом самой обученной матрицы. Если взять std=0.02
    из GPT._init_weights, строки выйдут в полсотни раз мельче обученных, трансформер
    перестанет их различать и нарисует один и тот же глиф на любую букву.
    """
    old = open(ALPHABET_EN, encoding="utf-8").read()
    old_index = {c: i for i, c in enumerate(old)}
    old_index["<pad>"] = len(old)
    torch.manual_seed(42)

    result = {}
    for key, value in state_dict.items():
        if key not in VOCAB_TENSORS:
            result[key] = value
            continue

        std = value.std().item()
        rows = torch.normal(0.0, std, size=(len(alphabet) + 1, value.shape[1]))
        kept = homo = 0
        for i, char in enumerate(list(alphabet) + ["<pad>"]):
            if char in old_index:
                rows[i] = value[old_index[char]]
                kept += 1
            elif char in HOMOGLYPHS and HOMOGLYPHS[char] in old_index:
                # чуть шума, чтобы две буквы не были буквально одним вектором
                rows[i] = value[old_index[HOMOGLYPHS[char]]] + torch.normal(0.0, std * 0.1, size=(value.shape[1],))
                homo += 1
        result[key] = rows
        print(f"  {key:38s} {tuple(value.shape)} -> {tuple(rows.shape)}, "
              f"перенесено {kept}, по омоглифам {homo}, "
              f"норма {value.norm(dim=1).mean():.1f} -> {rows.norm(dim=1).mean():.1f}")

    torch.save({"state_dict": result}, "weights/model_ru_init.pth")
    print(f"weights/model_ru_init.pth: {len(result)} тензоров")


if __name__ == "__main__":
    alphabet = build_alphabet()
    state_dict = torch.load(MODEL, map_location="cpu")["state_dict"]
    extract_decoder(state_dict)
    move_vocabulary(state_dict, alphabet)
