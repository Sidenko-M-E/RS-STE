"""Переносит веса model.pth со старого (латинского) словаря на новый (русский).

Три тензора зависят от алфавита: str_embd.weight, transformer.lm_head.weight,
transformer.transformer.wte.weight. Строки переносятся ПО СИМВОЛУ, а не по индексу,
потому что pad_id переезжает с 95 на 109.

Для кириллицы:
  - буквы-омоглифы (А=A, О=O, е=e ...) забирают строку своего латинского двойника:
    глиф тот же, значит и вектор должен быть тем же;
  - остальные инициализируются нормальным шумом СО СТАТИСТИКОЙ ОБУЧЕННОЙ МАТРИЦЫ,
    а не std=0.02 из GPT._init_weights. Обученные эмбеддинги имеют норму ~20, и новая
    строка масштаба 0.4 для трансформера неотличима от пустого токена - модель рисует
    одинаковые глифы на любой ввод.
"""
import torch

SRC = "weights/model.pth"
DST = "weights/model_ru_init.pth"
VOCAB_TENSORS = ["str_embd.weight", "transformer.lm_head.weight", "transformer.transformer.wte.weight"]

# кириллические буквы, начертание которых совпадает с латинскими
HOMOGLYPHS = {
    "А": "A", "В": "B", "Е": "E", "Ё": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X", "Э": "E",
    "а": "a", "е": "e", "ё": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "к": "k", "м": "m", "н": "h", "в": "b", "з": "3", "т": "t", "и": "u", "ф": "o", "л": "n", "п": "n", "г": "r",
}

old_alphabet = open("data/alphabet/en.txt", encoding="utf-8").read()
new_alphabet = open("data/alphabet/ru.txt", encoding="utf-8").read()
old_index = {c: i for i, c in enumerate(old_alphabet)}
old_index["<pad>"] = len(old_alphabet)

sd = torch.load(SRC, map_location="cpu")["state_dict"]
torch.manual_seed(42)

new_sd = {}
for k, v in sd.items():
    if k not in VOCAB_TENSORS:
        new_sd[k] = v
        continue

    std = v.std().item()
    rows = torch.normal(0.0, std, size=(len(new_alphabet) + 1, v.shape[1]))
    kept = homo = 0
    for i, char in enumerate(list(new_alphabet) + ["<pad>"]):
        if char in old_index:
            rows[i] = v[old_index[char]]
            kept += 1
        elif char in HOMOGLYPHS and HOMOGLYPHS[char] in old_index:
            # небольшой шум, чтобы буквы не были буквально одним и тем же вектором
            rows[i] = v[old_index[HOMOGLYPHS[char]]] + torch.normal(0.0, std * 0.1, size=(v.shape[1],))
            homo += 1
    new_sd[k] = rows
    print(f"{k:38s} {tuple(v.shape)} -> {tuple(rows.shape)} | перенесено {kept}, "
          f"по омоглифам {homo}, случайных {len(new_alphabet) + 1 - kept - homo} "
          f"| норма: было {v.norm(dim=1).mean():.1f}, стало {rows.norm(dim=1).mean():.1f}")

torch.save({"state_dict": new_sd}, DST)
print(f"\n{len(new_sd)} тензоров -> {DST}")
