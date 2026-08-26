"""Собирает аннотации для synth_pair из пар, которые выдаёт SRNet-Datagen.

    python my/training/prepare_synth.py <папка с парами>

В папке ожидаются i_s/, t_f/ и метки i_s.txt, i_t.txt в формате "имя.png ТЕКСТ".
"""
import os
import pickle
import sys

data = sys.argv[1].rstrip("/\\")
TRAIN, VAL, VAL_SIZE = "data/annotation/ru_train.pkl", "data/annotation/ru_test.pkl", 2000


def read_labels(name):
    lines = open(f"{data}/{name}", encoding="utf-8").read().splitlines()
    return dict(line.split(None, 1) for line in lines if line.strip())


src, tgt = read_labels("i_s.txt"), read_labels("i_t.txt")
names = sorted(n for n in src if n in tgt
               and os.path.exists(f"{data}/i_s/{n}") and os.path.exists(f"{data}/t_f/{n}"))
print(f"пар найдено: {len(names)}")

os.makedirs(os.path.dirname(TRAIN), exist_ok=True)
for path, subset in ((TRAIN, names[:-VAL_SIZE]), (VAL, names[-VAL_SIZE:])):
    with open(path, "wb") as f:
        pickle.dump({"image1_paths": [f"{data}/i_s/{n}" for n in subset],
                     "image2_paths": [f"{data}/t_f/{n}" for n in subset],
                     "image1_rec": [src[n] for n in subset],
                     "image2_rec": [tgt[n] for n in subset]}, f)
    print(f"{len(subset)} -> {path}")
