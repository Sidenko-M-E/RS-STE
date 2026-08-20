"""Готовит аннотации для обучения в режиме real_cycle из скачанной части RS-STE-Dataset.

Берёт только те id, для которых реально скачалась картинка, и подтягивает
исходный текст из i_s.txt (rec1) и целевой из i_t.txt (rec2).
"""
import os
import pickle
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "dataset/RS-STE-Dataset/train-1M-2"
val_size = 200

labels = {}
for fname, key in (("i_s.txt", "src"), ("i_t.txt", "tgt")):
    for line in open(os.path.join(root, fname), encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            continue
        idx, _, text = line.partition("\t")
        labels.setdefault(idx, {})[key] = text

img_dir = os.path.join(root, "i_s")
ids = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(".png"))
ids = [i for i in ids if i in labels and "src" in labels[i] and "tgt" in labels[i]]
print(f"картинок: {len(ids)}")


def dump(subset, path):
    data = {"image1_paths": [], "image2_paths": [], "image1_rec": [], "image2_rec": []}
    for i in subset:
        data["image1_paths"].append(f"{img_dir}/{i}.png")
        data["image1_rec"].append(labels[i]["src"])
        data["image2_rec"].append(labels[i]["tgt"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"{len(subset)} -> {path}")


dump(ids[:-val_size], "data/annotation/real_train.pkl")
dump(ids[-val_size:], "data/annotation/real_test_annotations.pkl")
