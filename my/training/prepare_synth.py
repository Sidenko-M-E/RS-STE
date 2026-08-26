"""Собирает аннотации для synth_pair из папки с парами (i_s / t_f + i_s.txt / i_t.txt).

    python my/training/prepare_synth.py --data data/en_pairs \
        --train data/annotation/train_annotations.pkl --val data/annotation/test_annotations.pkl
"""
import argparse
import os
import pickle


def read_labels(path):
    labels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                name, text = line.split(None, 1)
                labels[name] = text
    return labels


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/en_pairs")
ap.add_argument("--train", default="data/annotation/train_annotations.pkl")
ap.add_argument("--val", default="data/annotation/test_annotations.pkl")
ap.add_argument("--val_size", type=int, default=100)
args = ap.parse_args()

src = read_labels(os.path.join(args.data, "i_s.txt"))
tgt = read_labels(os.path.join(args.data, "i_t.txt"))
names = sorted(n for n in src if n in tgt
               and os.path.exists(os.path.join(args.data, "i_s", n))
               and os.path.exists(os.path.join(args.data, "t_f", n)))
print(f"пар найдено: {len(names)}")


def dump(subset, path):
    data = {"image1_paths": [], "image2_paths": [], "image1_rec": [], "image2_rec": []}
    for n in subset:
        data["image1_paths"].append(f"{args.data}/i_s/{n}")
        data["image2_paths"].append(f"{args.data}/t_f/{n}")
        data["image1_rec"].append(src[n])
        data["image2_rec"].append(tgt[n])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"{len(subset)} -> {path}")


dump(names[:-args.val_size], args.train)
dump(names[-args.val_size:], args.val)
