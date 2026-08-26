import os, pickle, sys

image_dir  = sys.argv[1]                      # папка с картинками
target_txt = sys.argv[2]                      # txt: "имя.png ТЕКСТ"
out_pkl    = sys.argv[3]                      # куда сохранить .pkl

data = {"image1_paths": [], "image2_paths": [], "image1_rec": [], "image2_rec": []}
for line in open(target_txt, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    name, text = line.split(None, 1)
    data["image1_paths"].append(os.path.join(image_dir, name))
    data["image2_rec"].append(text)

os.makedirs(os.path.dirname(out_pkl) or ".", exist_ok=True)
with open(out_pkl, "wb") as f:
    pickle.dump(data, f)
print(f"{len(data['image1_paths'])} samples -> {out_pkl}")