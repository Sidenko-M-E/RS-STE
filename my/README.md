# Рабочая папка

## Окружение

```
conda create -n rsste python=3.8 -y
conda activate rsste
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

Если при запуске появляется `OMP: Error #15`, помогает переменная окружения
`KMP_DUPLICATE_LIB_OK=TRUE`.

Обучению нужен VGG16 для perceptual loss. Если `torch.hub` его не скачает, файл лежит здесь:
https://download.pytorch.org/models/vgg16-397923af.pth

Все команды ниже запускаются из корня репозитория.

## inference/ — прогон готовой модели

```
python my/inference/prepare.py my/inference/images/ my/inference/targets.txt my/inference/out.pkl
python inference.py --resume weights/model.pth --inference_anno my/inference/out.pkl --target_path my/inference/out_images
python my/inference/make_table.py
```

`prepare.py` превращает список вида `имя.png ТЕКСТ` в аннотацию для `inference.py`.
`make_table.py` собирает `table.png` с результатами; несколько прогонов сравниваются так:
`make_table.py out_a out_b`.

В `images/` лежит один пример, свои картинки кладутся туда же.

## training/ — обучение под русский

```
python my/training/prepare_ru.py
python my/training/prepare_synth.py <папка с парами>
python main.py --name ru_stage2 --transformer_config configs/synth_pair_ru.yaml \
    --resume weights/model_ru_init.pth --accelerator dp --gpus "0,"
```

`prepare_ru.py` делает из `weights/model.pth` три файла: алфавит `data/alphabet/ru.txt`,
декодер `weights/vae.ckpt` (его отдельно грузит конфиг обучения) и стартовые веса
`weights/model_ru_init.pth` с переставленным на кириллицу словарём.

`prepare_synth.py` собирает аннотации из пар, которые выдаёт
[форк SRNet-Datagen](https://github.com/Sidenko-M-E/SRNet-Datagen/tree/ru).

Что именно в модели зависит от языка — в [RU_MIGRATION.md](RU_MIGRATION.md).
