# Рабочая папка

Всё запускается из корня репозитория, в окружении conda `rsste`.
Перед запуском: `$env:KMP_DUPLICATE_LIB_OK="TRUE"`.

## inference/ — прогон готовой модели

```
python my/inference/prepare.py my/inference/images/ my/inference/targets.txt my/inference/out.pkl
python inference.py --resume weights/model.pth --inference_anno my/inference/out.pkl --target_path my/inference/out_images
python my/inference/make_table.py
```

| Файл | Что делает |
|---|---|
| `prepare.py` | txt вида `имя.png ТЕКСТ` → `.pkl` для `inference.py` |
| `make_table.py` | таблица «оригинал / что видит модель / промпт / результат» → `table.png` |
| `compare_runs.py` | та же таблица, но сравнивает несколько прогонов: `compare_runs.py out_a out_b` |
| `images/`, `targets.txt` | 11 тестовых кропов и промпты к ним |
| `targets_ru.txt` | кириллические промпты |

## training/ — обучение под русский

Порядок с нуля:

```
python my/training/make_vae_ckpt.py         # weights/vae.ckpt из model.pth (декодер для обучения)
python my/training/make_ru_alphabet.py      # data/alphabet/ru.txt, 109 символов
python my/training/patch_checkpoint_ru.py   # weights/model_ru_init.pth — стартовые веса
python my/training/prepare_synth.py --data <папка с парами> \
    --train data/annotation/ru_train.pkl --val data/annotation/ru_test.pkl
python main.py --name ru_stage2 --transformer_config configs/synth_pair_ru.yaml \
    --resume weights/model_ru_init.pth --accelerator dp --gpus "0,"
```

Парные данные делает отдельный проект — форк SRNet-Datagen, генератора авторов статьи.

| Файл | Что делает |
|---|---|
| `make_vae_ckpt.py` | вытаскивает декодер из `model.pth` — качать `vae.ckpt` не нужно |
| `make_ru_alphabet.py` | собирает алфавит: 43 не-буквенных ASCII + 66 кириллических |
| `patch_checkpoint_ru.py` | переносит словарь с латиницы на кириллицу, омоглифы копируются |
| `prepare_synth.py` | пары `(i_s, t_f)` + метки → аннотации `synth_pair` |
| `test_cyrillic_ae.py` | проверка, что замороженный декодер тянет кириллицу → `ae_cyrillic.png` |

Что и почему меняется при смене языка — в [RU_MIGRATION.md](RU_MIGRATION.md).
