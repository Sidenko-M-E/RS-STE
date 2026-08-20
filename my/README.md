# Команда для подготовки данных:
python my/prepare.py my/images/ my/targets.txt my/out.pkl  

# Команда для запуска:
python inference.py --resume weights/model.pth --inference_anno my/out.pkl --target_path my/out_images --batch_size 1

# Составить таблицу:
python my/make_table.py