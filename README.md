# Fresh

Fresh находит и считает яблоки, бананы, груши и апельсины на фото, в видео и с камеры. Результат можно посмотреть с рамками или масками. Для фото доступна оценка калорийности по среднему размеру плода или по введённому весу съедобной части. [Открыть демо](https://fruits.sixsevenvpn.site/)

## Локальный запуск

Локальный запуск проверен на Linux с Python 3.14. Скачайте чекпоинт `fresh-medium.pth` и положите его в `weights/fresh-medium.pth` в корне репозитория. [Чекпоинт в Releases](https://github.com/B1ackA1paca/fresh-fruit-recognition/releases/latest)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fruit_server.py --directory .fruit_experiments/site --device cpu
```

Оставьте сервер модели запущенным. Во втором терминале из корня репозитория запустите сайт.

```bash
source .venv/bin/activate
python fresh_serve.py --database .fruit_experiments/accounts.sqlite3
```

Откройте страницу и нажмите «Попробовать на примере» или загрузите JPEG или PNG. Для запуска модели на GPU с установленным PyTorch для CUDA укажите `--device cuda:0` вместо `--device cpu`. [Локальный сайт](http://127.0.0.1:2036/#quick-start)

## Модель и данные

RF-DETR-Seg Medium дообучена на четырёх классах. В тесте из 691 изображения с мягким шумом AP рамок составила 56,50%, AP масок — 56,78%. [Результаты оценки](fresh/medium-evaluation.json)

Подготовка выборки и обучение описаны в ноутбуке. Загрузка разметки Open Images, обработка датасета Kaggle и прогоны моделей вынесены в отдельные скрипты. [Ноутбук](main.ipynb) · [Подготовка Open Images](download_open_images.py) · [Подготовка Kaggle](fruit_kaggle.py) · [Дообучение](run_nano_scratch.py)

Калорийность рассчитывается по справочным значениям на 100 г съедобной части сырого фрукта. [Справочник USDA](https://www.ars.usda.gov/ARSUserFiles/80400535/Data/SR/SR28/reports/sr28fg09.pdf)
