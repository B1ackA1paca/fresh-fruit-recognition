# Fresh

Сдаваемая версия закреплена тегом `hackathon-2026-12-05-v2`. [Версия проекта](https://github.com/B1ackA1paca/fresh-fruit-recognition/tree/hackathon-2026-12-05-v2) · [Демо](https://fruits.sixsevenvpn.site/) · [Презентация](docs/presentation.pdf) · [Эксперименты](docs/experiments.md)

## Идея и пользователь

Fresh помогает быстро сверить количество фруктов на снимке, например при проверке содержимого корзины. Пользователь загружает JPEG или PNG и видит рамки, названия классов, уверенность модели и количество объектов по видам. В историю можно сохранить выбранную сцену, исходный снимок, изображение с разметкой и результаты распознавания.

Зачётные классы — целое яблоко, различимый целый банан, целая груша и апельсин с кожурой. На сайте также есть режимы видео и камеры, маски и калькулятор калорийности. При работе с видео сохраняется выбранная сцена. Калькулятор использует справочную калорийность на 100 г съедобной части. Можно оценить вес, ввести граммы каждого плода или общий вес выбранных фруктов в блюде. В последнем случае вес распределяется пропорционально средним порциям. [Справочник USDA](https://www.ars.usda.gov/ARSUserFiles/80400535/Data/SR/SR28/reports/sr28fg09.pdf)

## Интерфейс

| Распознавание | История и экспорт | Общий вес блюда |
| --- | --- | --- |
| [![Фото с рамками и счётчиками](docs/screenshots/analysis.png)](docs/screenshots/analysis.png) | [![История сохранённых сцен](docs/screenshots/history.png)](docs/screenshots/history.png) | [![Калькулятор с общим весом блюда](docs/screenshots/dish-weight.png)](docs/screenshots/dish-weight.png) |

[Калькулятор на телефоне](docs/screenshots/dish-weight-mobile.png)

## Установка и запуск

Локальный запуск проверен на Linux с Python 3.14. Версии пакетов закреплены в `requirements.txt`. Сохраните чекпоинт релиза в `weights/fresh-medium.pth`. Для запуска используются готовые веса. [Скачать чекпоинт](https://github.com/B1ackA1paca/fresh-fruit-recognition/releases/download/v1.0.0/fresh-medium.pth)

```bash
git clone --branch hackathon-2026-12-05-v2 https://github.com/B1ackA1paca/fresh-fruit-recognition.git
cd fresh-fruit-recognition
mkdir -p weights
```

После загрузки чекпоинта запустите сервер модели из корня проекта.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fruit_server.py --directory .fruit_experiments/site --device cpu
```

Оставьте сервер модели запущенным и откройте второй терминал. Для GPU с установленным PyTorch для CUDA подходит `--device cuda:0`.

```bash
source .venv/bin/activate
python fresh_serve.py --database .fruit_experiments/accounts.sqlite3
```

Откройте Fresh на `127.0.0.1:2036`. Вход, сохранение и история работают при открытии на localhost или по HTTPS. [Локальный сайт](http://127.0.0.1:2036/#quick-start)

## Структура проекта

| Файл или каталог | Назначение |
| --- | --- |
| `fresh/` | Интерфейс загрузки, просмотр рамок и масок, счётчики, история и калькулятор |
| `fresh_serve.py` | Подача веб-интерфейса, HTTP API истории и проксирование запросов к детектору |
| `fresh_accounts.py` | Учётные записи, сеансы, SQLite и экспорт истории |
| `fruit_server.py`, `fruit_inference.py`, `fruit_model_catalog.py` | Загрузка модели, подготовка изображения, фильтрация дублей и геометрия рамок |
| `fruit_submission.py`, `submission.json` | Пакетный прогон и зафиксированные веса, порог и порядок классов |
| `main.ipynb`, `run_nano_scratch.py` | Подготовка данных, эксперименты и дообучение |
| `tests/`, `docs/` | Автоматические тесты, отчёты, журнал обучения и материалы защиты |

SQLite создаётся по пути, переданному в `--database`. Таблица `results` хранит время сохранения, два изображения, счётчики и детекции. У каждой детекции есть класс, уверенность и рамка `[x1, y1, x2, y2]` в долях ширины и высоты. `accounts` и `sessions` связывают записи с учётной записью. Экспорт JSON сохраняет ссылки на снимки в истории, ZIP содержит JPEG, JSON и CSV.

## Данные

Для текущего чекпоинта исходные наборы отслеживаются по префиксам снимков и журналу подготовки. Валидация использовала мягкий шум. Публичный тест прогонялся на исходных изображениях. Отдельная бытовая проверка составлена из синтетических композитов.

| Выборка | Источник | Фото | Без целевых объектов |
| --- | --- | ---: | ---: |
| Обучение | Open Images | 1 289 | 0 |
| Обучение | LVIS и снимки COCO | 3 210 | 0 |
| Обучение | `fruit-4plus-classes` на Kaggle | 499 | 176 |
| Валидация | Open Images с мягким шумом | 322 | 0 |
| Тест | Open Images | 691 | 0 |
| Бытовая проверка | Композиты с известной разметкой | 178 | 18 |

Число строк разметки каждого класса и источника приведено отдельно. Подготовку публичных наборов и разбиение можно воспроизвести по ноутбуку и скриптам. [Инвентаризация](docs/reports/training-data.csv) · [Ноутбук](main.ipynb) · [Open Images](download_open_images.py) · [Kaggle](fruit_kaggle.py) · [Генерация композитов](fruit_synthetic.py)

Для зачёта собственной съёмки требуется подтвердить происхождение 200 кадров, разметку и разделение по сериям. В обучающей части нужны минимум 150 кадров, включая 30 негативов, и 40 вхождений каждого класса. В проверочной части нужны минимум 50 кадров, включая 10 негативов, и 15 вхождений каждого класса. Во всём наборе требуется по 60 вхождений каждого класса. Материалы собственной съёмки и прогоны на ней ожидают подтверждения.

## Модель и обучение

RF-DETR-Seg Medium дообучалась на четырёх классах с исходного `rf-detr-seg-medium.pt`. Запуск от 5 декабря 2026 года использовал 6 эпох, максимальный batch 2, seed 42, patience 4 и незамороженный backbone. По маскам извлекаются видимые границы экземпляров. При пересекающихся предсказаниях одного класса сильнее перекрывающиеся дубли подавляются.

Команда воспроизведения запуска после подготовки данных и исходных весов по ноутбуку приведена ниже. Аргумент `--view` указывает на готовую структуру с `train`, `val` и `test`. [Параметры запуска и хеши весов](docs/reports/medium-training.json) · [Журнал обучения](docs/reports/medium-training.log)

```bash
python -m pip install 'rfdetr[train,augment]==1.13.0' kagglehub
python run_nano_scratch.py --model medium --batch-size 2 --epochs 6 --hours 1.5 \
  --output runs/fruit_experiments/medium_finetune/rebuild \
  --view runs/fruit_experiments/nano_scratch/20261205-141804/data \
  --household-val .fruit_experiments/household-val
```

## Проверка качества

Отчёт по YOLO26s-Seg, RF-DETR Nano, Small и Medium, запуску со случайной инициализацией, шуму и Fruits‑360 собран отдельно. [Эксперименты и таблицы](docs/experiments.md)

Пакетный скрипт использует тот же `Predictor`, что и сайт. Он проверяет SHA-256 чекпоинта, фиксирует длинную сторону изображения до 1280 пикселей и применяет рабочий порог уверенности 0,35. Для mAP учитываются ранжированные предсказания, для Precision, Recall и F1 фиксируется IoU 0,50. Macro F1 усредняет четыре поклассовых F1. MAE усредняет абсолютную ошибку общего подсчёта по кадрам. [Зафиксированная конфигурация](submission.json)

```bash
view=.fruit_experiments/views/four-72d2597a53bcfc13/clean
python fruit_submission.py --images "$view/images/test" --labels "$view/labels/test" \
  --data-yaml "$view/data.yaml" --dataset open-images-test --device cpu \
  --output .fruit_experiments/submission/public-test

view=.fruit_experiments/household-val
python fruit_submission.py --images "$view/images/val" --labels "$view/labels/val" \
  --data-yaml "$view/data.yaml" --dataset synthetic-household --device cpu \
  --output .fruit_experiments/submission/synthetic-household
```

Если есть разметка, используйте по одному YOLO `.txt` на снимок и пустой файл для негативного кадра. Для нового набора снимков без доступного эталона команда формирует `predictions.json` с именами файлов, рамками `xywh` в пикселях, ID классов и уверенностью. Формат передачи организаторам уточняется по их инструкции.

```bash
python fruit_submission.py --images /путь/к/снимкам --dataset organizers --device cpu \
  --output .fruit_experiments/submission/organizers
```

| Набор | Фото | mAP50 | mAP50–95 | Macro F1 | MAE подсчёта | Медиана, мс/фото |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open Images, отложенный тест | 691 | 0,6479 | 0,5586 | 0,5717 | 2,7656 | 25,13 |
| Бытовые композиты | 178 | 0,3672 | 0,3027 | 0,3149 | 3,5000 | 21,58 |

Оба прогона выполнены на NVIDIA GeForce RTX 3070 8 ГБ и Intel Core i5-13400F. Замер включает чтение и подготовку фото, детекцию и постобработку при рабочем пороге. [Отчёт Open Images](docs/reports/public-test-metrics.json) · [Предсказания Open Images](docs/reports/public-test-predictions.json) · [Отчёт по композитам](docs/reports/synthetic-household-metrics.json) · [Предсказания по композитам](docs/reports/synthetic-household-predictions.json)

| Набор | Класс | Объектов | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Open Images | apple | 681 | 0,4746 | 0,7533 | 0,5823 |
| Open Images | banana | 282 | 0,3040 | 0,7730 | 0,4364 |
| Open Images | pear | 144 | 0,5747 | 0,6944 | 0,6289 |
| Open Images | orange | 1 135 | 0,5931 | 0,6934 | 0,6393 |
| Композиты | apple | 233 | 0,6228 | 0,4464 | 0,5200 |
| Композиты | banana | 268 | 0,8621 | 0,0933 | 0,1684 |
| Композиты | pear | 192 | 0,3913 | 0,0469 | 0,0837 |
| Композиты | orange | 304 | 0,5853 | 0,4178 | 0,4875 |

Отчёт по собственной проверке требует размеченных кадров собственной съёмки. Отдельный официальный прогон требует набора организаторов и формата передачи предсказаний. Рабочий порог уже закреплён по конфигурации приложения. Подтверждение выбора порога по собственной проверочной части остаётся отдельным пунктом условий.

## Тесты и проверка приложения

```bash
python -m unittest discover -s tests -v
```

Прошли пять тестов. Они проверяют декодирование JPEG и PNG, сохранение и чтение после перезапуска, экспорт одной записи и истории в JSON, ZIP с CSV, миграцию старой базы, чтение YOLO-разметки и учёт ложных детекций на негативном кадре. Браузерная проверка прошла на локальном сервере с чекпоинтом из релиза. В калькуляторе отдельно проверены общий и индивидуальный вес, исключение фруктов, повторное открытие и мобильная вёрстка.

## Демонстрация и ограничения

Откройте режим «Фото», нажмите «Попробовать на примере» или загрузите снимок. Проверьте рамки, проценты уверенности и счётчики. Войдите в систему, сохраните результат и откройте «Историю». Из истории можно выгрузить JSON отдельной записи или всей истории. [Результат распознавания](docs/screenshots/analysis.png) · [История с экспортом](docs/screenshots/history.png)

Плотные группы, мелкие и перекрытые фрукты чаще дают недосчёт. На бытовом композите `household_lvis_000000216685_02.jpg` разметка содержит 12 экземпляров, а модель при рабочем пороге вернула 0. Изображения фруктов на экранах и упаковках могут вызывать ложные срабатывания. [Пример ошибки](docs/screenshots/count-error.png)

## Участники и источники

Репозиторий ведёт `B1ackA1paca`. По истории коммитов можно проследить изменения в приложении и материалах сдачи. Для оформления персонального вклада требуются имена участников и подтверждение распределения работы. [История коммитов](https://github.com/B1ackA1paca/fresh-fruit-recognition/commits/main/)

Источники данных и предобученных весов. [Open Images](https://storage.googleapis.com/openimages/web/index.html) · [LVIS](https://www.lvisdataset.org/dataset) · [COCO](https://cocodataset.org/#download) · [Kaggle Fruit 4+](https://www.kaggle.com/datasets/gusevatr/fruit-4plus-classes) · [Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset) · [RF-DETR](https://github.com/roboflow/rf-detr) · [Метрики COCO](https://cocodataset.org/#detection-eval)
