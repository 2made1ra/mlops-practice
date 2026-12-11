# mlops-practice

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

MLOps course practice project.

## Установка и запуск

Требования: Linux или macOS (на Windows — WSL), `make`, `curl`, `git`.
Python и uv ставить заранее не нужно: `make setup` установит [uv](https://docs.astral.sh/uv/),
если его нет, а uv сам скачает нужную версию Python (зафиксирована в `.python-version`).

```bash
git clone https://github.com/2made1ra/mlops-practice.git
cd mlops-practice
make setup   # поднять окружение с нуля
make check   # прогнать все проверки
```

Доступные команды:

| Команда        | Что делает                                                                          |
|----------------|-------------------------------------------------------------------------------------|
| `make setup`   | Ставит uv (если нет), Python и все зависимости из `uv.lock` в `.venv`, устанавливает git-хуки pre-commit |
| `make check`   | Проверяет стиль (`ruff check`, `ruff format --check`) и типы (`mypy`). Ничего не исправляет: код возврата 0 — ошибок нет, иначе — есть |
| `make format`  | Автоматически исправляет стиль (изменяет файлы)                                     |
| `make clean`   | Удаляет `__pycache__` и кеши инструментов                                            |
| `make s3-up`   | Поднимает локальное S3 (RustFS) и создаёт бакет; если нет `.env`, копирует его из `.env.example` |
| `make ingest`  | Скачивает архив CIFAR-10 и кладёт его в S3 `raw/` как есть (повторно ничего не делает) |
| `make data`    | Собирает обработанный датасет из `raw/` и выгружает его в S3 новой версией           |
| `make s3-down` | Останавливает хранилище; данные остаются в volume                                    |
| `make demo-up` | Запускает Triton, API предсказаний и браузерное демо для экспортированной модели |
| `make demo-down` | Останавливает три контейнера демо |
| `make help`    | Список команд                                                                       |

Окружение и зависимости:

- зависимости описаны в `pyproject.toml`, точные версии зафиксированы в `uv.lock` (он закоммичен);
- инструменты разработки (ruff, mypy, pre-commit) вынесены в группу `dev`;
- добавить зависимость: `uv add <пакет>`, dev-зависимость: `uv add --dev <пакет>`;
- запустить команду в окружении: `uv run <команда>`.

Проверки кода:

- **ruff** — линтер и форматтер (длина строки 99, сверх правил по умолчанию включены `E501`,
  `B`, `I`, `SIM`, `UP`); **mypy** — типы в строгом режиме. Настройки — в `pyproject.toml`;
- **pre-commit** (`.pre-commit-config.yaml`) на каждом коммите запускает ruff и mypy и
  вычищает вывод ячеек ноутбуков (`nbstripout`). Коммит с ошибками блокируется.
  Прогнать хуки вручную по всем файлам: `uv run pre-commit run --all-files`;
- отладочный скрипт для проверки инструментов: `uv run python scripts/debug_tools.py 1 2 3 10`.

## Данные

Сырые данные лежат в локальном S3-совместимом хранилище без изменений. Обработанный датасет
собирается из них одной командой и выкладывается обратно в S3 с версией. Нужен Docker с
Compose v2.

### Хранилище

```bash
make s3-up     # RustFS в docker compose + автоматическое создание бакета
make s3-down   # остановить; данные сохраняются в именованном volume s3-data
```

- Адрес, логин, пароль и имя бакета берутся из `.env`. Пример значений лежит в `.env.example`;
  если `.env` нет, `make s3-up` создаст его из примера. Сам `.env` в git не попадает.
- S3 API: <http://localhost:9000>. Веб-консоль RustFS: <http://localhost:9001>, логин и пароль —
  `S3_ACCESS_KEY` и `S3_SECRET_KEY` из `.env`.
- Из терминала, например, через AWS CLI:
  `aws --endpoint-url http://localhost:9000 s3 ls s3://mlops/ --recursive --summarize`
  (ключи — через `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).

### Порядок команд

```bash
make setup
make s3-up
make ingest    # архив -> s3://mlops/raw/cifar-10-python.tar.gz
make data      # конвейер -> s3://mlops/processed/cifar10/v1/
```

`make ingest` идемпотентен: если архив уже в S3, он ничего не скачивает и не загружает. Перед
загрузкой проверяется MD5 с сайта CIFAR. Существующий объект в `raw/` не перезаписывается.

`make data` запускает шаги по очереди. Каждый шаг — отдельный модуль, его можно запустить
отдельно (`uv run python -m mlops_practice.<шаг> --help`):

| Шаг | Модуль | Что делает |
|---|---|---|
| — | `publish --check` | Сразу падает, если такая версия уже есть в S3 |
| 3.1 | `download` | `raw/` из S3 → `data/raw/`; если архив уже на месте и MD5 совпадает, пропускает |
| 3.2 | `convert` | Проверяет MD5 (pickle открываем только из проверенного архива), распаковывает в `data/interim/`, пишет PNG в `data/processed/cifar10/images/`, `test.json` и полный train в `data/interim/cifar10/train.json` |
| 3.3 | `split` | Стратифицированно делит полный train на `annotations/train.json` и `val.json` |
| 3.4 | `stats` | Mean / std по каналам RGB только по train → `stats.json` |
| 3.5 | `publish` | Выгружает всё в S3 параллельно, `manifest.json` — последним |

Параметры задаются без правки кода:

```bash
make data VERSION=v2 SEED=7 VAL_SIZE=10000
```

Версии неизменяемы: если `processed/cifar10/<VERSION>/` уже существует, `make data` завершается с
ошибкой `... already exists; pass a new version` и ничего не перезаписывает.

### Что лежит в S3

```
s3://mlops/
├── raw/
│   └── cifar-10-python.tar.gz      # оригинальный архив, без изменений
└── processed/cifar10/v1/
    ├── images/                     # 60 000 PNG: train_00000.png … train_49999.png, test_00000.png … test_09999.png
    ├── annotations/
    │   ├── train.json              # 45 000
    │   ├── val.json                # 5 000
    │   └── test.json               # 10 000
    ├── stats.json                  # mean / std по каналам, шкала [0, 1], только train
    └── manifest.json
```

Запись в разметке: `image_id`, `file_name` (относительно корня версии), `label`, `label_name`,
`sha256` байтов PNG. `manifest.json` содержит число изображений в каждой выборке, размеры и
`sha256` файлов разметки и `stats.json`, параметры разбиения (`val_size`, `seed`), git-коммит и
флаг `git_dirty` (были ли незакоммиченные изменения в отслеживаемых файлах).

### Карточка датасета

- **Источник:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), версия для Python
  (`cifar-10-python.tar.gz`, MD5 `c58f30108f718f92721af3b95e74349a`). Авторы — A. Krizhevsky,
  V. Nair, G. Hinton; описание — техотчёт *Learning Multiple Layers of Features from Tiny
  Images* (2009). Изображения отобраны из коллекции 80 Million Tiny Images.
- **Размеры:** 60 000 цветных изображений 32×32 RGB; исходно 50 000 train и 10 000 test.
- **Классы (10):** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Классы
  сбалансированы: по 6 000 изображений, из них 5 000 в train и 1 000 в test.
- **Наше разбиение (v1):** из исходного train выделена валидация, стратифицированно по классам,
  seed 42: train 45 000 (по 4 500 на класс), val 5 000 (по 500 на класс). Test не меняется.
  Изображения не переименовываются: картинки из val сохраняют `image_id` вида `train_…`.
- **Статистики нормализации (v1, train, шкала [0, 1]):** mean ≈ (0.4913, 0.4820, 0.4463),
  std ≈ (0.2471, 0.2434, 0.2616).
- **Известные проблемы:**
  - очень низкое разрешение: мелкие детали неразличимы, часть изображений трудно отнести к
    классу даже человеку;
  - около 3% изображений test имеют почти-дубликаты в train (Barz & Denzler, 2020, «Do we
    train on test data?»), поэтому оценка на test может быть немного завышена;
  - в разметке есть небольшая доля ошибок (Northcutt et al., 2021, «Pervasive Label Errors in
    Test Sets»);
  - automobile и truck не пересекаются: пикапы не входят ни в один из этих классов, что
    отличается от бытового понимания;
  - исходный формат — pickle: загрузка может выполнить произвольный код, поэтому архив
    открывается только после проверки MD5;
  - родительская коллекция 80 Million Tiny Images отозвана авторами в 2020 году из-за
    оскорбительных меток и изображений. CIFAR-10 вручную размечен и отозван не был, но
    происхождение данных стоит учитывать.

## Эксперименты

### Запуск

Понадобится Docker с Compose v2. Из корня репозитория выполните:

```bash
make setup
make infra-up
```

Если в S3 ещё нет `processed/cifar10/v1/manifest.json`, подготовьте данные командами
`make ingest` и `make data VERSION=v1`. Затем запустите серию:

```bash
make experiments CONFIG=configs/grid.json
```

Откройте [MLflow](http://localhost:5000) и выберите эксперимент `cifar10-v1`.
`make infra-down` остановит сервисы. Запуски останутся в SQLite на томе `mlflow-db`,
артефакты — в бакете `mlflow`, а данные и модели — в бакете `S3_BUCKET`. Параметры
подключения задаются в `.env`, который при первом запуске создаётся из `.env.example`.

Серия начинается с линейного классификатора из `configs/baseline.json`. Затем запускаются все
комбинации из `configs/grid.json` на базе `configs/cnn.json`. Пути к базовым конфигам задаются
относительно файла сетки. Для проверки другой гипотезы поменяйте значения сетки, например
`train.lr`, и повторите `make experiments`. Каждый запуск получает отдельный контейнер и имя
с идентификатором серии. Контейнеры используют общий кеш версии данных. При первом чтении
проверяются SHA-256 разметки, статистик и изображений из ДЗ №2.

Для одного запуска передайте путь к JSON-конфигу. Например, после `make infra-up`:

```bash
docker compose run --rm -T train /dev/stdin < configs/cnn.json
```

Для следующего одиночного запуска укажите новое `run_name`. В MLflow сохраняются параметры,
коммит, метрики по эпохам и матрица ошибок `val_confusion.csv` лучшей эпохи (строки — истинные
классы, столбцы — предсказанные). В `s3://<S3_BUCKET>/models/<experiment_name>/<run_name>/`
лежат веса `model.pt`, конфиг `config.json` и итоговые метрики `metrics.json`.
Если скачиваете артефакты Python-клиентом MLflow с хоста, задайте
`MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`. Тогда запросы пройдут через MLflow
на localhost. Адрес RustFS `s3:9000` доступен внутри сети Compose.

### Результаты на CIFAR-10 v1

Для всех запусков использованы одни и те же 12 000 случайно выбранных обучающих примеров
(seed 42), все 5 000 примеров val и 10 000 примеров test. Обучение шло четыре эпохи на CPU
с Adam и кросс-энтропией. CNN состоит из двух свёрточных слоёв с 16 и 32 каналами. Лучший
чекпоинт каждого запуска выбран по минимуму val loss. Оценка на test выполнена после загрузки
этого чекпоинта.

Серия `2cba0f6cb23f`, коммит `d8abac5`. Строки CNN упорядочены по val loss.

| Модель | lr | Batch size | Эпоха | Val loss | Val accuracy | Val macro-F1 | Test loss | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Линейная (baseline) | 0.001 | 128 | 1 | 1,8641 | 37,48% | 0,3612 | 1,8846 | 36,52% | 0,3507 |
| **CNN (выбрана)** | 0.003 | 64 | 4 | 1,1254 | 60,52% | 0,6007 | 1,1432 | 60,77% | 0,6017 |
| CNN | 0.003 | 128 | 4 | 1,1644 | 58,90% | 0,5886 | 1,1723 | 59,44% | 0,5917 |
| CNN | 0.001 | 64 | 4 | 1,1923 | 58,32% | 0,5759 | 1,2124 | 58,25% | 0,5739 |
| CNN | 0.001 | 128 | 4 | 1,2562 | 55,74% | 0,5572 | 1,2657 | 55,31% | 0,5528 |
| CNN | 0.0003 | 64 | 4 | 1,3464 | 52,64% | 0,5224 | 1,3561 | 52,43% | 0,5174 |
| CNN | 0.0003 | 128 | 4 | 1,4320 | 49,64% | 0,4947 | 1,4399 | 48,97% | 0,4862 |

Выбрана CNN с `lr=0.003` и батчем 64 на четвёртой эпохе. Она дала наименьший val loss
(1,1254) среди шести конфигураций и подняла val accuracy с 37,48% у линейной модели до
60,52%. На test сохранённый чекпоинт достиг accuracy 60,77% и macro-F1 0,6017.

## Serving

Triton обслуживает выбранную по val loss CNN из эксперимента `cifar10-v1`, запуск
`cnn-lr-0.003-batch_size-64-2cba0f6cb23f-5`. Имя модели в Triton — `cifar_cnn`,
версия — `1`. В [конфиге serving](configs/serving.json) заданы префикс запуска в S3,
имя и версия модели. Экспорт читает путь к датасету из сохранённого конфига обучения.
Для этого запуска он берёт статистики и порядок классов из `processed/cifar10/v1`.

### Запуск и запрос

Если в хранилище сохранились результаты ДЗ №3, из чистого клона достаточно выполнить

```bash
make setup
make export
make serve-up
curl -fsS http://127.0.0.1:8080/health
```

Для **пустого S3** сначала пройдите разделы «Данные» и «Эксперименты». В новой серии
имена запусков получат другой суффикс. Укажите в `configs/serving.json` префикс CNN,
выбранной по val loss в этой серии, затем выполните `make export` и `make serve-up`.
В S3 должны присутствовать `model.pt`, `config.json`, `metrics.json` и версия датасета.

`make export` сравнивает логиты PyTorch и ONNX Runtime для батчей 1 и 64. Граф и
конфигурация Triton появляются в `model_repository/`, статистики и классы —
в `data/processed/serving/`. Для небольшой CNN выбран один экземпляр на CPU с одним
потоком ONNX Runtime. Так модель оставляет ядра для декодирования изображений и HTTP.
При одновременных запросах Triton ждёт до 500 мкс, чтобы собрать батч до 64 изображений.

Обёртка принимает PNG и JPEG в поле `file`. Например, скачайте первую картинку test:

```bash
uv run --locked python - <<'PY'
import os
from mlops_practice.s3 import make_client

client = make_client()
client.download_file(os.environ["S3_BUCKET"], "processed/cifar10/v1/images/test_00000.png",
                     "data/processed/serving/test_00000.png")
PY
curl -fsS -F 'file=@data/processed/serving/test_00000.png' http://127.0.0.1:8080/predict
```

Для `test_00000.png` модель возвращает `class_id=3`, `class_name=cat` и вероятность
0,776577 для этого класса. В JSON также входят вероятности всех десяти классов,
`model_name` и `model_version`. Для пустого или повреждённого файла API возвращает HTTP 422.
При недоступной версии модели `/health` возвращает HTTP 503. Порты Triton доступны
на localhost: HTTP 8000, gRPC 8001, метрики 8002.

### Сверка с обучением и нагрузочный тест

`make verify` отправляет все 10 000 test PNG через `/predict`. Скрипт сверяет SHA-256
разметки и изображений и читает эталонные значения из `metrics.json` выбранного запуска.
Loss — среднее значение `-log(p_true)`, accuracy и macro-F1 вычисляются по предсказанным
классам. Настроить абсолютные допуски можно через
`make verify VERIFY_ARGS="--loss-atol 1e-5 --accuracy-atol 0 --macro-f1-atol 1e-7"`.
Для accuracy требуется точное совпадение. Для loss допуск учитывает округление FP32
логитов и разный порядок суммирования. Допуск macro-F1 учитывает округление при усреднении
по десяти классам в PyTorch. Превышение любого допуска даёт ненулевой код завершения.

Результаты для выбранного чекпоинта на `processed/cifar10/v1`:

| Метрика | Обучение | Сервис | Абсолютная разница | Допуск |
|---|---:|---:|---:|---:|
| Loss | 1,143180151 | 1,143180140 | 1,13 × 10⁻⁸ | 10⁻⁵ |
| Accuracy | 0,607700000 | 0,607700000 | 0 | 0 |
| Macro-F1 | 0,601655662 | 0,601655655 | 6,66 × 10⁻⁹ | 10⁻⁷ |

При контрольной подмене статистик на mean = (0, 0, 0) и std = (1, 1, 1) accuracy упала
до 18,43%. Проверка обнаружила превышение всех трёх допусков и завершилась с кодом 1.

`make load-test` запускает по очереди 1, 2, 5 и 10 workers. На каждой ступени идут
50 запросов прогрева и 1000 измеренных запросов. Для собственной серии, например,
выполните `make load-test LOAD_ARGS="--workers 1 4 8 --requests 2000 --seed 7"`.
Скрипт перезаписывает [отчёт о нагрузке](reports/load_test.md) и сохраняет сырые замеры
отдельных запросов в `data/interim/serving/load_test.csv`.

`make serve-down` останавливает контейнеры и сохраняет данные в S3. После остановки
`make serve-up` снова запускает хранилище, Triton и API с текущим экспортом.

## Демо

Перетащите PNG или JPEG в окно браузера, нажмите «Выбрать файл» или выберите один из
четырёх примеров из test. Рядом с изображением появятся пять наиболее вероятных классов
в процентах, имя модели и её версия.

Для запуска нужны Docker с Compose и артефакты ДЗ №2–3 в S3. Если хранилище пустое,
сначала подготовьте данные и чекпоинт по разделу [Serving](#serving). Из чистого клона
с сохранённым томом RustFS выполните

```bash
make setup
make export
make demo-up
```

Откройте [демо в браузере](http://127.0.0.1:7860). Порт можно изменить через
`DEMO_PORT` в `.env`. Фронтенд пересылает файл в `POST /predict` обёртки из ДЗ №4.
Её адрес внутри Compose задаёт `WRAPPER_URL` (по умолчанию `http://api:8080`).
`make export` поднимает локальный S3 и сохраняет в `data/processed/serving/demo.json`
порядок классов и четыре PNG разных классов из проверенной тестовой разметки.
Для уже настроенного внешнего S3 используйте `make export EXPORT_STORAGE=`.

![Кошка, загруженная через диалог. Модель поставила cat на первое место с вероятностью 77,7 %.](reports/screenshots/01-upload-cat.jpg)

| Что проверили | Что показало демо |
|---|---|
| [Тестовый корабль, один клик](reports/screenshots/02-example-ship.jpg) | Модель ошиблась. Первым оказался `automobile` (74,2 %), вторым — `ship` (20,3 %). |
| [Тестовая лягушка, один клик](reports/screenshots/03-example-frog.jpg) | Первым оказался `frog` (88,1 %). |
| [Будильник вне CIFAR-10](reports/screenshots/04-outside-cifar-clock.jpg) | Первые два класса — `cat` (34,9 %) и `frog` (28,0 %). |
| [Остановленная обёртка](reports/screenshots/05-api-offline.jpg) | При новом запросе появляется сообщение «Сервис предсказаний недоступен». |

Для будильника модель распределила вероятность между десятью классами, на которых её
обучали. После уменьшения до 32 × 32 пикселей наибольшую оценку получил `cat`.
В списке классов CIFAR-10 нет будильника или категории «другое».

Чтобы повторить проверку ошибки, выполните `docker compose stop api` и нажмите любой
пример. Команда `docker compose up -d --wait api` восстановит обёртку. По окончании
выполните `make demo-down`, а для остановки локального S3 — `make s3-down`.

## Project Organization

```
├── Makefile           <- Commands: `make setup`, `make check`, `make data`, ...
├── docker-compose.yml <- RustFS, MLflow tracking server and training containers
├── .env.example       <- Example S3 settings; copy to .env (not committed)
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- Project documentation.
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project metadata, dependencies and tool configuration (ruff, mypy)
├── uv.lock            <- Locked dependency versions (committed)
├── .python-version    <- Pinned Python version used by uv
│
├── .pre-commit-config.yaml <- Git hooks: ruff, mypy, nbstripout
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── scripts
│   └── debug_tools.py <- Debug script for trying out the linter and type checker
│
└── mlops_practice     <- Source code for use in this project.
    ├── __init__.py    <- Makes mlops_practice a Python module
    ├── py.typed       <- Marks the package as typed (PEP 561)
    ├── s3.py          <- S3 client and helpers (existence checks, parallel upload)
    ├── ingest.py      <- Block 2: CIFAR-10 archive -> S3 raw/
    ├── download.py    <- 3.1: S3 raw/ -> data/raw/
    ├── convert.py     <- 3.2: pickle -> PNG images + JSON annotations
    ├── split.py       <- 3.3: stratified train/val split
    ├── stats.py       <- 3.4: per-channel normalization stats
    ├── publish.py     <- 3.5: versioned upload to S3 with manifest
    ├── metrics.py     <- Descriptive statistics
    └── preprocessing.py <- Feature scaling helpers
```

--------
