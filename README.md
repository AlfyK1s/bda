# Прогнозирование оттока телеком-абонентов (MLOps Pipeline 6.2)

Воспроизводимый ML-конвейер бинарной классификации оттока телеком-абонентов на основе агрегированных данных CDR и обращений в поддержку (`features.parquet` + `churn_truth.csv`, 198 508 записей, 22 числовых признака).

Проект доведён от исследовательского прототипа до эксплуатационного состояния: внедрены модульные и data-тесты (`pytest`), адаптивный quality gate (`pandera`), механизм повторных попыток (`@retry`), версионирование кода, экспериментов и данных (`Git` + `MLflow` + `DVC`), контейнеризация (`Docker Compose`: `pipeline` + `PostgreSQL` + `Metabase`) и `CI` (`GitHub Actions`).

## Результаты модели (`RandomForestClassifier`)

| Метрика | Значение | Комментарий |
|---|---|---|
| **Val ROC-AUC** | **0.9747** | Стабильное качество на валидационной выборке |
| **Test ROC-AUC** | **0.9742** | Высокая разделяющая способность при ранжировании оттока |
| **Test Recall** | **0.9212** | Выявляется 92.1% реально уходящих абонентов |
| **Test F1** | **0.7175** | Баланс полноты и точности при `class_weight="balanced"` |
| **Test Precision** | **0.5875** | Зона улучшения через подбор бизнес-порога вероятности |
| **Время обучения** | **2.03 сек** | 100 деревьев, `max_depth=10`, 22 числовых признака |
| **Тесты (`pytest`)** | **3 / 3 passed** | Unit (preprocess, идемпотентность) + data-тест схемы |

## Архитектурная схема

Графическая версия схемы: [`docs/architecture.png`](docs/architecture.png)

```mermaid
flowchart LR
    subgraph Data["Данные и версионирование (DVC)"]
        RAW["data/features.parquet\n+ data/churn_truth.csv"]
        DVC["DVC Remote\n(Koofr WebDAV)"]
        RAW <-->|dvc push / pull| DVC
    end

    subgraph Pipeline["Контейнер pipeline (src/pipeline.py)"]
        LOAD["load_data_safe\n(@retry 1→2→4 сек)"]
        QG["Quality Gates\n(Pandera + пропуски ≤ 5%)"]
        PREP["preprocess\n(clip -1, split 60/20/20, StandardScaler)"]
        TRAIN["train_model + evaluate\n(RandomForestClassifier)"]
        LOAD --> QG --> PREP --> TRAIN
    end

    subgraph Storage["Артефакты и аналитика"]
        ART["artifacts/model_6.2/\n(best_model.pkl, scaler.pkl,\nfeatures.json, metrics.json)"]
        MLF["MLflow Tracking\n(artifacts/mlflow.db)"]
        DB[("PostgreSQL (db)\nmodel_metrics,\nchurn_predictions")]
        BI["Metabase (bi)\nhttp://localhost:3000"]
    end

    subgraph CI["CI/CD"]
        GHA["GitHub Actions\n(pytest + docker build)"]
    end

    RAW --> LOAD
    TRAIN --> ART
    TRAIN --> MLF
    TRAIN -->|SQLAlchemy| DB
    DB --> BI
    GHA -.->|on push| Pipeline
```

## Установка и получение данных

1. Клонируйте репозиторий и создайте виртуальное окружение:
```bash
git clone https://github.com/AlfyK1s/bda.git
cd <repo>
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Получите версионируемый датасет через DVC:
```bash
pip install dvc dvc-webdav
dvc remote modify --local koofr user "<ваш_email>"
dvc remote modify --local koofr password "<пароль_приложения>"
dvc pull
```
> *Примечание:* в качестве DVC remote использован WebDAV (Koofr) вместо встроенного `dvc-gdrive` из-за блокировки стандартного OAuth-приложения DVC со стороны Google.

## Запуск

### 1. Запуск тестов
```bash
pytest -v
```
Тесты работают на синтетических датафреймах (не требуют загрузки `features.parquet`), проверяют удаление отрицательных длительностей в `preprocess`, идемпотентность сохранения артефактов и срабатывание quality gate на битых данных.

### 2. Локальный запуск конвейера
```bash
python -m src.pipeline
```

### 3. Полный запуск через Docker Compose (`pipeline` + `db` + `bi`)
```bash
docker compose up --build
```
После завершения сервиса `churn_pipeline` результаты (`model_metrics`, `churn_predictions`) записываются в PostgreSQL и доступны для визуализации в Metabase:
* **Metabase UI:** `http://localhost:3000`
* **Подключение PostgreSQL из Metabase:** Host `db`, Port `5432`, DB `churn_db`, User `postgres`, Password `example`.

## Артефакты

После запуска конвейера формируются следующие артефакты (исключены из Git через `.gitignore`):
* `artifacts/model_6.2/best_model.pkl` — обученная модель `RandomForestClassifier`
* `artifacts/model_6.2/scaler.pkl` — обученный `StandardScaler`
* `artifacts/model_6.2/features.json` — список 22 отобранных числовых признаков
* `artifacts/model_6.2/metrics.json` — итоговые метрики качества и время обучения
* `artifacts/mlflow.db` — база экспериментов MLflow (`churn_6.2`)
* `artifacts/pipeline_6.2.log` — журнал выполнения конвейера
* Таблицы `model_metrics` и `churn_predictions` в PostgreSQL
* Презентация защиты: [`docs/presentation.pdf`](docs/presentation.pdf)

## Структура репозитория

```text
.
├── .dvc/                     # Конфигурация DVC (Koofr WebDAV remote)
├── .github/workflows/ci.yml  # CI: pytest + docker build -t churn-pipeline .
├── data/
│   ├── features.parquet.dvc  # Метаданные датасета под контролем DVC
│   └── churn_truth.csv       # Целевая переменная оттока
├── docs/
│   ├── architecture.png      # Архитектурная схема конвейера
│   └── presentation.pdf      # Презентация защиты (6 слайдов, шаблон РТК ИТ)
├── src/
│   ├── config_6.2.json       # Конфигурация путей, модели и артефактов
│   └── pipeline.py           # Конвейер 6.2 (retry, pandera, MLflow, Postgres)
├── tests/
│   └── test_pipeline.py      # 3 автотеста (unit + data)
├── Dockerfile
├── docker-compose.yml        # Сервисы: pipeline + postgres:16 + metabase
├── pytest.ini
├── requirements.txt
└── README.md
```