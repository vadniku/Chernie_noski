# AvitoClassic — listwise-ранжирование объявлений

Решение задачи **AvitoClassic** (буткемп DS Bootcamp): для каждого поискового
запроса нужно упорядочить показы объявлений по вероятности действия
пользователя. Метрика — **NDCG@10**, усреднённая по выдачам, в которых был хотя
бы один положительный `target`; при равных скорах выше идёт объявление с
лексикографически меньшим `item_id`.

Используются только предоставленные данные (`train.csv.gz`, `test.csv.gz`,
`sample_submission.csv`) и детерминированные признаки, вычисляемые из их полей.
Внешние предобученные модели (включая `intfloat/multilingual-e5-small`, далее
E5), внешние данные и будущие метки не используются.

## Результаты

Основной протокол — day-4 validation: обучение на train-днях 0–3, проверка на
дне 4 (646 811 строк, 19 084 поиска, 6 397 активных поисков).

| Модель / режим | Day-4 validation NDCG@10 |
|---|---:|
| **Listwise Transformer, 11 seed, snapshot epochs 3–8 (финал)** | **0.30835827** |
| Listwise Transformer, 11 seed, выбор лучшей эпохи | 0.30629938 |
| CatBoost v3, 3 seed | 0.30198629 |
| LightGBM v3, 3 seed | 0.29646514 |
| Старый causal v2 blend с E5 (исторический, нарушает ограничение) | 0.30799447 |

- Финальное обучение: дни 0–4, только поиски с положительным `target`
  (1 052 596 строк, 31 292 поиска). На day-4 validation итоговое решение выше
  старого E5-бленда на `+0.00036380`.
- **Исторические результаты Stepik (новых отправок в текущей проверке не
  было).** Ранее отправленный упакованный сабмит получил NDCG@10 `0.30359094`
  на 10 466 выдачах. Для старого E5-сабмита в прежних записях проекта указан
  `0.30378816` (те же 10 466 выдач); независимого лога ответа Stepik в архиве
  нет. Оба значения — исторические записи, а не результат, перепроверенный
  текущим прогоном или воспроизводимый из git-архива.
- Простые альтернативы (dropout 0.2, попарные/hybrid/recency-loss, ширина 96,
  другие агрегации эпох и seed) проверены на day-4 и на втором временном фолде
  day-3: устойчивого улучшения выше шума они не дали, поэтому финальный рецепт
  оставлен без изменений (`docs/EXPERIMENTS.md`,
  `reports/experiments_summary.json`).
- Аудит `pipeline/audit.py` выполнен в рабочей копии с reference-артефактами
  (в git-архив они не входят): **17/17 проверок OK** (`reports/audit_report.json`,
  `passed: true`). Упаковка top-10 проверена `pipeline/verify_submission.py`:
  979 632 строки, 29 368 поисков, 287 393 индекса, ширина 1 байт.

## Пайплайн

```
train.csv.gz / test.csv.gz
  │
  ├─ 1. src/avito_ranker/retrieval_signals.py
  │       BM25 + char 3–5 n-gram признаки (без моделей и меток)
  │
  ├─ 2. python -m pipeline.build_features
  │       табличные, текстовые, within-search и временные базовые признаки
  │
  ├─ 3. python -m pipeline.causal_features
  │       expanding-window агрегаты и target encodings по прошлым дням
  │
  ├─ 4. python -m pipeline.train
  │       один listwise Transformer, 11 seed, snapshot averaging эпох 3–8
  │
  ├─ 5. src/avito_ranker/pack_submission.py + pipeline.verify_submission
  │       упаковка top-10 и проверка
  │
  └─ pipeline/out/submission.csv  +  pipeline/out/submission-top10.txt
```

### 1. Лексические retrieval-признаки

`src/avito_ranker/retrieval_signals.py` считает только по `query` и `title`:

- `bm25_words` — BM25 по словам заголовка (`k1=1.2`, `b=0.75`); IDF и средняя
  длина заголовка фиксируются по train-дням 0–3;
- `char_3_5_cosine` — косинус множеств символьных 3–5-грамм запроса и заголовка;
- `char_3_5_query_coverage` — доля n-грамм запроса, найденная в заголовке.

Кэши пишутся рядом с CSV: `data/train.csv.gz.retrieval_train0_3.parquet` и
`data/test.csv.gz.retrieval_train0_3.parquet`.

### 2. Признаки: 138 непрерывных + 2 категориальных

- **42 базовых табличных/производных:** `pctr`, `item_age_days`, поведение
  пользователя (просмотры за 7 дней, давность, доля категории, медианная цена),
  `log_price`, `log_age`, лог-преобразования просмотров, флаги/декей по
  времени, `pctr_logit`, относительные признаки пользователя, а также
  within-search признаки для `pctr`, `log_price`, `log_age`.
- **27 попарных текстовых/лексических:** 10 `text_signals` (точное совпадение,
  вхождение фразы, покрытие/Jaccard слов, покрытие и конфликт чисел и
  «модельных» токенов), 3 retrieval-признака (BM25, char n-граммы) и 14
  дополнительных лексических (длины, покрытие заголовка, Dice,
  `starts_with_query`, `first_word_match`, `exact_set`, числа, флаги наличия
  подстроки `скрыто` — маркер `[скрыто]` и словоформы).
- **27 поисково-относительных:** для 6 сигналов (`bm25_words`,
  `char_3_5_cosine`, `text_word_coverage`, `txt_title_coverage`,
  `text_number_coverage`, `txt_starts_with_query`) — ранг, отставание от
  максимума, отклонение от медианы и z-score внутри поиска (24 признака),
  плюс `bm25_minus_median`, `grp_any_item_view`, `grp_sum_item_view`.
- **14 причинных агрегатов по прошлым дням:** `category_freq`, `location_freq`,
  отклонения `log_price`/`pctr`/`log_age` от медиан категории и локации,
  частоты запросов (`query_freq_rows/searches/days`), частоты заголовков и
  товаров (`title_freq_rows`, `item_freq_rows`, `item_freq_searches`).
- **28 причинных target encodings и производных:** сглаженные TE для
  query/item/title/cat/loc/catloc (`gain`, `click`, `contact`, `count`,
  `seen`), разности (`te_item_gain_minus_cat`, `te_query_gain_minus_cat`,
  `te_title_gain_minus_query`) и within-search производные.
- **2 категориальных:** `category`, `location_id` (обучаемые эмбеддинги
  размерности 8).
- Служебные `search_id`, `item_id`, `group`, `day`, `target`, `is_test` и
  ID-коды (`*_code`) в модель не подаются; коды используются только как ключи
  для TE/агрегатов и удаляются из финальных таблиц модели.

Промежуточные base-таблицы (`pipeline/cache/train_base.parquet`,
`test_base.parquet`) содержат 132 колонки; 8 из них (`price`, `user_other_views`,
`item_recency_missing`, `logcat_recency_missing`, `item_hours_decay_168`,
`item_viewed_72h`, `price_below_user_median`, `search_size`) не входят в схему
Transformer и остаются в таблицах признаков как промежуточные колонки.
Финальные таблицы (`pipeline/cache/train_features.parquet`,
`test_features.parquet`) содержат 179 колонок: 138 отобранных непрерывных
признаков модели, 2 категориальных, 6 служебных (`search_id`, `item_id`, `day`,
`target`, `is_test`, `group`) и 33 неиспользуемых моделью признаковых колонки
(8 промежуточных base и 25 TE-производных). ID-коды из финальных таблиц
удалены.

Перед подачей в модель числовые признаки проходят знаковый `log1p` для
скошенных колонок, стандартизацию по среднему/стандартному отклонению
обучающих строк и клиппирование в `[-10, 10]`. Пропуски заменяются на 0 и
дополнительно кодируются 138 бинарными missing-флагами. Итого на вход
Transformer подаётся 276 числовых колонок + 2 категориальных признака.
В `log_item_hours` и `log_logcat_hours` отсутствие истории исторически
записано как `-inf` (`log1p(-1)`); `prepare_numeric` заменяет любые
бесконечности на NaN, после чего пропуск кодируется missing-индикатором.

### 3. Причинность и границы признаков

- Для строки train дня `d` все агрегаты и target encodings используют только
  строки дней `< d` (expanding window); для test используются только
  train-дни 0–4.
- Для дня 0 44 базовые target-зависимые колонки (14 агрегатов и 30 TE) равны
  нулю. Их разности (`*_minus_*`, `*_grp_diff`) тоже нулевые; `*_grp_z` равны
  нулю для поисков из 2+ кандидатов и NaN для одиночных, а `*_grp_rank` при
  равных значениях равны среднему рангу (около 0.5; 1.0 для одиночного
  кандидата), а не нулю.
- Это подтверждено независимым численным пересчётом в аудите:
  `max_abs_diff = 0.0` для дней 1–4 и test.
- **Глобальные агрегаты не попадают в финальную модель.** `pipeline/build_features.py`
  считает 14 unsupervised-агрегатов (частоты и медианы категорий, локаций,
  запросов, заголовков и товаров) по объединённым train+test, но
  `pipeline/causal_features.py` заменяет все эти 14 колонок
  expanding-window версиями по прошлым дням. В финальных таблицах и у модели
  остаются только причинные версии.
- **BM25 IDF и средняя длина заголовка** фиксируются по train-дням 0–3 (без
  меток) и используются для всех строк, включая train-дни 0–2 и test. Это не
  утечка целевой переменной, но для ранних train-строк не строгая
  point-in-time статистика; внешние данные не используются.
- **Исходные `user_*` поля** (`user_views_7d`, `user_item_views_7d`,
  `user_logcat_views_7d`, `user_item_hours_since_view`,
  `user_logcat_hours_since_view`, `user_logcat_median_view_price_7d` и др.)
  берутся из предоставленного датасета как есть. Их внутренняя временная
  семантика в условии не документирована; аудит проверяет только производные
  агрегаты и target encodings, а не происхождение исходных колонок.
- **Флаги `txt_redacted_query` / `txt_redacted_title`** исторически проверяют
  подстроку `скрыто` после `casefold` в исходном тексте, а не только маркер
  `[скрыто]`: они срабатывают и на словоформах вроде «скрытого». При этом
  `normalize_text` удаляет только маркер `[скрыто]`. Семантика сохранена как в
  финальных reference-таблицах и закреплена тестом.
- **Within-search признаки** (ранги, z-score, отклонения от медианы/максимума)
  считаются в пределах одного поиска по его же кандидатам и доступны на
  инференсе; это не глобальные статистики по train+test.
- Метки test и будущих дней, внешние данные и предобученные модели не
  используются.

### 4. Модель и обучение

`src/avito_ranker/listwise_transformer.py`, класс `ListwiseRanker`:

```
276 числовых (138 значений + 138 missing-флагов)
  + 2 категориальных эмбеддинга по 8 = 16
  → Linear(292, 64) → GELU → LayerNorm(64)
  → TransformerEncoder: 2 слоя, d_model=64, nhead=4,
    dim_feedforward=128, dropout=0.1, GELU, norm_first=True, batch_first=True
  → LayerNorm(64) → Linear(64, 1) → скор для каждого кандидата в поиске
```

- Позиционного кодирования нет; модель обрабатывает всех кандидатов одного
  поиска совместно, паддинг маскируется через `src_key_padding_mask`.
- Функция потерь — listwise cross-entropy: внутри поиска
  `relevance = target / sum(target)`, логиты проходят `log_softmax`, loss
  усредняется по поискам. Обучение идёт только по поискам с положительным
  `target`.
- Оптимизатор `AdamW(lr=5e-4, weight_decay=1e-3)`, клиппинг нормы градиента
  `1.0`, фиксированно **8 эпох**, батчи до 128 поисков, сгруппированных по
  размеру (`(size - 1) // 8`), с перемешиванием поисков и батчей.
- **11 seed:** `42, 7, 13, 21, 33, 55, 77, 101, 202, 303, 404`.
- **Snapshot averaging:** для каждого seed после эпох 3, 4, 5, 6, 7, 8
  предсказания на нужном наборе строк преобразуются в per-search z-score,
  усредняются по эпохам, затем итоговый скор — среднее по 11 seed.
- Финальное обучение на днях 0–4 заняло ~664 с на RTX 3050 Ti (4 ГБ).

### 5. Упаковка, валидация и аудит

- `src/avito_ranker/pack_submission.py` сортирует кандидатов каждого поиска по
  `score` по убыванию (при равенстве — по `item_id` по возрастанию), берёт
  top-10, кодирует позиции в бинарный поток (`zlib` + `base64`) и пишет
  3-строчный текстовый файл `BOOTCAMP-TOP10-1` с fingerprint кандидатов.
  `pipeline.verify_submission` распаковывает его обратно и сверяет с полным CSV.
- `pipeline/validate.py` воспроизводит day-4 validation тем же рецептом, что и
  финальное обучение: обучение на днях 0–3, проверка на дне 4, 11 seed,
  snapshot epochs 3–8, метрика Stepik; результат пишется в
  `pipeline/artifacts/validation_report.json` (для финального рецепта —
  `0.30835827`).
- `pipeline/audit.py` проверяет текущую реализацию и её артефакты: отсутствие
  E5/semantic-колонок, схему 138+2, выравнивание base/causal-таблиц,
  expanding-window TE и агрегаты независимым пересчётом, соответствие
  `model_info.json`, формат/ключи/конечность/ SHA сабмита (сверка с
  `model_info.json` и зафиксированным SHA) и совпадение сохранённых
  `test_scores.npy` с CSV. Результат — 17 проверок в
  `pipeline/artifacts/audit_report.json`.

## Структура репозитория

| Путь | Назначение |
|---|---|
| `src/avito_ranker/feature_schema.py` | схема 138 непрерывных и 2 категориальных признаков |
| `src/avito_ranker/listwise_transformer.py` | архитектура `ListwiseRanker`, подготовка входов и предсказание |
| `src/avito_ranker/text_signals.py` | лексические признаки запроса и заголовка |
| `src/avito_ranker/retrieval_signals.py` | BM25 и символьные n-граммы, кэши retrieval-признаков |
| `src/avito_ranker/pack_submission.py` | упаковка top-10 сабмита |
| `pipeline/build_features.py` | сборка базовых таблиц признаков и метаданных |
| `pipeline/causal_features.py` | expanding-window агрегаты и target encodings |
| `pipeline/training_utils.py` | метрика NDCG, нормализация, подготовка срезов, обучение seed |
| `pipeline/train.py` | финальное обучение 11 seed и запись `submission.csv` |
| `pipeline/validate.py` | воспроизводимая day-4 validation тем же рецептом |
| `pipeline/audit.py` | аудит схемы, причинности, модели и сабмита |
| `pipeline/verify_submission.py` | проверка упакованного сабмита |
| `tests/` | unit-тесты схемы, метрики, признаков, модели, упаковки и CLI |
| `pyproject.toml` | метаданные проекта, настройки pytest и ruff |
| `docs/PIPELINE.md` | подробное описание пайплайна, признаков и обучения |
| `docs/AUDIT_REPORT.md` | отчёт аудита и таблица проверок |
| `docs/EXPERIMENTS.md` | простые эксперименты на day-4 и day-3 |
| `reports/feature_metadata.json` | метаданные базовых таблиц: признаки, размеры, отсутствие E5 |
| `reports/validation_summary.json` | метрики day-4 validation и выбранный рецепт |
| `reports/model_info.json` | параметры финального обучения и SHA256 сабмита |
| `reports/audit_report.json` | машинно-читаемый результат аудита (`passed: true`) |
| `reports/validation_report.json` | отчёт воспроизводимого запуска `pipeline.validate` |
| `reports/experiments_summary.json` | результаты простых экспериментов |
| `data/README.md` | какие файлы задания положить в `data/` (сами данные не коммитятся) |
| `requirements.txt` | зафиксированные версии зависимостей |
| `requirements-dev.txt` | зависимости для тестов и линтера |

В репозиторий **не входят** (и перечислены в `.gitignore`): исходные данные,
`*.parquet`, кэши признаков, артефакты обучения (`*.npz`, `*.npy`, `*.pt`,
`*.cbm`), логи, полный CSV сабмита, упакованный текст сабмита, `.venv`,
`__pycache__`, `catboost_info`, `.pytest_cache`, `.ruff_cache`.

## Установка

Требуется Python 3.12+; рабочие прогоны и полная day-4 validation выполнены
на Python 3.13. Проверенные версии зависимостей зафиксированы в
`requirements.txt` (torch 2.9.0; в GPU-прогонах использовалась сборка
`2.9.0+cu130`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Для CUDA-сборки `torch` установите его отдельно с индексом PyTorch, затем
установите остальные зависимости:

```powershell
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Для тестов и линтера:

```powershell
python -m pip install -r requirements-dev.txt
```

Если GPU нет, скрипты обучения и валидации можно запустить с `--device cpu`
(будет существенно медленнее).

## Воспроизведение

1. Создайте каталог `data/` и положите туда `train.csv.gz`, `test.csv.gz`,
   `sample_submission.csv` (см. `data/README.md`). Эти файлы не коммитятся.
2. Из корня репозитория выполните команды (PowerShell):

```powershell
# 1) Лексические retrieval-кэши (без моделей и меток)
python -u src\avito_ranker\retrieval_signals.py data\train.csv.gz --train-end 3
python -u src\avito_ranker\retrieval_signals.py data\test.csv.gz --train-end 3 --fit-csv data\train.csv.gz

# 2) Базовые признаки и причинные агрегаты/TE
python -u -m pipeline.build_features
python -u -m pipeline.causal_features

# 3) Финальное обучение: 11 seed, 8 эпох, snapshot averaging эпох 3–8
python -u -m pipeline.train --device cuda

# 4) Упаковка и проверка top-10 сабмита
python -u src\avito_ranker\pack_submission.py pipeline\out\submission.csv --candidates data\test.csv.gz --output pipeline\out\submission-top10.txt
python -u -m pipeline.verify_submission --packed pipeline\out\submission-top10.txt --submission pipeline\out\submission.csv --candidates data\test.csv.gz --sample data\sample_submission.csv

# 5) Воспроизводимая day-4 validation (обучение на днях 0–3)
python -u -m pipeline.validate --device cuda

# 6) Аудит текущей реализации и артефактов
python -u -m pipeline.audit
```

Результаты:

- `pipeline/out/submission.csv` — полный CSV (979 632 строки, колонки
  `search_id,item_id,score`, порядок ключей как в `sample_submission.csv`);
- `pipeline/out/submission-top10.txt` — упакованный файл для отправки
  (261 942 байта).

SHA256 финальных файлов из рабочего прогона:

- `pipeline/out/submission.csv`:
  `0F76C959611DA09556206D3D5AD8240DB906ADF12DD62229C13B3809E867D776`;
- `pipeline/out/submission-top10.txt`:
  `A6972F454416CA33A8D323CB73F6697C82AD0086A0F93C12994A8F6BFA5042D1`.

Контрольный полный прогон текущим кодом в изолированной копии (с готовыми
retrieval-кэшами: `build_features` → `causal_features` → `train` за 591.9 с →
упаковка и проверка) занял 884.7 с и воспроизвёл оба SHA256 байт-в-байт.

> Примечание об аудите и воспроизводимости: `pipeline/audit.py` требует
> исторические reference-таблицы и артефакты обучения (`pipeline/cache/*.parquet`,
> `pipeline/artifacts/*.npy`, `model_info.json`), которые не коммитятся из-за
> размера и бинарного формата. Поэтому **17/17** — зафиксированный результат
> рабочего прогона (`reports/audit_report.json`, `passed: true`), а не проверка,
> которую можно полностью повторить из одного git-архива. Из архива
> воспроизводимы сборка признаков, финальное обучение, day-4 validation,
> упаковка/проверка сабмита и unit-тесты. Подробности —
> `docs/AUDIT_REPORT.md`.

## Тесты и качество кода

```powershell
python -m pytest -q
python -m ruff check .
```

Тесты покрывают схему 138+2, точную метрику NDCG и z-score, нормализацию
входов, лексические/retrieval-признаки, причинные агрегаты и TE, маски и
перестановочную эквивалентность Transformer, подготовку train/validation
срезов, упаковку/проверку сабмита, защиту от дублей ключей и строгие проверки
аудита. Текущий прогон: **41 passed**, `ruff` — без замечаний.

## Документация и отчёты

- `docs/PIPELINE.md` — полное описание пайплайна, признаков, обучения и
  границ причинности.
- `docs/AUDIT_REPORT.md` — отчёт аудита: что и как проверялось, таблица
  результатов, исторические сабмиты.
- `docs/EXPERIMENTS.md` — простые эксперименты на day-4 и day-3: варианты
  dropout/loss/ширины, альтернативные агрегации и вывод не усложнять
  финальное решение.
- `reports/feature_metadata.json` — метаданные базовой таблицы:
  `uses_external_semantic_model: false`, `semantic_features: []`.
- `reports/validation_summary.json` — метрики day-4 для baseline-моделей,
  вариантов snapshot averaging и выбранного рецепта.
- `reports/validation_report.json` — отчёт воспроизводимого запуска
  `pipeline.validate`: протокол, `ensemble_ndcg10`, метрики по seed и
  snapshot-эпохам, время. Повторный полный прогон 11 seed на RTX 3050 Ti занял
  510 с и дал то же `ensemble_ndcg10` (`0.30835827`).
- `reports/model_info.json` — параметры финального обучения, времена по seed,
  SHA256 сабмита.
- `reports/audit_report.json` — 17 машинно-читаемых проверок аудита.
- `reports/experiments_summary.json` — результаты простых экспериментов
  (day-4, day-3, агрегации, итоговое решение).

## Ограничения и оговорки

- Решение намеренно не использует E5 и любые другие предобученные модели или
  внешние данные. В таблицах признаков нет колонок с `e5`/`semantic`.
- **Валидация day-4:** метрика `0.30835827` получена в рабочем
  validation-прогоне; для её воспроизведения добавлен `pipeline/validate.py`.
  Полный 11-seed рецепт на дополнительных временных фолдах (day-2/day-3),
  group bootstrap и кривая качества от числа seed — возможное продолжение, а
  не воспроизводимая из архива часть. Простые альтернативы на day-3 проверены
  отдельно (`docs/EXPERIMENTS.md`).
- **Границы причинности:** target-зависимые признаки строго expanding-window;
  BM25 IDF и средняя длина заголовка фиксируются по train-дням 0–3 (без меток),
  поэтому для ранних train-строк это не строгая point-in-time статистика.
  Исходные `user_*` поля взяты из датасета как есть: их внутренняя временная
  семантика не документирована, аудит проверяет только производные признаки.
  Within-search статистики считаются в пределах одного поиска по его же
  кандидатам.
- **Stepik:** значения `0.30359094` (итоговый сабмит) и `0.30378816`
  (исторический E5-сабмит) — записи о ранее отправленных файлах; в текущей
  работе новых отправок не было, отдельного локального лога ответа Stepik в
  репозитории нет.
