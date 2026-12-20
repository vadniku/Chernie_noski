# Аудит решения AvitoClassic (без E5; target-зависимые признаки причинные)

Дата рабочего прогона: 19.12.2026; повторный аудит: 20.12.2026. Скрипт:
`pipeline/audit.py` (запуск в рабочей копии проекта: `python -u -m
pipeline.audit`), машинно-читаемые результаты:
`pipeline/artifacts/audit_report.json` (в репозитории сохранена копия
`reports/audit_report.json`, `passed = true`). Упакованный сабмит отдельно
проверен `pipeline/verify_submission.py`.

## Итог

**Аудит пройден: 17 из 17 проверок `OK`.** Это результат прогона в копии
проекта с reference-артефактами (полные таблицы признаков, `model_info.json`,
`test_scores.npy`). Из одного git-архива аудит целиком не повторяется: для него
нужны таблицы `pipeline/cache/` и артефакты `pipeline/artifacts/`, которые не
коммитятся из-за размера и бинарного формата.

| Проверка | Результат |
|---|---|
| `feature_metadata.json`: `uses_external_semantic_model=false`, `semantic_features=[]` | OK |
| В `train_features.parquet` нет колонок с `e5`/`semantic` | OK |
| В `test_features.parquet` нет колонок с `e5`/`semantic` | OK |
| Наборы колонок train/test идентичны (179 колонок) | OK |
| Feature set Transformer: 138 continuous + 2 categorical (`category`, `location_id`), без E5 | OK |
| Выравнивание строк base/causal (train 3 241 272, test 979 632) | OK |
| Day 0: 44 target-зависимые колонки (агрегаты + TE) ровно нули; 11 разностных производных тоже нули | OK |
| Test base/causal выровнены по строкам (979 632) | OK |
| Expanding-window TE воспроизведён независимым пересчётом для train-дней 1–4 и test (max abs diff = 0.0) | OK |
| Expanding-window агрегаты/медианы/частоты воспроизведены для train-дней 1–4 и test (max abs diff = 0.0) | OK |
| `model_info.json` соответствует рецепту: 138+2, 11 seed, 8 эпох, snapshot 3–8, дни 0–4, day-4 `0.30835827` | OK |
| Финальный `submission.csv`: ровно `search_id,item_id,score`, 979 632 строки, ключи и порядок как в `sample_submission.csv`, дубликатов нет | OK |
| Все score конечны, std = 0.9268, mean ≈ −1.8e−19, уникальных 978 193 | OK |
| SHA256 сабмита совпадает с `model_info.json` и зафиксированным артефактом | OK |
| `test_scores.npy` имеет форму (979 632,) и конечные значения | OK |
| Сохранённые `test_scores.npy` совпадают с CSV сабмита (max abs diff = 2.37e−7, float32) | OK |

На дне 0 `*_grp_rank` не нулевые (средний ранг около 0.5; 1.0 для одиночного
кандидата), а `*_grp_z` равны нулю для поисков из 2+ кандидатов и NaN для
одиночных; это ожидаемая часть определения within-search признаков.

Удалённые из истории E5-колонки (в текущих таблицах отсутствуют):
`query_title_e5_cosine`, `query_title_e5_rank`,
`query_title_e5_cosine_grp_rank`, `query_title_e5_cosine_gap_max`,
`query_title_e5_cosine_diff_median`, `query_title_e5_cosine_grp_z`,
`e5_minus_median`.

## Метрика (day-4 validation, train на днях 0–3, без E5)

| Вариант | Day-4 NDCG@10 |
|---|---:|
| **Финальный snapshot Transformer: 11 seed, эпохи 3–8** | **0.30835827** |
| Transformer, 11 seed, выбор лучшей эпохи | 0.30629938 |
| CatBoost v3 (ансамбль 3 seed) | 0.30198629 |
| LightGBM v3 (ансамбль 3 seed) | 0.29646514 |
| Старый causal v2 blend (с E5) — исторический, **нарушает требование** | 0.30799447 |

Прирост финального решения над старым E5-ансамблем на том же протоколе:
**+0.00036380** (0.30835827 − 0.30799447), при этом решение проще (одна
модель, один набор признаков) и не использует внешние модели.

Воспроизводимый расчёт метрики: `python -u -m pipeline.validate --device cuda`
(отчёт пишется в `pipeline/artifacts/validation_report.json`). Оговорка о
методологии: рецепт (snapshot epochs 3–8, 11 seed, отбор признаков) выбирался
по day-4 validation, поэтому оценка `0.30835827` является слегка оптимистичной,
как и у сравниваемого старого blend. Бленды с LightGBM/CatBoost (до ~0.3093)
отклонены как нестабильные и усложняющие пайплайн.

## Финальное обучение и сабмит

- Обучение: `pipeline/train.py`, все положительные поиски train-дней 0–4:
  1 052 596 строк / 31 292 поиска; 11 seed
  (`42, 7, 13, 21, 33, 55, 77, 101, 202, 303, 404`), 8 эпох, AdamW
  (`lr=5e-4`, `weight_decay=1e-3`), listwise cross-entropy, clip grad norm 1.0.
- Предсказание test: 979 632 строки / 29 368 поисков; для каждого seed
  per-search z-score после эпох 3–8, усреднение снимков, затем усреднение по
  11 seed. Время обучения — 664.1 с (GPU RTX 3050 Ti).
- `pipeline/out/submission.csv`: 69 206 579 байт,
  SHA256 `0F76C959611DA09556206D3D5AD8240DB906ADF12DD62229C13B3809E867D776`.
- Упакованный файл `pipeline/out/submission-top10.txt` (внешний файл для
  отправки, в репозиторий не входит): 261 942 байта,
  SHA256 `A6972F454416CA33A8D323CB73F6697C82AD0086A0F93C12994A8F6BFA5042D1`;
  проверка `pipeline.verify_submission` — `OK` (979 632 строки, 29 368
  поисков, 287 393 индекса, ширина 1 байт, top-10 round-trip и fingerprint
  совпадают).
- В ходе текущего рабочего прогона новых отправок на Stepik не было.
  Ранее отправленный итоговый сабмит получил NDCG@10 `0.30359094` на 10 466
  выдачах; для старого E5-сабмита в прежних записях проекта указан
  `0.30378816`. Это исторические записи, а не результат, перепроверенный
  аудитом; отдельного локального лога ответа Stepik в архиве нет.

## Исторические сабмиты (для справки)

| Сабмит | Байт | SHA256 | Статус |
|---|---:|---|---|
| Итоговый упакованный top-10 | 261 942 | `A6972F45…BFA5042D1` | **финальный, соответствует требованиям** |
| Исторический causal v2 (E5) | 262 002 | `92A95E18…F22689E44B` | исторический, использует E5 (внешняя модель) |
| Исторический causal v1 | 261 978 | `209F0CF0…FE08460D` | исторический |
| Ранний baseline | 262 002 | `B930060F…AC91303EA` | исторический |

## Границы причинности и «внешних источников»

- **Target-зависимые признаки** (TE и агрегаты/частоты/медианы с метками)
  строго expanding-window: строка train дня `d` видит только дни `< d`,
  день 0 — нейтральные нули, test — только train-дни 0–4. Это подтверждено
  независимым численным пересчётом (diff = 0.0).
- **Глобальные агрегаты base-таблицы заменены причинными версиями.**
  `pipeline/build_features.py` считает 14 unsupervised-агрегатов (частоты и
  медианы `category`/`location_id`/запросов/заголовков/товаров по train+test),
  но `pipeline/causal_features.py` заменяет все эти 14 колонок
  expanding-window версиями по прошлым дням. В финальных таблицах и у модели
  глобальных статистик train+test нет.
- **BM25 IDF и средняя длина заголовка** фиксируются по train-дням 0–3 без
  меток и используются для всех строк, включая train-дни 0–2 и test. Это не
  target leakage, но для ранних train-строк не строгая point-in-time статистика.
- **Исходные `user_*` поля** (`user_views_7d`, `user_item_views_7d`,
  `user_logcat_views_7d`, `user_item_hours_since_view`,
  `user_logcat_hours_since_view`, `user_logcat_median_view_price_7d` и др.)
  берутся из предоставленного датасета как есть; их внутренняя временная
  семантика в условии не документирована. Аудит проверяет только производные
  агрегаты и target encodings, но не может независимо подтвердить
  point-in-time корректность исходных пользовательских колонок.
- **Within-search признаки** (ранги, z-score, отклонения от медианы/максимума)
  считаются в пределах одного поиска по его же кандидатам и доступны на
  инференсе; это не глобальные статистики по train+test.
- **E5-признаки** полностью исключены из таблиц, метаданных, feature set
  модели и финального сабмита; пайплайн не импортирует семантические модели и
  не читает E5-кэши.
- **Флаги `txt_redacted_query` / `txt_redacted_title`** исторически проверяют
  подстроку `скрыто` после `casefold` в исходном тексте (включая словоформы
  вроде «скрытого»), а не только маркер `[скрыто]`; `normalize_text` удаляет
  только маркер `[скрыто]`. Семантика сохранена как в reference-таблицах и
  закреплена тестом.
- **Лог-признаки давности:** в `log_item_hours` и `log_logcat_hours` отсутствие
  истории записано как `-inf` (`log1p(-1)`); `prepare_numeric` заменяет
  бесконечности на NaN, после чего пропуск кодируется missing-индикатором.
- Коды идентификаторов (`query_code`, `title_code`, `item_code`,
  `category_code`, `location_code`, `cat_loc_code`) в модель не входят. В
  финальных таблицах `train_features.parquet` / `test_features.parquet` они
  удалены и остаются только в промежуточных base-таблицах как ключи для
  расчёта агрегатов и TE.

## Исправления по итогам аудита (без изменения ML-рецепта и артефактов)

- `build_features.load_base_frame`: тавтологическая проверка кодов групп
  заменена реальной проверкой дублей пар `(search_id, item_id)`; `target` для
  test сразу создаётся как `float32`, что сохраняет dtype и убирает
  `FutureWarning` pandas при `concat`.
- `prepare_numeric`: удалён избыточный явный пропуск
  `price_vs_user_logcat_median_7d` — колонка и так не подпадает под правила
  лог-скейлинга, поведение не изменилось.
- `audit.py`: `max_abs_difference` проверяет формы и считает любые NaN/inf
  провалом (возвращает `inf`); day-0 проверяет все 11 разностных производных;
  сравнение сохранённых `test_scores.npy` с CSV больше не использует
  `nanmax`; проверка SHA сабмита требует совпадения одновременно с
  `model_info.json` и зафиксированным SHA опубликованного артефакта.
- `verify_submission.decode_packed`: строгий base64 (`validate=True`) и
  преобразование ошибок base64/zlib в `ValueError` для понятного сообщения CLI.
- Документация уточняет семантику флагов `скрыто`, day-0 ранги/z и `-inf` в
  лог-признаках; добавлены регрессионные тесты (41 passed). Финальные
  `submission.csv`, упакованный сабмит, таблицы и метрики не менялись.
  Контрольный полный прогон текущим кодом в изолированной копии (с готовыми
  retrieval-кэшами: `build_features` → `causal_features` → `train` за 591.9 с
  → упаковка и проверка) занял 884.7 с и воспроизвёл SHA256 `submission.csv`
  `0F76C959...` и упакованного сабмита `A6972F45...` байт-в-байт.

## Воспроизведение

```powershell
python -u src\avito_ranker\retrieval_signals.py data\train.csv.gz --train-end 3
python -u src\avito_ranker\retrieval_signals.py data\test.csv.gz --train-end 3 --fit-csv data\train.csv.gz
python -u -m pipeline.build_features
python -u -m pipeline.causal_features
python -u -m pipeline.train --device cuda
python -u src\avito_ranker\pack_submission.py pipeline\out\submission.csv --candidates data\test.csv.gz --output pipeline\out\submission-top10.txt
python -u -m pipeline.verify_submission --packed pipeline\out\submission-top10.txt --submission pipeline\out\submission.csv --candidates data\test.csv.gz --sample data\sample_submission.csv
python -u -m pipeline.validate --device cuda
python -u -m pipeline.audit
```

Примечание: `pipeline/train.py` обучает финальную модель на днях 0–4 и пишет
сабмит, но не пересчитывает day-4 validation; для этого есть
`pipeline/validate.py`. Полный `pipeline/audit.py` дополнительно сверяет
таблицы с reference-артефактами `pipeline/cache/` и
`pipeline/artifacts/` (в git-архив не входят). Из git-архива воспроизводимы
сборка признаков, финальное обучение, day-4 validation, упаковка/проверка
сабмита и unit-тесты (`python -m pytest -q`: 41 passed); сохранённый
результат аудита — в `reports/audit_report.json`.
