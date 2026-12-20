# Пайплайн решения AvitoClassic (без E5, строго причинные target-признаки)

Это основное и единственное актуальное решение задачи AvitoClassic в
репозитории. Оно использует только предоставленные `train.csv.gz` /
`test.csv.gz` и детерминированные признаки, вычисляемые из `query` / `title` и
табличных полей. Внешние предобученные модели (включая
`intfloat/multilingual-e5-small`) и внешние данные не используются.

## Почему старый causal v2 blend не является финальным

В старых causal-таблицах и историческом сабмите `causal v2` (day-4
NDCG@10 = `0.30799447`) использованы 7 производных E5-колонок:

- `query_title_e5_cosine`, `query_title_e5_rank`;
- `query_title_e5_cosine_grp_rank`, `..._gap_max`, `..._diff_median`, `..._grp_z`;
- `e5_minus_median`.

Они получены внешней моделью `intfloat/multilingual-e5-small`, поэтому по
строгому требованию «только предоставленные данные, без внешних источников»
старый сабмит оставлен только как исторический ориентир. Итоговое решение
обучается на 138 непрерывных + 2 категориальных признаках без E5.

## Пайплайн (воспроизводимая цепочка)

Зависимости: Python 3.12+ (рабочие прогоны — на 3.13), `numpy==2.2.6`,
`pandas==2.3.3`,
`pyarrow==24.0.0`, `torch==2.9.0`. Retrieval-кэши строятся скриптом
`src/avito_ranker/retrieval_signals.py`; остальные шаги запускаются как модули
`pipeline.*` из корня репозитория.

1. **Лексические retrieval-кэши (без моделей и без меток).**
   BM25 и char 3–5 n-gram cosine/coverage считаются из `query` и `title`;
   IDF и средняя длина заголовка фиксируются по train-дням 0–3 (метки не
   используются, но для ранних train-строк это не строгая point-in-time
   статистика).

   ```powershell
   python -u src\avito_ranker\retrieval_signals.py data\train.csv.gz --train-end 3
   python -u src\avito_ranker\retrieval_signals.py data\test.csv.gz --train-end 3 --fit-csv data\train.csv.gz
   ```

   Результат: `data/train.csv.gz.retrieval_train0_3.parquet` и
   `data/test.csv.gz.retrieval_train0_3.parquet` (только лексические признаки;
   внешние E5-кэши в пайплайне не используются и не читаются).

2. **Базовые признаки.**

   ```powershell
   python -u -m pipeline.build_features
   ```

   Создаются:

   - `pipeline/cache/train_base.parquet` (3 241 272 × 132);
   - `pipeline/cache/test_base.parquet` (979 632 × 132);
   - `pipeline/cache/feature_metadata.json` (`uses_external_semantic_model =
     false`, `semantic_features = []`, `n_codes`, список признаков).

   В base-таблицах: исходные табличные признаки (включая `user_*` поля из
   датасета как есть), лексические `text_signals`, BM25/char-признаки,
   within-search относительные признаки (считаются внутри одного поиска по его
   кандидатам) и 14 временно глобальных unsupervised-агрегатов
   (`category_freq`, `location_freq`, медианные отклонения и частоты
   запросов/заголовков/товаров), посчитанных по train+test без меток. Эти 14
   колонок нужны только как вход следующего шага и в финальную модель не
   попадают. 8 промежуточных base-признаков (`price`, `user_other_views`,
   `item_recency_missing`, `logcat_recency_missing`, `item_hours_decay_168`,
   `item_viewed_72h`, `price_below_user_median`, `search_size`) не входят в
   схему Transformer, но остаются в таблицах признаков как промежуточные
   колонки.

3. **Причинная сборка (expanding window для target-статистик).**

   ```powershell
   python -u -m pipeline.causal_features
   ```

   Скрипт удаляет из base-таблиц все 14 колонок `AGGREGATE_COLUMNS` и заменяет
   их expanding-window версиями по прошлым дням, добавляет 30 базовых target
   encodings (`gain`, `click`, `contact`, `count`, `seen` для query/item/title/
   cat/loc/catloc) и их производные, а коды идентификаторов (`*_code`) удаляет
   из таблиц модели. Создаются:

   - `pipeline/cache/train_features.parquet` — 3 241 272 × 179
     (138 отобранных непрерывных + 2 категориальных + 6 служебных + 33
     неиспользуемых моделью признаковых колонки: 8 промежуточных base и 25
     TE-производных);
   - `pipeline/cache/test_features.parquet` — 979 632 × 179.

   Правила причинности для target-зависимых колонок (`te_*`, `*_freq*`,
   медианные отклонения и их within-search производные):

   - для строки train дня `d` используются только строки дней `< d`;
   - для дня 0 все 44 базовые target-зависимые колонки (14 агрегатов и 30 TE)
     равны нулю (нет истории); разности (`*_minus_*`, `*_grp_diff`) тоже
     нулевые, `*_grp_z` равны нулю для поисков из 2+ кандидатов и NaN для
     одиночных, а `*_grp_rank` равны среднему рангу (около 0.5; 1.0 для
     одиночного кандидата), а не нулю;
   - для test используются только train-дни 0–4;
   - коды `*_code` удалены из финальных таблиц модели.

4. **Обучение и предсказание (один Transformer, snapshot averaging).**

   ```powershell
   python -u -m pipeline.train --device cuda
   ```

   Модель: `ListwiseRanker` (2-слойный Transformer, `d_model=64`, 4 головы,
   2 категориальных эмбеддинга) на 138 непрерывных + 2 категориальных
   признаках.

   - 11 seed: `42, 7, 13, 21, 33, 55, 77, 101, 202, 303, 404`;
   - фиксированные 8 эпох, AdamW (`lr=5e-4`, `weight_decay=1e-3`), listwise
     cross-entropy только по поискам с положительным `target`;
   - после эпох 3–8 каждой seed-модели предсказания на нужном наборе
     нормируются per-search z-score и усредняются (snapshot averaging);
   - итог — среднее по 11 seed;
   - финальное обучение: все положительные поиски train-дней 0–4
     (1 052 596 строк, 31 292 поиска), предсказание test (979 632 строки,
     29 368 поисков);
   - выходы: `pipeline/out/submission.csv` (порядок как в
     `sample_submission.csv`: `search_id,item_id,score`),
     `pipeline/artifacts/test_scores.npy`,
     `pipeline/artifacts/test_scores_by_seed.npz`,
     `pipeline/artifacts/model_info.json`.

5. **Упаковка и проверка.**

   ```powershell
   python -u src\avito_ranker\pack_submission.py pipeline\out\submission.csv `
     --candidates data\test.csv.gz --output pipeline\out\submission-top10.txt
   python -u -m pipeline.verify_submission `
     --packed pipeline\out\submission-top10.txt `
     --submission pipeline\out\submission.csv `
     --candidates data\test.csv.gz --sample data\sample_submission.csv
   ```

## Валидация (day 4)

`pipeline/validate.py` воспроизводит day-4 validation тем же рецептом, что и
финальное обучение:

```powershell
python -u -m pipeline.validate --device cuda
```

- обучение на train-днях 0–3 (837 898 строк, 24 895 поисков с gain);
- проверка на дне 4: 646 811 строк, 19 084 поиска, 6 397 валидных поисков;
- 11 seed, 8 эпох, snapshot epochs 3–8, per-search z-score по эпохе →
  среднее по эпохам для seed → среднее по seed;
- отчёт по умолчанию: `pipeline/artifacts/validation_report.json`
  (`protocol`, `ensemble_ndcg10`, `per_seed_ndcg10`,
  `per_snapshot_epoch_ndcg10`, `seconds`).

Зафиксированные результаты day-4 (`reports/validation_summary.json`):

| Модель / режим | Day-4 NDCG@10 |
|---|---:|
| Старый causal v2 blend (с E5, нарушает требование) | 0.30799447 |
| CatBoost v3, 3 seed (без E5, для сравнения) | 0.30198629 |
| Listwise Transformer, 11 seed, выбор лучшей эпохи по seed | 0.30629938 |
| **Listwise Transformer, 11 seed, snapshot avg эпох 3–8 (финал)** | **0.30835827** |

Snapshot averaging эпох 3–8 вместо выбора лучшей эпохи на validation даёт
+0.00206 к метрике без усложнения ансамбля. Экспериментальный бленд с
LightGBM/CatBoost давал небольшие нестабильные добавки (до ~0.3092–0.3093),
но в финальное решение не включён: один Transformer проще, воспроизводимее и
уже превосходит старый E5-ансамбль. Простые альтернативы самого Transformer
(dropout 0.2, loss-варианты, ширина 96, recency, другие агрегации эпох),
проверенные на day-4 и day-3, также не дали устойчивого выигрыша выше шума —
см. `docs/EXPERIMENTS.md` и `reports/experiments_summary.json`.

## Аудит

Полный отчёт и машинно-читаемые результаты:

- `docs/AUDIT_REPORT.md`
- `reports/audit_report.json`
- `reports/validation_summary.json`
- `reports/model_info.json`

Запуск аудита в рабочей копии с reference-таблицами и артефактами:

```powershell
python -u -m pipeline.audit
```

Проверяются: отсутствие E5/semantic-колонок и внешних зависимостей; схема
138+2; выравнивание base/causal-таблиц; нули target-зависимых признаков в
день 0 и всех 11 разностных производных; численное воспроизведение
expanding-window TE/агрегатов на днях 1–4 и test только по прошлым train-дням
(max abs diff = 0.0, без пропуска NaN/inf); соответствие `model_info.json`
рецепту; формат, конечность и SHA256 финального сабмита (одновременно с
`model_info.json` и зафиксированным SHA); совпадение сохранённых
`test_scores.npy` с CSV. Упакованный файл проверяется
`pipeline.verify_submission` (979 632 строки, 29 368 поисков, 287 393 индекса,
ширина 1 байт, SHA256 `A6972F45...`).

Важно: `pipeline/audit.py` работает в копии проекта, где есть reference-таблицы
(`pipeline/cache/*_features.parquet`, `train_base.parquet` и др.) и артефакты
обучения (`test_scores.npy`, `model_info.json`); в git-архив они не входят.
Поэтому 17/17 — результат зафиксированного рабочего прогона
(`reports/audit_report.json`, `passed: true`), а не самостоятельная проверка,
доступная из одного архива. Из архива воспроизводимы сборка признаков,
финальное обучение, day-4 validation, упаковка/проверка сабмита и unit-тесты
(`python -m pytest -q`: 41 passed).

## Границы признаков

- target-зависимые агрегаты и target encodings строго expanding-window;
- 14 глобальных unsupervised-агрегатов base-таблицы (частоты/медианы
  category/location/query/title/item по train+test) удаляются в
  `pipeline/causal_features.py` и заменяются причинными версиями, поэтому в
  финальную модель не попадают;
- BM25 IDF и средняя длина заголовка фиксируются по train-дням 0–3 без меток;
  для ранних train-строк это не строгая point-in-time статистика;
- исходные `user_*` поля берутся из датасета как есть; их внутренняя временная
  семантика не документирована, аудит проверяет только производные агрегаты и
  TE;
- флаги `txt_redacted_query` / `txt_redacted_title` исторически проверяют
  подстроку `скрыто` после `casefold` в исходном тексте (включая словоформы
  вроде «скрытого»), а не только маркер `[скрыто]`; `normalize_text` удаляет
  только маркер `[скрыто]`. Семантика сохранена и закреплена тестом;
- в `log_item_hours` и `log_logcat_hours` отсутствие истории записано как
  `-inf`; `prepare_numeric` заменяет бесконечности на NaN, и пропуск
  кодируется missing-индикатором;
- within-search признаки считаются по кандидатам одного поиска и доступны на
  инференсе; метки test и будущих дней, внешние данные и модели не
  используются.
