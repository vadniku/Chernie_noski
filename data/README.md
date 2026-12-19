# Данные

Исходные файлы задания не коммитятся (см. `.gitignore`).

Перед запуском пайплайна положите в этот каталог:

- `train.csv.gz` — обучающая выборка (дни 0–4, с меткой `target`);
- `test.csv.gz` — тестовая выборка (дни 8–12, без метки);
- `sample_submission.csv` — шаблон порядка строк для итогового CSV.

Сгенерированные retrieval-кэши (`train.csv.gz.retrieval_train0_3.parquet` и
`test.csv.gz.retrieval_train0_3.parquet`) создаются рядом с CSV при запуске
пайплайна и не коммитятся (см. `.gitignore`). Остальные таблицы признаков,
модели, артефакты, логи и сабмиты пайплайн пишет в `pipeline/cache/`,
`pipeline/artifacts/` и `pipeline/out/`; эти каталоги тоже игнорируются git.
