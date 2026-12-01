# Авито DS. Передача решения команде

Лучший подтверждённый результат — **29,1 из 30 за автопроверку**, **F1 0,8441**. Оценка ошибки долей по категориям — **1,60 п. п.**, восстановлена по двум округлённым метрикам. [submission.csv](../../../submission.csv) — точная копия отправленного файла.

| Если нужно | Открыть |
|---|---|
| Разобраться, как получили 29,1 | [TEAM_REPORT.md](TEAM_REPORT.md) |
| Продолжить работу в другом чате с ИИ | [AI_HANDOFF.md](AI_HANDOFF.md) |
| Найти код и результаты конкретного эксперимента | [FILE_INDEX.md](FILE_INDEX.md) |
| Повторить итог в ноутбуке | [reproduce_29_1.ipynb](reproduce_29_1.ipynb) |
| Сверить метрики и изменения прогнозов | [score_history.csv](tables/score_history.csv), [prediction_diffs.csv](tables/prediction_diffs.csv) |
| Проверить требования к сдаче | [Условие Авито](<Описание задачи от Авито.pdf>) |

## Проверка результата

Откройте терминал в этой папке. Использовался Python 3.14.7. Пакеты закреплены по версиям, на которых проверяли воспроизведение.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output reproduced/submission.csv
```

На Windows в PowerShell вместо `source` используйте `.\.venv\Scripts\Activate.ps1`. Для запуска ноутбука нужен Python-ноутбук в VS Code либо Jupyter с ядром из того же окружения. Откройте [reproduce_29_1.ipynb](reproduce_29_1.ipynb) из этой папки и выполните **Run All**.

Скрипт использует сохранённые оценки E5, заново рассчитывает ранжирование и квоты, обучает эксперта для объявлений без ответа на опрос, применяет две контактные поправки и сравнивает результат с отправленным CSV. Проверяются все 15 274 ID, двоичные метки и SHA-256. Для запуска выберите новый выходной путь.

## Пересчёт оценок E5

Основной сценарий использует сохранённые оценки E5. Для полного пересчёта в Colab откройте [финальный ноутбук](../../models/team/solution_29_1/29.1__autocheck__team_solution_colab.ipynb) с `REBUILD_RANKER = True`. Исторический скрипт `rebuild_e5.py` ожидает `model.safetensors` рядом с конфигурацией и токенизатором в `e5_small_fd1525a/`. [Зафиксированная версия весов](https://huggingface.co/intfloat/multilingual-e5-small/blob/fd1525a9fd15316a2d503bf26ab031a61d056e98/model.safetensors).

```bash
hf download intfloat/multilingual-e5-small model.safetensors --revision fd1525a9fd15316a2d503bf26ab031a61d056e98 --local-dir e5_small_fd1525a
```

Скрипт загружает локальные веса и пишет оценки в отдельный каталог. При проверке на рабочем Mac все четыре столбца вероятностей совпали с архивом и на оцениваемых, и на отложенных объявлениях. Побайтовую проверку итогового CSV выполняет `reproduce.py` с исходными сохранёнными оценками. Модель и ревизия указаны в [FILE_INDEX.md](FILE_INDEX.md).

## Какие файлы использовать

- Отправленный [submission.csv](../../../submission.csv) получил **29,1**.
- Для эксперимента по F1 есть [experimental_f1_core.csv](submission_challenger_e5/same_contact_adaptive/f1_attempt/experimental_f1_core.csv) и [experimental_f1_recall.csv](submission_challenger_e5/same_contact_adaptive/f1_attempt/experimental_f1_recall.csv). Их внешних баллов у команды пока нет.
- Для ответа на вопрос о конкретном правиле или цифре приложите другому ИИ [AI_HANDOFF.md](AI_HANDOFF.md), [TEAM_REPORT.md](TEAM_REPORT.md) и соответствующий ZIP из указателя.
- Финальные материалы сдачи перечислены в [указателе проекта](../../../README.md).
