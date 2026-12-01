# Указатель файлов и экспериментов

## Итог и запуск

| Файл или папка | Содержимое |
|---|---|
| [submission.csv](../../../submission.csv) | Скопированный итог на 29,1, 15 274 строки |
| [challenger_submission.csv](challenger_submission.csv) | Версия на 25,4, 14 974 оцениваемых прогноза |
| [submission_e5_dialogue_f1.csv](submission_challenger_e5/submission_e5_dialogue_f1.csv) | Промежуточное диалоговое ранжирование |
| [submission_contact_repair.csv](submission_challenger_e5/contact_repairs/submission_contact_repair.csv) | Подтверждённый промежуточный вариант на 26,7 |
| [submission_same_contact_adaptive.csv](submission_challenger_e5/same_contact_adaptive/submission_same_contact_adaptive.csv) | Исходное имя подтверждённого итога |
| [reproduce.py](reproduce.py), [reproduce_29_1.ipynb](reproduce_29_1.ipynb) | Сборка версии на 29,1 из сохранённых прогнозов E5 с повторным обучением контактного эксперта и побайтовой сверкой |
| [rebuild_e5.py](rebuild_e5.py) | Пересчёт оценок ранжирования. Пишет результаты отдельно |
| `data/` | Все пять исходных CSV, включая проверенные исходы |
| `Avito_Hack_DS/DS/Shubin's_workspace/` | Скрипты очистки, справочник городов и исходные очищенные Parquet для обучения |
| `Исследование_переписок/` | Таблицы признаков, определения, скрипты анализа диалогов |
| `hybrid.zip` | Исходная работа команды для challenger с кодом, признаками и предсказаниями |
| `e5_small_fd1525a/` | Конфигурация и токенизатор `intfloat/multilingual-e5-small`, ревизия `fd1525a9fd15316a2d503bf26ab031a61d056e98` |
| `tables/` | История баллов, сверка CSV и доли прогнозов по категориям |

## Архивы с новыми экспериментами

Внутри каждого ZIP есть свой README, код и таблицы. Распакуйте нужный эксперимент в отдельную папку и запускайте его из корня этой папки проекта. В исторических README корень назван `DS_хак`.

| Архив | Что искать |
|---|---|
| [avito_csv_hybrid_experiments.zip](avito_csv_hybrid_experiments.zip) | Первые смеси и сравнение CSV |
| [avito_challenger_a2_validation.zip](avito_challenger_a2_validation.zip) | Проверки challenger и A2 на совместимых разбиениях |
| [avito_calibrated_quota_candidates.zip](submission_challenger_e5/avito_calibrated_quota_candidates.zip) | Калибровка числа сделок по категориям |
| [avito_rank_quota_audit.zip](submission_challenger_e5/avito_rank_quota_audit.zip) | Ранжирование внутри категорий и сравнение квот |
| [avito_dialogue_f1_experiment.zip](submission_challenger_e5/avito_dialogue_f1_experiment.zip) | Обучение ранжирования, исходные таблицы E5 и промежуточный диалоговый CSV |
| [avito_contact_repair_audit.zip](submission_challenger_e5/contact_repairs/avito_contact_repair_audit.zip) | Анализ группы без опроса, эксперт, +0,8, CSV на 26,7 |
| [avito_verified_contact_audit.zip](submission_challenger_e5/avito_verified_contact_audit.zip) | Проверка последовательностей контактов и модели по отдельным диалогам |
| [avito_same_contact_experiments.zip](submission_challenger_e5/same_contact_adaptive/avito_same_contact_experiments.zip) | Адаптивная поправка, локальные разбиения, файл на 29,1 |
| [avito_adaptive_weakness_audit.zip](submission_challenger_e5/same_contact_adaptive/avito_adaptive_weakness_audit.zip) | Ошибки адаптивного варианта и отсев спорных прогнозов |
| [avito_after_29_1_audit.zip](submission_challenger_e5/same_contact_adaptive/avito_after_29_1_audit.zip) | Пересчёт локальной ошибки по семи категориям, альтернативные квоты и предел возможного прироста |
| [avito_error_analysis_and_chat_confirmation.zip](submission_challenger_e5/same_contact_adaptive/error_analysis/avito_error_analysis_and_chat_confirmation.zip) | Карта ошибок, исправление чтения булевых признаков и вариант +31/−34 |
| [avito_f1_recall_experiments.zip](submission_challenger_e5/same_contact_adaptive/f1_attempt/avito_f1_recall_experiments.zip) | Вариант +99/−24, перестановки и история продавца |
| [avito_f1_robustness_review.zip](submission_challenger_e5/same_contact_adaptive/f1_attempt/avito_f1_robustness_review.zip) | Вариант +51/−24, временной отбор правил и проверка чувствительности |

В `19.44_лучшее_решение/` находятся ранние архивы и предыдущие командные решения. В `model_refinement/` внутри него есть эксперименты по поведению продавцов, слабой разметке, ансамблям, концовкам переписок и поиску последовательностей. `Лучшие показатели/` содержит исходные ноутбуки сравнения. `history/` содержит промежуточный ноутбук E5 и прежний CSV на 25,1. Для воспроизведения используется [ноутбук пакета](reproduce_29_1.ipynb). Исторические архивы сохраняют свои прежние имена, инструкции и форматы запуска.
