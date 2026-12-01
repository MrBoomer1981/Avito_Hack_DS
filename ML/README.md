# ML-эксперименты Авито

## Командное решение на 29,1

- [Ноутбук для сдачи](models/releases/final_29_1/29.1__autocheck__final_solution_colab.ipynb) · [Входной архив для Colab](models/releases/final_29_1/avito_29_1_inputs.zip) · [Отправленный CSV](../submission.csv).
- Ноутбук по умолчанию использует сохранённые вероятности ранжирования, пересчитывает контактные поправки и проверяет SHA-256 итогового CSV. Пересчёт ранжирования из сообщений включается через `REBUILD_RANKER`. Сохранены [выводы предыдущего запуска](models/releases/final_29_1/29.1__autocheck__final_solution_executed.ipynb) и [метрики по десяти разбиениям](results/final_29_1/README.md). Статус сквозного прогона в Colab не подтверждён.

## История серии A2

- [Отправка A2](results/a2_f1_session/submissions/a2_25_2/submission.csv) — A2 с E5 в учителе, порог 0,45, **25,2 балла и F1 0,8005** в автопроверке.
- [Сводка серии A2](results/a2_f1_session/README.md) — отправленные CSV, локальные результаты, разброс, наборы входных данных и план продолжения.
- [Точечная поправка по пути покупателя](results/v6_a2_buyer_path_offset/local_run/summary.csv) — локальный F1 **0,8433** против **0,8403** у A2. [Парный разброс](results/v6_a2_buyer_path_offset/local_run/dispersion.csv) · [Ноутбук](models/experiments/chat_features/10splits__v6_a2_buyer_path_offset_colab.ipynb)
- [Каталог результатов](results/README.md) — расположение прогонов и чтение сжатых таблиц поиска параметров.

## Архив моделей и экспериментов

В [экспериментах](models/experiments/) ноутбуки сгруппированы по методам. В [релизах](models/releases/) находятся финальное решение и ранние воспроизводимые модели. [Архив воспроизведения](archive/reproduction_29_1/README.md) содержит промежуточный код, исследования и кандидатов. Входные данные хранятся в `deals/`, прогнозы и метрики — в `ML/results/`.

Для выбора модели используем средний балл по десяти разбиениям по продавцам. В имени ноутбука сначала идёт локальный результат из 30, затем протокол. Исторические результаты одного разбиения помечены `seed42`. Для эксперимента с несколькими моделями указан результат оцениваемого подхода после подбора порога, когда он был частью протокола.

- **27,405 локально, 24,6 в автопроверке** — L1 с кусочно-линейным признаком числа чатов, RuBERT и сдвигом по категориям. Контроль того эксперимента — исходный CSV. [Разбор падения](ml_experiment_report.md#разбор-результата-246-в-автопроверке) · [Исходный CSV](results/first_solution/submission.csv) · [Ноутбук модели 27,405](models/experiments/rubert/27.40__10splits__v6_team_rubert_nonlinear_counts_colab.ipynb).
- **26,58** — воспроизведение исходной командной L1 с учителем на слабых метках. [Ноутбук](models/releases/weak_label_teacher/26.58__10splits__v6_team_weak_teacher_colab.ipynb).
- **26,750 на архивных прогнозах** — исходная L1 с фиксированным порогом 0,45. Групповой контроль для следующих сравнений и зафиксированный временной срез. [Ноутбук](models/releases/weak_label_teacher/10splits__v6_team_fixed_threshold_temporal_colab.ipynb) · [Протокол](ml_experiment_report.md#исходная-l1-с-порогом-045-и-временной-проверкой).
- **27,32** — командная L1 с RuBERT и ослабленным L2 для сдвига по категории. Прирост **0,07** к исходной сетке штрафов, проверено локально. [Сводка по seed](results/v6_team_rubert_category_offset_weaker_l2/comparison_by_seed.csv).
- **26,89** — командная L1 с текстовой поправкой RuBERT на V6. Прирост **0,13** к контролю с той же сеткой порогов, проверено локально. [Сводка по seed](results/v6_team_rubert_offset/comparison_by_seed.csv).
- **25,86** — [L2 с RuBERT и подбором веса блока](models/experiments/rubert/25.86__10splits__v6_rubert_scaling_colab.ipynb).
- **25,49** — табличная L2 с 24 признаками, контроль `table_control` в [сводке](results/v6_rubert_scaling/summary.csv).
- [Отчёт](ml_experiment_report.md) · [План](avito_ml_plan.md) · [Результаты прогонов](results/).

## Табличные модели

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 26,58 | 10 разбиений | [L1 с учителем на слабых метках](models/releases/weak_label_teacher/26.58__10splits__v6_team_weak_teacher_colab.ipynb) | [CSV](results/v6_team_weak_teacher/summary.csv) |
| 23,90 | 10 разбиений | Проверка нового Custom Teacher–Student · `models/releases/custom_teacher_student/23.90__10splits__v7_team_custom_teacher_colab.ipynb` | `results/v7_team_custom_teacher/summary.csv` |
| 22,25 | 10 разбиений | [CatBoost и Optuna на 24 признаках](models/experiments/baselines/22.25__10splits__v6_catboost_optuna_colab.ipynb) | [CSV](results/v6_catboost_optuna/summary.csv) |
| 17,16 | seed 42 | [Линейная регрессия с подбором](models/experiments/baselines/17.16__seed42__linear_regression_colab.ipynb) | [Отчёт](ml_experiment_report.md) |
| 9,49 | seed 42 | [Базовый CatBoost](models/experiments/baselines/09.49__seed42__catboost_baseline_colab.ipynb) | [Отчёт](ml_experiment_report.md) |

## TF-IDF и объединение с табличными признаками

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 23,51 | seed 42 | [Сравнение табличной L1, текстовой L2 и ансамбля](models/experiments/tfidf/23.51__seed42__v5_table_text_ensemble_colab.ipynb) | [CSV](results/v5_table_text_ensemble/summary.csv) |
| 22,86 | seed 42 | [Сравнение табличной L2 и гибрида с TF-IDF](models/experiments/tfidf/22.86__seed42__v5_l2_feature_fusion_colab.ipynb) | [CSV](results/v5_l2_feature_fusion/summary.csv) |
| 19,68 | seed 42 | [TF-IDF и таблица V5 с L2](models/experiments/tfidf/19.68__seed42__feature_fusion_colab.ipynb) | [Отчёт](ml_experiment_report.md) |
| 18,61 | seed 42 | [TF-IDF и таблица V5 с L1](models/experiments/tfidf/18.61__seed42__feature_fusion_l1_colab.ipynb) | [Отчёт](ml_experiment_report.md) |
| 13,32 | seed 42 | [Текстовый TF-IDF + L2](models/experiments/tfidf/13.32__seed42__tfidf_l2_colab.ipynb) | [Отчёт](ml_experiment_report.md) |

## Признаки переписки и активности продавцов

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 27,19 | 10 разбиений | [A2 с хронологией телефонного контакта](models/experiments/chat_features/10splits__v6_a2_phone_chronology_colab.ipynb) | [Локальный прогон](results/v6_a2_phone_chronology/local_run/summary.csv) · [Входы Colab](results/v6_a2_phone_chronology/avito_a2_phone_chronology_inputs.zip) |
| 26,13 | 10 разбиений | [A2 со стадией сделки в чате](models/experiments/chat_features/10splits__v6_a2_chat_stage_colab.ipynb) | [Локальный прогон](results/v6_a2_chat_stage/local_run/summary.csv) · [Входы Colab](results/v6_a2_chat_stage/avito_a2_chat_stage_inputs.zip) |
| 24,12 | 10 разбиений | [Система правил и поправки к решениям RuBERT](models/experiments/chat_features/24.12__10splits__v6_rule_system_colab.ipynb) | [CSV](results/v6_rule_system/summary.csv) |
| 23,51 | seed 42 | [Раздельные признаки ролей](models/experiments/chat_features/23.51__seed42__feature_fusion_l1_v5_roles_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_roles/summary.csv) |
| 23,51 | seed 42 | [Последовательности событий в чате](models/experiments/chat_features/23.51__seed42__feature_fusion_l1_v5_sequences_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_sequences/summary.csv) |
| 23,51 | seed 42 | [Число чатов бизнес-продавца](models/experiments/chat_features/23.51__seed42__v5_l1_business_chats_colab.ipynb) | [CSV](results/v5_l1_business_chats/summary.csv) |
| 23,09 | seed 42 | [Намерение и отмена](models/experiments/chat_features/23.09__seed42__feature_fusion_l1_v5_cancel_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_cancel/summary.csv) |
| 20,94 | seed 42 | [Абляция счётчиков и фраз](models/experiments/chat_features/20.94__seed42__feature_fusion_l1_v5_ablation_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_ablation/summary.csv) |
| 20,62 | seed 42 | [Число активных объявлений бизнеса, собственный порог](models/experiments/chat_features/20.62__seed42__v5_l1_business_active_listings_colab.ipynb) | [CSV](results/v5_l1_business_active_listings/summary.csv) |
| 20,58 | seed 42 | [Продажа в другом чате, собственный порог](models/experiments/chat_features/20.58__seed42__v5_l1_sold_after_contact_colab.ipynb) | [CSV](results/v5_l1_sold_after_contact/summary.csv) |

## Текстовые энкодеры и сравнение витрин

- [Контекст E5 в признаках передачи товара](models/experiments/rubert/26.87__10splits__v6_e5_teacher_context_colab.ipynb) · **26,87**, прежний учитель 26,64. F1 без опроса снизился с 0,7733 до 0,7671. Локально проверено. [Сводка](results/v6_e5_teacher_context/summary.csv).
- [E5 в учителе на слабых метках](models/experiments/rubert/26.64__10splits__v6_e5_teacher_colab.ipynb) · **26,64**, исходный контроль 26,75. F1 без ответа 0,7733, F1 временного среза 0,6897. Локально проверено. [Сводка](results/v6_e5_teacher/summary.csv) · [Разбор](ml_experiment_report.md#семь-признаков-e5-в-учителе-на-слабых-метках).
- [Проверка вариантов E5 после 21 балла](models/experiments/rubert/26.07__10splits__v6_e5_recovery_colab.ipynb) · **26,07** у процедуры внутреннего выбора. Лучшая отдельная поправка E5 — 27,16, исходный контроль — 26,75. Локально проверено, временной срез выявил снижение качества. [Сводка](results/v6_e5_recovery/summary.csv) · [Разбор](ml_experiment_report.md#проверка-вариантов-e5-после-результата-21-балл).
- [E5-small с контрпримерами приезда и передачи](models/experiments/rubert/26.29__10splits__v6_l2_e5_counterexamples_colab.ipynb) · **26,29** при весе текста 1. Проверено локально, ожидает запуска в Colab. [Протокол](ml_experiment_report.md#e5-small-с-контрпримерами-приезда-и-передачи).
- [Multilingual E5-small и RuBERT на 24 полях V6](models/experiments/rubert/25.69__10splits__v6_l2_multilingual_e5_small_colab.ipynb) · E5 **25,69** и RuBERT **25,86** при подборе веса и порога, 10 разбиений. Проверено локально, ожидает запуска в Colab. [Протокол](ml_experiment_report.md#multilingual-e5-small-и-rubert-на-24-полях-v6).
- `models/experiments/rubert/26.19__10splits__v6_team_rubert_probability_blend_colab.ipynb` · ансамбль вероятностей модели команды и L2 + RuBERT. Лучшая фиксированная смесь — 90/10 с 26,64. Модель команды с той же сеткой порогов получила 26,76.
- `models/experiments/rubert/25.14__10splits__v6_l1_confidence_cascade_colab.ipynb` · каскад двух L1 с независимыми границами маршрутизации и вложенным OOF. Результаты в `results/v6_l1_confidence_cascade/`.
- `models/experiments/rubert/v6_rubert_mlm_adaptation_colab.ipynb` · одна эпоха MLM на неразмеченных чатах, сохраняет архив энкодера.
- `models/experiments/rubert/25.70__10splits__v6_rubert_mlm_comparison_colab.ipynb` · исходный и дообученный RuBERT в L2 и CatBoost, 10 разбиений. Итоги локального прогона в `results/v6_rubert_mlm_comparison/run_71d044786027d5445602/`.

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 26,89 | 10 разбиений | [Командная L1 с текстовой поправкой RuBERT](models/experiments/rubert/26.89__10splits__v6_team_rubert_offset_colab.ipynb) | [CSV](results/v6_team_rubert_offset/summary.csv) |
| Ожидает запуска | 10 разбиений | [Поправка RuBERT с учётом ответа опроса](models/experiments/rubert/10splits__v6_team_rubert_survey_interaction_colab.ipynb) | [Протокол](ml_experiment_report.md#текстовая-поправка-rubert-с-учётом-ответа-опроса) |
| 27,25 | 10 разбиений | [Сдвиг по категории для L1 + RuBERT](models/experiments/rubert/27.25__10splits__v6_team_rubert_category_offset_colab.ipynb) | [CSV](results/v6_team_rubert_category_offset/summary.csv) |
| 27,32 | 10 разбиений | [Более слабый L2 для сдвига по категории](models/experiments/rubert/27.32__10splits__v6_team_rubert_category_offset_weaker_l2_colab.ipynb) | [CSV](results/v6_team_rubert_category_offset_weaker_l2/summary.csv) |
| 27,32 | 10 разбиений | [Дополнительный сдвиг категории без ответа опроса](models/experiments/rubert/27.32__10splits__v6_team_rubert_category_survey_offset_colab.ipynb) | [CSV](results/v6_team_rubert_category_survey_offset/summary.csv) |
| 27,40 | 10 разбиений | [Кусочно-линейные признаки числа сообщений и чатов](models/experiments/rubert/27.40__10splits__v6_team_rubert_nonlinear_counts_colab.ipynb) | [CSV](results/v6_team_rubert_nonlinear_counts/summary.csv) |
| 26,86 | 10 разбиений | [Кусочно-линейные признаки для первых четырёх полей](models/experiments/rubert/26.86__10splits__v6_team_rubert_nonlinear_four_colab.ipynb) | [CSV](results/v6_team_rubert_nonlinear_four/summary.csv) |
| 27,25 | 10 разбиений | [Поправка для бизнес-продавцов](models/experiments/rubert/27.25__10splits__v6_team_rubert_business_offset_colab.ipynb) | [CSV](results/v6_team_rubert_business_offset/summary.csv) |
| 25,76 | 10 разбиений | [Байесовский подбор регуляризации L1](models/experiments/rubert/25.76__10splits__v6_team_rubert_bayes_l1_colab.ipynb) | [CSV](results/v6_team_rubert_bayes_l1/summary.csv) |
| Ожидает запуска | 10 разбиений | [CatBoost с RuBERT и Optuna](models/experiments/rubert/10splits__v6_catboost_rubert_optuna_colab.ipynb) | [Протокол](ml_experiment_report.md#catboost-с-rubert-и-optuna) |
| 25,86 | 10 разбиений | [Вес признаков RuBERT и регуляризация L2](models/experiments/rubert/25.86__10splits__v6_rubert_scaling_colab.ipynb) | [CSV](results/v6_rubert_scaling/summary.csv) |
| 25,65 | 10 разбиений | [Контекст и pooling RuBERT](models/experiments/rubert/25.65__10splits__v6_rubert_quality_colab.ipynb) | [CSV](results/v6_rubert_quality/summary.csv) |
| 25,54 | 10 разбиений | [L1 и L2 на витринах с 14, 23 и 24 признаками](models/experiments/rubert/25.54__10splits__v6_rubert_feature_sets_colab.ipynb) | [CSV](results/v6_rubert_feature_sets_10_seeds/summary.csv) |
| 25,54 | 10 разбиений | [L2 с RuBERT и учителем на слабых метках](models/experiments/rubert/25.54__10splits__v6_l2_rubert_weak_teacher_colab.ipynb) | [CSV](results/v6_l2_rubert_weak_teacher/comparison_by_seed.csv) |
| 24,34 | 10 разбиений | [L2 с RuBERT на новой витрине с 16 признаками](models/experiments/rubert/24.34__10splits__v6_l2_rubert_team16_colab.ipynb) | [CSV](results/v6_l2_rubert_team16/comparison_by_seed.csv) |
| 21,93 | seed 42 | [Первые варианты RuBERT на V5](models/experiments/rubert/21.93__seed42__v5_rubert_l1_colab.ipynb) | [CSV](results/v5_rubert_l1/summary.csv) |

## Пороги и квоты

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 26,79 | 10 разбиений | [Мягкий Top-K для L1 + RuBERT](models/experiments/thresholds/26.79__10splits__v6_team_rubert_soft_topk_colab.ipynb) | [CSV](results/v6_team_rubert_soft_topk/summary.csv) |
| 27,00 | 10 разбиений | [PCC, усадка и PACC для L1 + RuBERT](models/experiments/thresholds/27.00__10splits__v6_team_rubert_quantification_colab.ipynb) | [CSV](results/v6_team_rubert_quantification/summary.csv) |
| 25,62 | 10 разбиений | [Top-K по категориям](models/experiments/thresholds/25.62__10splits__v6_category_topk_colab.ipynb) | [CSV](results/v6_category_topk/summary.csv) |
| 25,34 | 10 разбиений | [Выбор порога по F1 для L2 с RuBERT](models/experiments/thresholds/25.34__10splits__v6_rubert_f1_threshold_colab.ipynb) | [CSV](results/v6_rubert_f1_threshold/comparison_by_seed.csv) |
| 25,27 | 10 разбиений | [Поправки порога по категориям](models/experiments/thresholds/25.27__10splits__v6_l2_category_thresholds_colab.ipynb) | [CSV](results/v6_l2_category_thresholds/summary.csv) |
