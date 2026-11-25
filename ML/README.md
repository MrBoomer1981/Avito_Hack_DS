# ML-эксперименты Авито

Все модели и ноутбуки находятся в `ML/models/`. В `ours/` — наши эксперименты по темам и чекпоинт RuBERT. В `team/` — оба решения друга с ноутбуками воспроизведения и ранний пакет команды. Входные данные хранятся в `deals/`, прогнозы и метрики — в `ML/results/`.

Для выбора модели используем средний балл по десяти разбиениям по продавцам. В имени ноутбука сначала идёт локальный результат из 30, затем протокол. Исторические результаты одного разбиения помечены `seed42`. Для эксперимента с несколькими моделями указан результат оцениваемого подхода после подбора порога, когда он был частью протокола.

- **26,58** — основной контроль, L1 с учителем на слабых метках. Готовая модель и код в `models/team/avito_team_model_26_74/`. Воспроизведение в `models/team/avito_team_model_26_74/26.58__10splits__v6_team_weak_teacher_colab.ipynb`.
- **25,86** — [L2 с RuBERT и подбором веса блока](models/ours/rubert/25.86__10splits__v6_rubert_scaling_colab.ipynb).
- **25,49** — табличная L2 с 24 признаками, контроль `table_control` в [сводке](results/v6_rubert_scaling/summary.csv).
- [Отчёт](ml_experiment_report.md) · [План](avito_ml_plan.md) · [Результаты прогонов](results/).

## Табличные модели

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 26,58 | 10 разбиений | [L1 с учителем на слабых метках](models/team/avito_team_model_26_74/26.58__10splits__v6_team_weak_teacher_colab.ipynb) | [CSV](results/v6_team_weak_teacher/summary.csv) |
| 23,90 | 10 разбиений | Проверка нового Custom Teacher–Student · `models/team/avito_team_custom/23.90__10splits__v7_team_custom_teacher_colab.ipynb` | `results/v7_team_custom_teacher/summary.csv` |
| 22,25 | 10 разбиений | [CatBoost и Optuna на 24 признаках](models/ours/baselines/22.25__10splits__v6_catboost_optuna_colab.ipynb) | [CSV](results/v6_catboost_optuna/summary.csv) |
| 17,16 | seed 42 | [Линейная регрессия с подбором](models/ours/baselines/17.16__seed42__linear_regression_colab.ipynb) | [Отчёт](ml_experiment_report.md) |
| 9,49 | seed 42 | [Базовый CatBoost](models/ours/baselines/09.49__seed42__catboost_baseline_colab.ipynb) | [Отчёт](ml_experiment_report.md) |

## TF-IDF и объединение с табличными признаками

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 23,51 | seed 42 | [Сравнение табличной L1, текстовой L2 и ансамбля](models/ours/tfidf/23.51__seed42__v5_table_text_ensemble_colab.ipynb) | [CSV](results/v5_table_text_ensemble/summary.csv) |
| 22,86 | seed 42 | [Сравнение табличной L2 и гибрида с TF-IDF](models/ours/tfidf/22.86__seed42__v5_l2_feature_fusion_colab.ipynb) | [CSV](results/v5_l2_feature_fusion/summary.csv) |
| 19,68 | seed 42 | [TF-IDF и таблица V5 с L2](models/ours/tfidf/19.68__seed42__feature_fusion_colab.ipynb) | [Отчёт](ml_experiment_report.md) |
| 18,61 | seed 42 | [TF-IDF и таблица V5 с L1](models/ours/tfidf/18.61__seed42__feature_fusion_l1_colab.ipynb) | [Отчёт](ml_experiment_report.md) |
| 13,32 | seed 42 | [Текстовый TF-IDF + L2](models/ours/tfidf/13.32__seed42__tfidf_l2_colab.ipynb) | [Отчёт](ml_experiment_report.md) |

## Признаки переписки и активности продавцов

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 23,51 | seed 42 | [Раздельные признаки ролей](models/ours/chat_features/23.51__seed42__feature_fusion_l1_v5_roles_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_roles/summary.csv) |
| 23,51 | seed 42 | [Последовательности событий в чате](models/ours/chat_features/23.51__seed42__feature_fusion_l1_v5_sequences_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_sequences/summary.csv) |
| 23,51 | seed 42 | [Число чатов бизнес-продавца](models/ours/chat_features/23.51__seed42__v5_l1_business_chats_colab.ipynb) | [CSV](results/v5_l1_business_chats/summary.csv) |
| 23,09 | seed 42 | [Намерение и отмена](models/ours/chat_features/23.09__seed42__feature_fusion_l1_v5_cancel_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_cancel/summary.csv) |
| 20,94 | seed 42 | [Абляция счётчиков и фраз](models/ours/chat_features/20.94__seed42__feature_fusion_l1_v5_ablation_colab.ipynb) | [CSV](results/feature_fusion_l1_v5_ablation/summary.csv) |
| 20,62 | seed 42 | [Число активных объявлений бизнеса, собственный порог](models/ours/chat_features/20.62__seed42__v5_l1_business_active_listings_colab.ipynb) | [CSV](results/v5_l1_business_active_listings/summary.csv) |
| 20,58 | seed 42 | [Продажа в другом чате, собственный порог](models/ours/chat_features/20.58__seed42__v5_l1_sold_after_contact_colab.ipynb) | [CSV](results/v5_l1_sold_after_contact/summary.csv) |

## RuBERT и сравнение витрин

- `models/ours/rubert/26.19__10splits__v6_team_rubert_probability_blend_colab.ipynb` · ансамбль вероятностей модели команды и L2 + RuBERT. Лучшая фиксированная смесь — 90/10 с 26,64. Модель команды с той же сеткой порогов получила 26,76.
- `models/ours/rubert/25.14__10splits__v6_l1_confidence_cascade_colab.ipynb` · каскад двух L1 с независимыми границами маршрутизации и вложенным OOF. Результаты в `results/v6_l1_confidence_cascade/`.
- `models/ours/rubert/v6_rubert_mlm_adaptation_colab.ipynb` · одна эпоха MLM на неразмеченных чатах, сохраняет архив энкодера.
- `models/ours/rubert/25.70__10splits__v6_rubert_mlm_comparison_colab.ipynb` · исходный и дообученный RuBERT в L2 и CatBoost, 10 разбиений. Итоги локального прогона в `results/v6_rubert_mlm_comparison/run_71d044786027d5445602/`.

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| Ожидает запуска | 10 разбиений | [CatBoost с RuBERT и Optuna](models/ours/rubert/10splits__v6_catboost_rubert_optuna_colab.ipynb) | [Протокол](ml_experiment_report.md#catboost-с-rubert-и-optuna) |
| 25,86 | 10 разбиений | [Вес признаков RuBERT и регуляризация L2](models/ours/rubert/25.86__10splits__v6_rubert_scaling_colab.ipynb) | [CSV](results/v6_rubert_scaling/summary.csv) |
| 25,65 | 10 разбиений | [Контекст и pooling RuBERT](models/ours/rubert/25.65__10splits__v6_rubert_quality_colab.ipynb) | [CSV](results/v6_rubert_quality/summary.csv) |
| 25,54 | 10 разбиений | [L1 и L2 на витринах с 14, 23 и 24 признаками](models/ours/rubert/25.54__10splits__v6_rubert_feature_sets_colab.ipynb) | [CSV](results/v6_rubert_feature_sets_10_seeds/summary.csv) |
| 25,54 | 10 разбиений | [L2 с RuBERT и учителем на слабых метках](models/ours/rubert/25.54__10splits__v6_l2_rubert_weak_teacher_colab.ipynb) | [CSV](results/v6_l2_rubert_weak_teacher/comparison_by_seed.csv) |
| 24,34 | 10 разбиений | [L2 с RuBERT на новой витрине с 16 признаками](models/ours/rubert/24.34__10splits__v6_l2_rubert_team16_colab.ipynb) | [CSV](results/v6_l2_rubert_team16/comparison_by_seed.csv) |
| 21,93 | seed 42 | [Первые варианты RuBERT на V5](models/ours/rubert/21.93__seed42__v5_rubert_l1_colab.ipynb) | [CSV](results/v5_rubert_l1/summary.csv) |

## Пороги и квоты

| Балл | Протокол | Ноутбук | Сводка |
|---:|---|---|---|
| 25,62 | 10 разбиений | [Top-K по категориям](models/ours/thresholds/25.62__10splits__v6_category_topk_colab.ipynb) | [CSV](results/v6_category_topk/summary.csv) |
| 25,34 | 10 разбиений | [Выбор порога по F1 для L2 с RuBERT](models/ours/thresholds/25.34__10splits__v6_rubert_f1_threshold_colab.ipynb) | [CSV](results/v6_rubert_f1_threshold/comparison_by_seed.csv) |
| 25,27 | 10 разбиений | [Поправки порога по категориям](models/ours/thresholds/25.27__10splits__v6_l2_category_thresholds_colab.ipynb) | [CSV](results/v6_l2_category_thresholds/summary.csv) |
